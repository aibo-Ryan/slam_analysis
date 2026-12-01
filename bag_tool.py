#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS1 Bag 工具 (PyQt5)
  - 左侧: 选择 bag, MCAP/ROS2 转无压缩 bag, 查看 topic 信息, 按时间区间导出子包
  - 右侧: 图像播放 / IMU 曲线 / 点云 / 点云投影 / LiDAR叠画(验证雷达间外参)
用法: python3 bag_tool.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import rosbag
import rospy

# Python `rosbags` 写出的 .bag 用的是标准 LZ4 Frame, ROS roslz4 解不开。
# 必须在第一次 Bag.read_messages / _read_message 之前打上补丁。
try:
    import roslz4 as _roslz4
    _orig_roslz4 = getattr(_roslz4, "decompress", None)
    if _orig_roslz4 is not None and not getattr(_orig_roslz4, "_lz4_frame_fallback", False):
        _LZ4_FRAME_MAGIC = b"\x04\x22\x4d\x18"

        def _roslz4_decompress_frame(data, _orig=_orig_roslz4):
            if data[:4] == _LZ4_FRAME_MAGIC:
                import lz4.frame
                return lz4.frame.decompress(data)
            return _orig(data)

        _roslz4_decompress_frame._lz4_frame_fallback = True
        _roslz4.decompress = _roslz4_decompress_frame
except Exception:
    pass

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

IMAGE_TYPES = ("sensor_msgs/Image", "sensor_msgs/CompressedImage")
IMU_TYPE = "sensor_msgs/Imu"
DEFAULT_IMU_TOPIC = "/imu/data"

# 点云页依赖 VTK,缺了就只把这一页降级成说明文字,其它页照常
try:
    import cloud_view
    CLOUD_ERR = ""
except Exception as _ex:            # pragma: no cover - 取决于运行环境
    cloud_view = None
    CLOUD_ERR = str(_ex)

# 投影页依赖 cloud_view(解点云) + yaml(读标定),缺了同样只降级这一页
try:
    import proj_view
    PROJ_ERR = "" if cloud_view is not None else CLOUD_ERR
    if cloud_view is None:
        proj_view = None
except Exception as _ex:            # pragma: no cover - 取决于运行环境
    proj_view = None
    PROJ_ERR = str(_ex)

# 雷达叠画验证: 点云页那套 VTK + 页 6 的外参文件
try:
    import l2l_view
    L2L_ERR = "" if cloud_view is not None else CLOUD_ERR
    if cloud_view is None:
        l2l_view = None
except Exception as _ex:            # pragma: no cover - 取决于运行环境
    l2l_view = None
    L2L_ERR = str(_ex)

FILTER_NONE = "无滤波"
FILTER_MEAN = "滑动均值"
FILTER_MEDIAN = "滑动中值"

PLOT_LINE = "连线"
PLOT_RAW = "原始散点"

# 绘图通道: key, 图例, 分组, 颜色
IMU_CHANNELS = (
    ("wx", "ωx", "gyro", "tab:red"),
    ("wy", "ωy", "gyro", "tab:green"),
    ("wz", "ωz", "gyro", "tab:blue"),
    ("ax", "ax", "accel", "tab:red"),
    ("ay", "ay", "accel", "tab:green"),
    ("az", "az", "accel", "tab:blue"),
    ("roll", "roll", "orient", "tab:red"),
    ("pitch", "pitch", "orient", "tab:green"),
    ("yaw", "yaw", "orient", "tab:blue"),
)
IMU_GROUPS = (
    ("gyro", "角速度 [rad/s]"),
    ("accel", "线加速度 [m/s²]"),
    ("orient", "姿态 [rad]"),
)
# 大包绘图最多点数;超过则均匀抽样
IMU_MAX_PLOT_POINTS = 10000
# 中值滤波临时窗太大时改在抽样后滤波,避免内存爆炸
IMU_MEDIAN_MEM_LIMIT = 40_000_000


def msg_to_rgb(msg, datatype):
    """把 Image / CompressedImage 消息解码成 RGB numpy 数组, 失败返回 None"""
    if datatype == "sensor_msgs/CompressedImage":
        data = msg.data
        fmt = msg.format.lower()
        if "compresseddepth" in fmt:
            data = data[12:]  # compressedDepth 编码前有12字节私有头
        buf = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        # 深度图(16位或16UC1标注)按最大最小值拉伸到8位, 否则接近全黑
        if img.dtype == np.uint16 or fmt.startswith("16uc1"):
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    enc = msg.encoding.lower()
    h, w = msg.height, msg.width
    data = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("mono8", "8uc1"):
        img = data.reshape(h, msg.step)[:, :w]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if enc in ("mono16", "16uc1"):
        img = data.view(np.uint16).reshape(h, msg.step // 2)[:, :w]
        img8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.cvtColor(img8, cv2.COLOR_GRAY2RGB)
    if enc in ("bgr8", "8uc3"):
        img = data.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if enc == "rgb8":
        return data.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3).copy()
    if enc == "bgra8":
        img = data.reshape(h, msg.step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    if enc == "rgba8":
        img = data.reshape(h, msg.step)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    if enc.startswith("bayer_"):
        img = data.reshape(h, msg.step)[:, :w]
        codes = {
            "bayer_rggb8": cv2.COLOR_BayerBG2RGB,
            "bayer_bggr8": cv2.COLOR_BayerRG2RGB,
            "bayer_gbrg8": cv2.COLOR_BayerGR2RGB,
            "bayer_grbg8": cv2.COLOR_BayerGB2RGB,
        }
        if enc in codes:
            return cv2.cvtColor(img, codes[enc])
    return None


def sliding_filter(x, win, mode):
    """对 1D 序列做滑动窗口滤波。win<=1 或 mode=无滤波 时原样返回。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if mode == FILTER_NONE or win <= 1 or n == 0:
        return x.copy()
    win = int(min(max(win, 1), n))
    if mode == FILTER_MEAN:
        k = np.ones(win, dtype=float) / win
        return np.convolve(x, k, mode="same")
    if mode == FILTER_MEDIAN:
        half = win // 2
        # 边界用边缘值填充,再用滑动窗口中值(比逐点 Python 循环快很多)
        pad = np.pad(x, (half, win - 1 - half), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(pad, win)
        return np.median(windows, axis=-1)
    return x.copy()


def quat_to_euler_zyx(w, x, y, z):
    """四元数 (w,x,y,z) → roll,pitch,yaw (rad), ZYX / yaw-pitch-roll。

    范数过小的样本返回 NaN。与 ROS tf.transformations.euler_from_quaternion 一致。
    """
    w = np.asarray(w, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    ok = n > 1e-6
    # 归一化;无效处置 1,避免除零,后面再盖成 NaN
    n_safe = np.where(ok, n, 1.0)
    w, x, y, z = w / n_safe, x / n_safe, y / n_safe, z / n_safe

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    roll = np.where(ok, roll, np.nan)
    pitch = np.where(ok, pitch, np.nan)
    yaw = np.where(ok, yaw, np.nan)
    return roll, pitch, yaw


def _fill_nan_1d(x):
    """线性插值填 NaN,供滤波用;全是 NaN 则返回 0。"""
    y = np.asarray(x, dtype=float).copy()
    nans = ~np.isfinite(y)
    if not nans.any():
        return y
    if nans.all():
        return np.zeros_like(y)
    idx = np.arange(len(y))
    good = ~nans
    y[nans] = np.interp(idx[nans], idx[good], y[good])
    return y


def _setup_cn_font():
    try:
        from eval_map import setup_cn_font
        setup_cn_font()
    except Exception:
        pass


class LoadThread(QThread):
    """后台打开 bag 列 topic。skip_index 避免扫每条消息索引。"""
    done = pyqtSignal(object, str)   # (info dict | None, 错误信息)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            try:
                bag = rosbag.Bag(self.path, "r", skip_index=True)
            except TypeError:
                bag = rosbag.Bag(self.path, "r")
            topics = bag.get_type_and_topic_info().topics
            info = {
                "start": bag.get_start_time(),
                "end": bag.get_end_time(),
                "topics": {
                    name: (t.msg_type, t.message_count)
                    for name, t in sorted(topics.items())
                },
            }
            bag.close()
            self.done.emit(info, "")
        except Exception as e:
            self.done.emit(None, str(e))


class ExportThread(QThread):
    """按时间区间导出子包, raw 模式不反序列化, 速度快"""
    progress = pyqtSignal(int)
    done = pyqtSignal(str)  # 空串=成功, 否则为错误信息

    def __init__(self, in_path, out_path, t0, t1):
        super().__init__()
        self.in_path, self.out_path = in_path, out_path
        self.t0, self.t1 = t0, t1
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            span = max(self.t1 - self.t0, 1e-6)
            with rosbag.Bag(self.in_path, "r") as inbag, \
                 rosbag.Bag(self.out_path, "w") as outbag:
                it = inbag.read_messages(
                    start_time=rospy.Time.from_sec(self.t0),
                    end_time=rospy.Time.from_sec(self.t1),
                    raw=True, return_connection_header=True)
                last_pct = -1
                for topic, raw_msg, t, conn_header in it:
                    if self._abort:
                        raise RuntimeError("已取消")
                    outbag.write(topic, raw_msg, t, raw=True,
                                 connection_header=conn_header)
                    pct = int((t.to_sec() - self.t0) / span * 100)
                    if pct != last_pct:
                        last_pct = pct
                        self.progress.emit(min(pct, 100))
            self.progress.emit(100)
            self.done.emit("")
        except Exception as e:
            if os.path.exists(self.out_path):
                try:
                    os.remove(self.out_path)
                except OSError:
                    pass
            self.done.emit(str(e))


class McapConvertThread(QThread):
    """后台把 ROS1-profile MCAP 写成无压缩 .bag。"""
    progress = pyqtSignal(int, int, str)  # (已写条数, 预期总数, 状态)
    done = pyqtSignal(object, str)        # (result dict | None, 错误信息)

    def __init__(self, src, dst, overwrite=False):
        super().__init__()
        self.src, self.dst = src, dst
        self.overwrite = overwrite
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            import mcap_to_rosbag
        except Exception as e:
            self.done.emit(None, "无法加载 mcap 转换模块(需要 rosbags): %s" % e)
            return
        try:
            result = mcap_to_rosbag.convert(
                self.src,
                self.dst,
                remap_images=True,
                remap_livox=True,
                overwrite=self.overwrite,
                progress=lambda n, total, status: self.progress.emit(n, total, status),
                should_abort=lambda: self._abort,
            )
            self.done.emit(result, "")
        except Exception as e:
            self.done.emit(None, str(e))


class Ros2ConvertThread(QThread):
    """后台把 ROS2 rosbag2 目录写成无压缩 .bag。"""
    progress = pyqtSignal(int, int, str)  # (已写条数, 预期总数, 状态)
    done = pyqtSignal(object, str)        # (result dict | None, 错误信息)

    def __init__(self, src, dst, overwrite=False):
        super().__init__()
        self.src, self.dst = src, dst
        self.overwrite = overwrite
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            import ros2_to_rosbag
        except Exception as e:
            self.done.emit(None, "无法加载 ROS2 转换模块(需要 rosbags): %s" % e)
            return
        try:
            result = ros2_to_rosbag.convert(
                self.src,
                self.dst,
                overwrite=self.overwrite,
                progress=lambda n, total, status: self.progress.emit(n, total, status),
                should_abort=lambda: self._abort,
            )
            self.done.emit(result, "")
        except Exception as e:
            self.done.emit(None, str(e))


class PlayThread(QThread):
    """按消息时间戳节奏播放图像 topic"""
    frame = pyqtSignal(QImage, float)  # (图像, 相对包头的秒数)
    done = pyqtSignal()

    def __init__(self, path, topic, start_offset, bag_start, speed, paused=False):
        super().__init__()
        self.path, self.topic = path, topic
        self.start_offset = start_offset
        self.bag_start = bag_start
        self.speed = speed
        self._paused = paused
        self._stop = False

    def set_speed(self, s):
        self.speed = s

    def set_paused(self, p):
        self._paused = p

    def is_paused(self):
        return self._paused

    def stop(self):
        self._stop = True

    def run(self):
        try:
            with rosbag.Bag(self.path, "r") as bag:
                types = bag.get_type_and_topic_info().topics
                datatype = types[self.topic].msg_type
                it = bag.read_messages(
                    topics=[self.topic],
                    start_time=rospy.Time.from_sec(self.bag_start + self.start_offset))
                prev_t = None
                got_frame = False
                for _, msg, t in it:
                    if self._stop:
                        break
                    # 第一帧先画出来,拖进度条暂停时才能看到图;之后才按暂停卡住
                    if got_frame:
                        while self._paused and not self._stop:
                            time.sleep(0.05)
                            prev_t = None  # 暂停后不追帧
                        if self._stop:
                            break
                        now = time.monotonic()
                        if prev_t is not None:
                            wait = (t.to_sec() - prev_msg_t) / self.speed - (now - prev_t)
                            deadline = now + min(wait, 1.0) if wait > 0 else now
                            while time.monotonic() < deadline and not self._stop and not self._paused:
                                time.sleep(0.02)

                    rgb = msg_to_rgb(msg, datatype)
                    if rgb is None:
                        continue
                    prev_t = time.monotonic()
                    prev_msg_t = t.to_sec()
                    h, w = rgb.shape[:2]
                    qimg = QImage(np.ascontiguousarray(rgb).data,
                                  w, h, w * 3, QImage.Format_RGB888).copy()
                    self.frame.emit(qimg, t.to_sec() - self.bag_start)
                    got_frame = True
        except Exception:
            pass
        self.done.emit()


class ImageSaveThread(QThread):
    """按指定频率从 bag 的一个图像 topic 导出 PNG 图片。"""
    progress = pyqtSignal(int, int)  # (已扫描消息数, 预期消息数)
    done = pyqtSignal(int, int, str, bool)  # (保存数, 扫描数, 错误, 是否停止)

    def __init__(self, path, topic, bag_start, frequency, output_dir,
                 expected_count=0):
        super().__init__()
        self.path = path
        self.topic = topic
        self.bag_start = bag_start
        self.frequency = frequency
        self.output_dir = output_dir
        self.expected_count = expected_count
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        saved = scanned = 0
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with rosbag.Bag(self.path, "r") as bag:
                topics = bag.get_type_and_topic_info().topics
                datatype = topics[self.topic].msg_type
                last_saved_t = None
                min_dt = 1.0 / self.frequency
                for _, msg, stamp in bag.read_messages(topics=[self.topic]):
                    if self._abort:
                        break
                    scanned += 1
                    t = stamp.to_sec()
                    if last_saved_t is None or t - last_saved_t >= min_dt:
                        rgb = msg_to_rgb(msg, datatype)
                        if rgb is not None:
                            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                            offset = max(0.0, t - self.bag_start)
                            filename = "image_%06d_t%.6f.png" % (saved + 1, offset)
                            path = os.path.join(self.output_dir, filename)
                            suffix = 1
                            while os.path.exists(path):
                                filename = "image_%06d_t%.6f_%d.png" % (
                                    saved + 1, offset, suffix)
                                path = os.path.join(self.output_dir, filename)
                                suffix += 1
                            if not cv2.imwrite(path, bgr):
                                raise IOError("无法写入图片: " + path)
                            saved += 1
                            last_saved_t = t
                    if scanned % 50 == 0:
                        self.progress.emit(scanned, self.expected_count)
            self.progress.emit(scanned, self.expected_count)
            self.done.emit(saved, scanned, "", self._abort)
        except Exception as e:
            self.done.emit(saved, scanned, str(e), self._abort)


class ImuLoadThread(QThread):
    """后台把 bag 里指定 Imu topic 全量读进内存。"""
    progress = pyqtSignal(int, int)  # (已读条数, 预期总数; 总数未知时为 0)
    done = pyqtSignal(object, str)   # (dict | None, 错误信息)

    def __init__(self, path, topic, bag_start, expected_count=0):
        super().__init__()
        self.path, self.topic, self.bag_start = path, topic, bag_start
        self.expected_count = max(int(expected_count), 0)

    def run(self):
        try:
            total = self.expected_count
            # 有预期条数时预分配,大包避免 list 反复扩容
            if total > 0:
                t = np.empty(total, dtype=np.float64)
                ax = np.empty(total, dtype=np.float64)
                ay = np.empty(total, dtype=np.float64)
                az = np.empty(total, dtype=np.float64)
                wx = np.empty(total, dtype=np.float64)
                wy = np.empty(total, dtype=np.float64)
                wz = np.empty(total, dtype=np.float64)
                qw = np.empty(total, dtype=np.float64)
                qx = np.empty(total, dtype=np.float64)
                qy = np.empty(total, dtype=np.float64)
                qz = np.empty(total, dtype=np.float64)
                use_arr = True
            else:
                t, ax, ay, az = [], [], [], []
                wx, wy, wz = [], [], []
                qw, qx, qy, qz = [], [], [], []
                use_arr = False

            last_pct = -1
            n = 0
            self.progress.emit(0, total)
            with rosbag.Bag(self.path, "r") as bag:
                for _, msg, stamp in bag.read_messages(topics=[self.topic]):
                    if use_arr and n >= total:
                        # 索引计数偏少时扩成 list 继续
                        t = list(t[:n]); ax = list(ax[:n]); ay = list(ay[:n])
                        az = list(az[:n]); wx = list(wx[:n]); wy = list(wy[:n])
                        wz = list(wz[:n]); qw = list(qw[:n]); qx = list(qx[:n])
                        qy = list(qy[:n]); qz = list(qz[:n])
                        use_arr = False
                    if use_arr:
                        t[n] = stamp.to_sec() - self.bag_start
                        ax[n] = msg.linear_acceleration.x
                        ay[n] = msg.linear_acceleration.y
                        az[n] = msg.linear_acceleration.z
                        wx[n] = msg.angular_velocity.x
                        wy[n] = msg.angular_velocity.y
                        wz[n] = msg.angular_velocity.z
                        o = msg.orientation
                        qw[n], qx[n], qy[n], qz[n] = o.w, o.x, o.y, o.z
                    else:
                        t.append(stamp.to_sec() - self.bag_start)
                        ax.append(msg.linear_acceleration.x)
                        ay.append(msg.linear_acceleration.y)
                        az.append(msg.linear_acceleration.z)
                        wx.append(msg.angular_velocity.x)
                        wy.append(msg.angular_velocity.y)
                        wz.append(msg.angular_velocity.z)
                        o = msg.orientation
                        qw.append(o.w); qx.append(o.x); qy.append(o.y); qz.append(o.z)
                    n += 1
                    if total > 0:
                        pct = min(int(n * 100 / total), 99)
                    else:
                        pct = n
                    if pct != last_pct and (total > 0 or n % 500 == 0):
                        last_pct = pct
                        self.progress.emit(n, total)
            if n == 0:
                self.done.emit(None, "topic 中没有消息: %s" % self.topic)
                return
            self.progress.emit(n, total if total > 0 else n)
            if use_arr:
                t, ax, ay, az = t[:n], ax[:n], ay[:n], az[:n]
                wx, wy, wz = wx[:n], wy[:n], wz[:n]
                qw, qx, qy, qz = qw[:n], qx[:n], qy[:n], qz[:n]
            else:
                t = np.asarray(t, dtype=np.float64)
                ax = np.asarray(ax, dtype=np.float64)
                ay = np.asarray(ay, dtype=np.float64)
                az = np.asarray(az, dtype=np.float64)
                wx = np.asarray(wx, dtype=np.float64)
                wy = np.asarray(wy, dtype=np.float64)
                wz = np.asarray(wz, dtype=np.float64)
                qw = np.asarray(qw, dtype=np.float64)
                qx = np.asarray(qx, dtype=np.float64)
                qy = np.asarray(qy, dtype=np.float64)
                qz = np.asarray(qz, dtype=np.float64)
            roll, pitch, yaw = quat_to_euler_zyx(qw, qx, qy, qz)
            valid_ratio = float(np.isfinite(roll).mean())
            data = {
                "t": t, "ax": ax, "ay": ay, "az": az,
                "wx": wx, "wy": wy, "wz": wz,
                "roll": roll, "pitch": pitch, "yaw": yaw,
                "has_orient": valid_ratio >= 0.5,
                "orient_valid_ratio": valid_ratio,
                "topic": self.topic,
                "n": n,
                "duration": float(t[-1] - t[0]) if n > 1 else 0.0,
            }
            dur = data["duration"]
            data["rate"] = (n - 1) / dur if dur > 1e-6 else 0.0
            self.done.emit(data, "")
        except Exception as e:
            self.done.emit(None, str(e))


class BagTool(QMainWindow):
    # 点云页: 把当前时刻多雷达一帧送到 LiDAR↔LiDAR 标定页
    # (bag路径, bag起始unix时间, 相对秒, 主(topic,mtype), [(topic,mtype),...])
    sig_l2l_extract = pyqtSignal(str, float, float, object, object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ROS Bag 裁剪 / 播放工具")
        self.resize(1280, 720)
        self.bag_path = ""
        self.bag_info = None
        self.load_th = self.export_th = self.play_th = self.imu_th = None
        self.img_save_th = None
        self.mcap_th = self.ros2_th = None
        self.slider_pressed = False
        self.imu_data = None
        self.imu_fig = self.imu_canvas = self.imu_toolbar = None
        self._imu_req = 0  # 换包/重读时递增,丢弃过期的加载结果
        self._imu_filt_cache = {}  # (key, mode, win, work_step) -> series
        self._imu_line_objs = []   # [(Line2D, key), ...]
        self._imu_ignore_xlim = False
        self.cloud_th = None
        self.cloud_times = None    # 各帧相对包头的秒数
        self.cloud_topics = []     # [(name, mtype, count), ...]
        self._cloud_req = 0        # 换包/换 topic 时递增,丢弃过期的取帧结果
        self._cloud_cur = None     # 当前帧 (idx, xyz, fields)
        self._cloud_pcd = None     # 给 pcl_viewer 用的临时 pcd 路径
        self.proj_th = None
        self.proj_times = None     # 投影页: 雷达各帧相对包头的秒数
        self._proj_req = 0         # 换包/换 topic 时递增,丢弃过期的取帧结果
        self._proj_cur = None      # 当前帧 (idx, xyz, fields, rgb, dt)
        self._proj_img = None      # 最近一次叠加结果(RGB),给「保存图片」用
        self._extra_calibs = []    # 「浏览…」选过的标定文件路径
        self._build_ui()

    # ---------- UI ----------
    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(splitter)

        # ---- 左侧: 选包 + 信息 + 导出 ----
        left = QWidget()
        lv = QVBoxLayout(left)

        row = QHBoxLayout()
        self.btn_open = QPushButton("选择 Bag...")
        self.btn_open.clicked.connect(self.choose_bag)
        self.lbl_path = QLabel("未选择")
        self.lbl_path.setWordWrap(True)
        self.lbl_path.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self.lbl_path.setToolTip("选中后可用 Ctrl+C 复制路径")
        self.btn_copy_path = QPushButton("复制路径")
        self.btn_copy_path.setEnabled(False)
        self.btn_copy_path.setToolTip("把当前 bag 路径复制到剪贴板")
        self.btn_copy_path.clicked.connect(self.copy_bag_path)
        row.addWidget(self.btn_open)
        row.addWidget(self.lbl_path, 1)
        row.addWidget(self.btn_copy_path)
        lv.addLayout(row)

        self.txt_info = QTextEdit()
        self.txt_info.setReadOnly(True)
        lv.addWidget(self.txt_info, 1)

        grp_mcap = QGroupBox("MCAP 转 Bag（无压缩）")
        gm = QGridLayout(grp_mcap)
        gm.addWidget(QLabel("MCAP:"), 0, 0)
        self.edit_mcap = QLineEdit()
        self.edit_mcap.setPlaceholderText("MetaCam 的 data_raw.mcap")
        gm.addWidget(self.edit_mcap, 0, 1, 1, 2)
        self.btn_mcap_browse = QPushButton("浏览…")
        self.btn_mcap_browse.clicked.connect(self.choose_mcap)
        gm.addWidget(self.btn_mcap_browse, 0, 3)
        gm.addWidget(QLabel("输出:"), 1, 0)
        self.edit_mcap_out = QLineEdit()
        gm.addWidget(self.edit_mcap_out, 1, 1, 1, 3)
        self.btn_mcap = QPushButton("转换")
        self.btn_mcap.clicked.connect(self.do_mcap_convert)
        self.bar_mcap = QProgressBar()
        self.bar_mcap.setRange(0, 100)
        self.bar_mcap.setValue(0)
        self.bar_mcap.setFormat("%p%")
        gm.addWidget(self.btn_mcap, 2, 0)
        gm.addWidget(self.bar_mcap, 2, 1, 1, 3)
        self.lbl_mcap = QLabel(
            "图像 foxglove→sensor_msgs，Livox→livox_ros_driver；写出无压缩 ROS1 bag")
        self.lbl_mcap.setWordWrap(True)
        gm.addWidget(self.lbl_mcap, 3, 0, 1, 4)
        lv.addWidget(grp_mcap)

        grp_ros2 = QGroupBox("ROS2 Bag 转 Bag（无压缩）")
        gr = QGridLayout(grp_ros2)
        gr.addWidget(QLabel("ROS2:"), 0, 0)
        self.edit_ros2 = QLineEdit()
        self.edit_ros2.setPlaceholderText("含 metadata.yaml 的 rosbag2 目录")
        gr.addWidget(self.edit_ros2, 0, 1, 1, 2)
        self.btn_ros2_browse = QPushButton("浏览…")
        self.btn_ros2_browse.clicked.connect(self.choose_ros2)
        gr.addWidget(self.btn_ros2_browse, 0, 3)
        gr.addWidget(QLabel("输出:"), 1, 0)
        self.edit_ros2_out = QLineEdit()
        gr.addWidget(self.edit_ros2_out, 1, 1, 1, 3)
        self.btn_ros2 = QPushButton("转换")
        self.btn_ros2.clicked.connect(self.do_ros2_convert)
        self.bar_ros2 = QProgressBar()
        self.bar_ros2.setRange(0, 100)
        self.bar_ros2.setValue(0)
        self.bar_ros2.setFormat("%p%")
        gr.addWidget(self.btn_ros2, 2, 0)
        gr.addWidget(self.bar_ros2, 2, 1, 1, 3)
        self.lbl_ros2 = QLabel("CDR → ROS1 序列化,写出无压缩 bag")
        self.lbl_ros2.setWordWrap(True)
        gr.addWidget(self.lbl_ros2, 3, 0, 1, 4)
        lv.addWidget(grp_ros2)

        grp = QGroupBox("导出子包 (相对包头的秒数)")
        g = QGridLayout(grp)
        self.spin_start = QDoubleSpinBox()
        self.spin_end = QDoubleSpinBox()
        for s in (self.spin_start, self.spin_end):
            s.setDecimals(2)
            s.setSingleStep(1.0)
        g.addWidget(QLabel("起始 (s):"), 0, 0)
        g.addWidget(self.spin_start, 0, 1)
        g.addWidget(QLabel("结束 (s):"), 0, 2)
        g.addWidget(self.spin_end, 0, 3)
        g.addWidget(QLabel("输出:"), 1, 0)
        self.edit_out = QLineEdit()
        g.addWidget(self.edit_out, 1, 1, 1, 3)
        self.btn_export = QPushButton("导出")
        self.btn_export.clicked.connect(self.do_export)
        self.bar = QProgressBar()
        g.addWidget(self.btn_export, 2, 0)
        g.addWidget(self.bar, 2, 1, 1, 3)
        lv.addWidget(grp)

        # ---- 右侧: 图像播放 / IMU 曲线 / 点云 ----
        right_tabs = QTabWidget()
        self.right_tabs = right_tabs

        # -- 图像播放页 --
        img_page = QWidget()
        rv = QVBoxLayout(img_page)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("图像 topic:"))
        self.combo_topic = QComboBox()
        self.combo_topic.currentIndexChanged.connect(self._on_image_topic_changed)
        row2.addWidget(self.combo_topic, 1)
        row2.addWidget(QLabel("倍速:"))
        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.5", "1.0", "2.0", "4.0"])
        self.combo_speed.setCurrentText("1.0")
        self.combo_speed.currentTextChanged.connect(self.change_speed)
        row2.addWidget(self.combo_speed)
        rv.addLayout(row2)

        self.lbl_img = QLabel("图像显示区")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setStyleSheet("background:#222;color:#888;")
        self.lbl_img.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lbl_img.setMinimumSize(320, 240)
        rv.addWidget(self.lbl_img, 1)

        row3 = QHBoxLayout()
        self.btn_play = QPushButton("播放")
        self.btn_play.clicked.connect(self.toggle_play)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(lambda: setattr(self, "slider_pressed", True))
        self.slider.sliderReleased.connect(self.seek)
        self.lbl_time = QLabel("0.0 / 0.0 s")
        row3.addWidget(self.btn_play)
        row3.addWidget(self.slider, 1)
        row3.addWidget(self.lbl_time)
        rv.addLayout(row3)

        img_export = QGroupBox("图片导出（当前 topic）")
        ie = QGridLayout(img_export)
        ie.addWidget(QLabel("保存频率:"), 0, 0)
        self.spin_img_frequency = QDoubleSpinBox()
        self.spin_img_frequency.setRange(0.01, 1000.0)
        self.spin_img_frequency.setDecimals(2)
        self.spin_img_frequency.setSingleStep(0.5)
        self.spin_img_frequency.setValue(1.0)
        self.spin_img_frequency.setSuffix(" Hz")
        ie.addWidget(self.spin_img_frequency, 0, 1)
        ie.addWidget(QLabel("保存目录:"), 0, 2)
        self.edit_img_dir = QLineEdit()
        self.edit_img_dir.setPlaceholderText("选择图片保存目录")
        ie.addWidget(self.edit_img_dir, 0, 3)
        self.btn_img_dir = QPushButton("浏览…")
        self.btn_img_dir.clicked.connect(self.choose_image_dir)
        ie.addWidget(self.btn_img_dir, 0, 4)
        self.btn_img_save = QPushButton("保存图片")
        self.btn_img_save.clicked.connect(self.save_images)
        self.btn_img_save.setEnabled(False)
        ie.addWidget(self.btn_img_save, 1, 0)
        self.btn_img_save_stop = QPushButton("停止")
        self.btn_img_save_stop.clicked.connect(self.stop_image_save)
        self.btn_img_save_stop.setEnabled(False)
        ie.addWidget(self.btn_img_save_stop, 1, 1)
        self.bar_img_save = QProgressBar()
        self.bar_img_save.setRange(0, 100)
        self.bar_img_save.setValue(0)
        self.bar_img_save.setFormat("%p%")
        ie.addWidget(self.bar_img_save, 1, 2, 1, 2)
        self.lbl_img_save = QLabel("按消息时间戳抽样，首张有效图片会保存")
        self.lbl_img_save.setWordWrap(True)
        ie.addWidget(self.lbl_img_save, 2, 0, 1, 5)
        rv.addWidget(img_export)
        right_tabs.addTab(img_page, "图像播放")

        # -- IMU 曲线页 --
        imu_page = QWidget()
        iv = QVBoxLayout(imu_page)

        row_imu = QHBoxLayout()
        row_imu.addWidget(QLabel("IMU topic:"))
        self.combo_imu = QComboBox()
        row_imu.addWidget(self.combo_imu, 1)
        self.btn_imu = QPushButton("读取并绘制")
        self.btn_imu.clicked.connect(self.load_imu)
        self.btn_imu.setEnabled(False)
        row_imu.addWidget(self.btn_imu)
        iv.addLayout(row_imu)

        row_ch = QHBoxLayout()
        row_ch.addWidget(QLabel("曲线:"))
        self.imu_chs = {}
        # 默认勾选角速度/加速度三轴;姿态等读到有效 orientation 再开
        default_on = {"wx", "wy", "wz", "ax", "ay", "az"}
        for key, label, group, _color in IMU_CHANNELS:
            cb = QCheckBox(label)
            cb.setChecked(key in default_on)
            cb.setEnabled(group != "orient")
            cb.stateChanged.connect(self.redraw_imu)
            self.imu_chs[key] = cb
            row_ch.addWidget(cb)
        btn_all = QPushButton("全选")
        btn_all.setFixedWidth(48)
        btn_all.clicked.connect(lambda: self._set_imu_chs(True))
        btn_none = QPushButton("全清")
        btn_none.setFixedWidth(48)
        btn_none.clicked.connect(lambda: self._set_imu_chs(False))
        row_ch.addWidget(btn_all)
        row_ch.addWidget(btn_none)
        row_ch.addStretch(1)
        iv.addLayout(row_ch)

        row_filt = QHBoxLayout()
        row_filt.addWidget(QLabel("滑动滤波:"))
        self.combo_filt = QComboBox()
        self.combo_filt.addItems([FILTER_NONE, FILTER_MEAN, FILTER_MEDIAN])
        self.combo_filt.currentTextChanged.connect(self.redraw_imu)
        row_filt.addWidget(self.combo_filt)
        row_filt.addWidget(QLabel("窗口:"))
        self.spin_win = QSpinBox()
        self.spin_win.setRange(1, 100000)
        self.spin_win.setValue(21)
        self.spin_win.setSingleStep(2)
        self.spin_win.setToolTip("滑动窗口长度(样本数)。奇数对中值滤波更合适。")
        self.spin_win.valueChanged.connect(self._update_win_hint)
        self.spin_win.valueChanged.connect(self.redraw_imu)
        row_filt.addWidget(self.spin_win)
        self.lbl_win = QLabel("(~0.0 s)")
        row_filt.addWidget(self.lbl_win)
        row_filt.addWidget(QLabel("显示:"))
        self.combo_plot_style = QComboBox()
        self.combo_plot_style.addItems([PLOT_LINE, PLOT_RAW])
        self.combo_plot_style.setToolTip("原始散点: 逐样本画点,不连线,不做滑动滤波")
        self.combo_plot_style.currentTextChanged.connect(self._on_imu_plot_style_changed)
        self.combo_plot_style.currentTextChanged.connect(self.redraw_imu)
        row_filt.addWidget(self.combo_plot_style)
        row_filt.addStretch(1)
        iv.addLayout(row_filt)

        self.lbl_imu = QLabel("选择 bag 后点「读取并绘制」;勾选下方通道决定画哪些曲线")
        self.lbl_imu.setWordWrap(True)
        iv.addWidget(self.lbl_imu)

        self.bar_imu = QProgressBar()
        self.bar_imu.setRange(0, 100)
        self.bar_imu.setValue(0)
        self.bar_imu.setTextVisible(True)
        self.bar_imu.setFormat("%p%")
        self.bar_imu.setVisible(False)
        iv.addWidget(self.bar_imu)

        self.imu_plot_host = QVBoxLayout()
        iv.addLayout(self.imu_plot_host, 1)
        right_tabs.addTab(imu_page, "IMU 曲线")

        # -- 点云页 --
        right_tabs.addTab(self._build_cloud_page(), "点云")

        # -- 点云投影页 --
        right_tabs.addTab(self._build_proj_page(), "点云投影")

        # -- 多雷达叠画验证(页 6 标完外参后来这里翻帧看齐不齐) --
        right_tabs.addTab(self._build_l2l_page(), "LiDAR叠画")

        splitter.addWidget(left)
        splitter.addWidget(right_tabs)
        splitter.setSizes([420, 860])

    def _build_cloud_page(self):
        """点云页: topic 下拉 + VTK 视图 + 按帧索引的进度条。"""
        page = QWidget()
        cv_ = QVBoxLayout(page)

        if cloud_view is None:
            lb = QLabel("点云页不可用(缺少 VTK):\n\n%s\n\n(其它页不受影响)" % CLOUD_ERR)
            lb.setAlignment(Qt.AlignCenter)
            lb.setWordWrap(True)
            cv_.addWidget(lb)
            self.cloud_canvas = None
            return page

        row = QHBoxLayout()
        row.addWidget(QLabel("点云 topic:"))
        self.combo_cloud = QComboBox()
        row.addWidget(self.combo_cloud, 1)
        self.btn_cloud = QPushButton("加载")
        self.btn_cloud.clicked.connect(self.load_cloud)
        self.btn_cloud.setEnabled(False)
        row.addWidget(self.btn_cloud)
        cv_.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("着色:"))
        self.combo_cloud_color = QComboBox()
        self.combo_cloud_color.addItems([
            cloud_view.COLOR_Z, cloud_view.COLOR_INTENSITY,
            cloud_view.COLOR_DIST, cloud_view.COLOR_SOLID])
        self.combo_cloud_color.setToolTip(
            "高度 z / 强度(intensity、reflectivity) / 距离 / 单色。\n"
            "加载后若有线号字段,会再出现「线号」。")
        self.combo_cloud_color.currentTextChanged.connect(self._recolor_cloud)
        row2.addWidget(self.combo_cloud_color)
        row2.addWidget(QLabel("点大小:"))
        self.spin_cloud_size = QSpinBox()
        self.spin_cloud_size.setRange(1, 10)
        self.spin_cloud_size.setValue(2)
        self.spin_cloud_size.valueChanged.connect(
            lambda v: self.cloud_canvas.set_point_size(v))
        row2.addWidget(self.spin_cloud_size)
        self.ck_cloud_axes = QCheckBox("显示坐标轴")
        self.ck_cloud_axes.setChecked(True)
        self.ck_cloud_axes.setToolTip("在原点画 XYZ 坐标轴（红 X / 绿 Y / 蓝 Z）")
        self.ck_cloud_axes.toggled.connect(
            lambda v: self.cloud_canvas.set_axes_visible(v))
        row2.addWidget(self.ck_cloud_axes)
        btn_reset = QPushButton("重置视角")
        btn_reset.clicked.connect(lambda: self.cloud_canvas.reset_view())
        row2.addWidget(btn_reset)
        self.btn_pcl = QPushButton("用 pcl_viewer 打开当前帧")
        self.btn_pcl.clicked.connect(self.open_in_pcl_viewer)
        self.btn_pcl.setEnabled(False)
        row2.addWidget(self.btn_pcl)
        self.btn_l2l = QPushButton("抽当前时刻到 LiDAR 标定")
        self.btn_l2l.setToolTip(
            "以当前点云 topic 为主雷达,其它点云 topic 为从雷达;\n"
            "按当前帧时刻各取最近一帧,送到「6. LiDAR↔LiDAR」页")
        self.btn_l2l.clicked.connect(self.export_to_l2l)
        self.btn_l2l.setEnabled(False)
        row2.addWidget(self.btn_l2l)
        row2.addStretch(1)
        cv_.addLayout(row2)

        row_i = QHBoxLayout()
        row_i.addWidget(QLabel("强度过滤:"))
        self.sl_imin = QSlider(Qt.Horizontal)
        self.sl_imin.setRange(0, 2550)
        self.sl_imin.setValue(0)
        self.sl_imin.setEnabled(False)
        self.sl_imin.setToolTip("只显示强度 ≥ 阈值的点。0 = 不过滤。拖动立即生效,不用重新加载。")
        self.sl_imin.valueChanged.connect(self._on_imin_slider)
        row_i.addWidget(self.sl_imin, 1)
        row_i.addWidget(QLabel("≥"))
        self.sp_imin = QDoubleSpinBox()
        self.sp_imin.setRange(0.0, 255.0)
        self.sp_imin.setDecimals(1)
        self.sp_imin.setSingleStep(1.0)
        self.sp_imin.setValue(0.0)
        self.sp_imin.setEnabled(False)
        self.sp_imin.valueChanged.connect(self._on_imin_spin)
        row_i.addWidget(self.sp_imin)
        self.lbl_ifilt = QLabel("显示全部")
        self.lbl_ifilt.setMinimumWidth(140)
        row_i.addWidget(self.lbl_ifilt)
        cv_.addLayout(row_i)
        self._i_scale = 10.0   # slider = intensity * scale
        self._imax = 255.0

        row_r = QHBoxLayout()
        self.ck_cloud_range = QCheckBox("距离过滤:")
        self.ck_cloud_range.setToolTip("按点到雷达坐标原点的三维直线距离过滤,单位米。")
        self.ck_cloud_range.toggled.connect(self._on_cloud_range_enabled)
        row_r.addWidget(self.ck_cloud_range)
        row_r.addWidget(QLabel("最小"))
        self.sp_cloud_range_min = QDoubleSpinBox()
        self.sp_cloud_range_min.setRange(0.0, 10000.0)
        self.sp_cloud_range_min.setDecimals(1)
        self.sp_cloud_range_min.setSingleStep(1.0)
        self.sp_cloud_range_min.setSuffix(" m")
        self.sp_cloud_range_min.setValue(0.0)
        self.sp_cloud_range_min.setEnabled(False)
        self.sp_cloud_range_min.valueChanged.connect(self._on_cloud_range_min)
        row_r.addWidget(self.sp_cloud_range_min)
        row_r.addWidget(QLabel("最大"))
        self.sp_cloud_range_max = QDoubleSpinBox()
        self.sp_cloud_range_max.setRange(0.0, 10000.0)
        self.sp_cloud_range_max.setDecimals(1)
        self.sp_cloud_range_max.setSingleStep(1.0)
        self.sp_cloud_range_max.setSuffix(" m")
        self.sp_cloud_range_max.setValue(200.0)
        self.sp_cloud_range_max.setEnabled(False)
        self.sp_cloud_range_max.valueChanged.connect(self._on_cloud_range_max)
        row_r.addWidget(self.sp_cloud_range_max)
        self.lbl_cloud_range = QLabel("未启用")
        self.lbl_cloud_range.setMinimumWidth(120)
        row_r.addWidget(self.lbl_cloud_range)
        row_r.addStretch(1)
        cv_.addLayout(row_r)

        self.lbl_cloud = QLabel("选择 bag 后挑一个点云 topic,点「加载」")
        self.lbl_cloud.setWordWrap(True)
        cv_.addWidget(self.lbl_cloud)

        self.cloud_canvas = cloud_view.CloudCanvas()
        self.cloud_canvas.setMinimumSize(320, 240)
        cv_.addWidget(self.cloud_canvas, 1)

        row3 = QHBoxLayout()
        self.btn_cloud_prev = QPushButton("◀")
        self.btn_cloud_prev.setFixedWidth(36)
        self.btn_cloud_prev.clicked.connect(lambda: self._step_cloud(-1))
        self.btn_cloud_next = QPushButton("▶")
        self.btn_cloud_next.setFixedWidth(36)
        self.btn_cloud_next.clicked.connect(lambda: self._step_cloud(1))
        self.slider_cloud = QSlider(Qt.Horizontal)
        self.slider_cloud.setRange(0, 0)
        self.slider_cloud.setEnabled(False)
        # 拖动过程中就连续取帧(线程侧只处理最新请求),不等 sliderReleased
        self.slider_cloud.valueChanged.connect(self._on_cloud_slider)
        self.lbl_cloud_frame = QLabel("帧 -/-")
        for w in (self.btn_cloud_prev, self.btn_cloud_next):
            w.setEnabled(False)
        row3.addWidget(self.btn_cloud_prev)
        row3.addWidget(self.slider_cloud, 1)
        row3.addWidget(self.btn_cloud_next)
        row3.addWidget(self.lbl_cloud_frame)
        cv_.addLayout(row3)
        return page

    def _build_proj_page(self):
        """点云投影页: 按标定外参把点云叠到图像上,按雷达帧索引翻帧。"""
        page = QWidget()
        pv = QVBoxLayout(page)

        if proj_view is None:
            lb = QLabel("点云投影页不可用:\n\n%s\n\n(其它页不受影响)" % PROJ_ERR)
            lb.setAlignment(Qt.AlignCenter)
            lb.setWordWrap(True)
            pv.addWidget(lb)
            self.lbl_proj_img = None
            return page

        row = QHBoxLayout()
        row.addWidget(QLabel("标定文件:"))
        self.combo_calib = QComboBox()
        self.combo_calib.setToolTip(
            "列出 analysis/calib/ 里的标定文件;也可以用右边「浏览…」选别处的文件\n"
            "支持本页的 yaml 格式和 FAST-Calib 输出的 *_calib_result.txt")
        self.combo_calib.currentIndexChanged.connect(self._on_calib_changed)
        row.addWidget(self.combo_calib, 1)
        self.btn_calib_browse = QPushButton("浏览…")
        self.btn_calib_browse.setToolTip("选一个标定文件(yaml 或 FAST-Calib 的结果 txt)")
        self.btn_calib_browse.clicked.connect(self.choose_calib)
        row.addWidget(self.btn_calib_browse)
        btn_reload = QPushButton("重新扫描")
        btn_reload.setToolTip("改过 calib/ 里的文件后点这里重新读取")
        btn_reload.clicked.connect(self._reload_calibs)
        row.addWidget(btn_reload)
        pv.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("点云:"))
        self.combo_proj_cloud = QComboBox()
        row2.addWidget(self.combo_proj_cloud, 1)
        row2.addWidget(QLabel("图像:"))
        self.combo_proj_img = QComboBox()
        row2.addWidget(self.combo_proj_img, 1)
        self.btn_proj = QPushButton("加载")
        self.btn_proj.clicked.connect(self.load_proj)
        self.btn_proj.setEnabled(False)
        row2.addWidget(self.btn_proj)
        pv.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("投到:"))
        self.combo_proj_mode = QComboBox()
        self.combo_proj_mode.addItems([proj_view.MODE_UNDIST, proj_view.MODE_RAW])
        self.combo_proj_mode.setToolTip(
            "去畸变图: 先按标定的畸变系数去畸变,再用针孔模型投影(外参就是这么标的)\n"
            "原始图: 不去畸变,直接用鱼眼模型投到原图,视场更完整")
        self.combo_proj_mode.currentTextChanged.connect(self._render_proj)
        row3.addWidget(self.combo_proj_mode)
        row3.addWidget(QLabel("着色:"))
        self.combo_proj_color = QComboBox()
        self.combo_proj_color.addItems(
            [proj_view.COLOR_DEPTH, proj_view.COLOR_INTENSITY, proj_view.COLOR_RING])
        self.combo_proj_color.currentTextChanged.connect(self._render_proj)
        row3.addWidget(self.combo_proj_color)
        row3.addWidget(QLabel("点大小:"))
        self.spin_proj_size = QSpinBox()
        self.spin_proj_size.setRange(1, 9)
        self.spin_proj_size.setValue(3)
        self.spin_proj_size.valueChanged.connect(self._render_proj)
        row3.addWidget(self.spin_proj_size)
        row3.addWidget(QLabel("最远:"))
        self.spin_proj_dist = QDoubleSpinBox()
        self.spin_proj_dist.setRange(0.0, 200.0)
        self.spin_proj_dist.setValue(30.0)
        self.spin_proj_dist.setSuffix(" m")
        self.spin_proj_dist.setToolTip("只画这个距离以内的点,0 表示不限制")
        self.spin_proj_dist.valueChanged.connect(self._render_proj)
        row3.addWidget(self.spin_proj_dist)
        row3.addWidget(QLabel("透明度:"))
        self.spin_proj_alpha = QDoubleSpinBox()
        self.spin_proj_alpha.setRange(0.1, 1.0)
        self.spin_proj_alpha.setSingleStep(0.1)
        self.spin_proj_alpha.setValue(1.0)
        self.spin_proj_alpha.valueChanged.connect(self._render_proj)
        row3.addWidget(self.spin_proj_alpha)
        self.ck_proj_occ = QCheckBox("遮挡剔除")
        self.ck_proj_occ.setToolTip(
            "投影本身不知道遮挡关系,被前景挡住的背景点也会画在前景上。\n"
            "勾上后按 8×8 像素格里的最近深度,把明显更远的点去掉。")
        self.ck_proj_occ.toggled.connect(self._render_proj)
        row3.addWidget(self.ck_proj_occ)
        self.btn_proj_save = QPushButton("保存当前帧")
        self.btn_proj_save.clicked.connect(self.save_proj_frame)
        self.btn_proj_save.setEnabled(False)
        row3.addWidget(self.btn_proj_save)
        row3.addStretch(1)
        pv.addLayout(row3)

        self.lbl_proj = QLabel("选择 bag 后挑标定和 topic,点「加载」")
        self.lbl_proj.setWordWrap(True)
        pv.addWidget(self.lbl_proj)

        self.lbl_proj_img = QLabel("投影显示区")
        self.lbl_proj_img.setAlignment(Qt.AlignCenter)
        self.lbl_proj_img.setStyleSheet("background:#222;color:#888;")
        self.lbl_proj_img.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.lbl_proj_img.setMinimumSize(320, 240)
        pv.addWidget(self.lbl_proj_img, 1)

        row4 = QHBoxLayout()
        self.btn_proj_prev = QPushButton("◀")
        self.btn_proj_prev.setFixedWidth(36)
        self.btn_proj_prev.clicked.connect(lambda: self._step_proj(-1))
        self.btn_proj_next = QPushButton("▶")
        self.btn_proj_next.setFixedWidth(36)
        self.btn_proj_next.clicked.connect(lambda: self._step_proj(1))
        self.slider_proj = QSlider(Qt.Horizontal)
        self.slider_proj.setRange(0, 0)
        self.slider_proj.setEnabled(False)
        self.slider_proj.valueChanged.connect(self._on_proj_slider)
        self.lbl_proj_frame = QLabel("帧 -/-")
        for w in (self.btn_proj_prev, self.btn_proj_next):
            w.setEnabled(False)
        row4.addWidget(self.btn_proj_prev)
        row4.addWidget(self.slider_proj, 1)
        row4.addWidget(self.btn_proj_next)
        row4.addWidget(self.lbl_proj_frame)
        pv.addLayout(row4)

        self._reload_calibs()
        return page

    def _build_l2l_page(self):
        """多雷达叠画: 用标定外参把从雷达变到主雷达坐标系,按主雷达帧翻看。"""
        if l2l_view is None:
            page = QWidget()
            lv = QVBoxLayout(page)
            lb = QLabel("LiDAR叠画页不可用:\n\n%s\n\n(其它页不受影响)" % L2L_ERR)
            lb.setAlignment(Qt.AlignCenter)
            lb.setWordWrap(True)
            lv.addWidget(lb)
            self.l2l_page = None
            return page
        self.l2l_page = l2l_view.L2LVerifyPage()
        return self.l2l_page

    # ---------- 选包 / 读信息 ----------
    def _default_data_dir(self):
        if self.bag_path:
            d = os.path.dirname(self.bag_path)
            if os.path.isdir(d):
                return d
        return os.getcwd()

    def choose_bag(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 Bag", self._default_data_dir(),
            "ROS Bag (*.bag)")
        if path:
            self._load_bag(path)

    def choose_image_dir(self):
        start_dir = self.edit_img_dir.text().strip() or self._default_data_dir()
        path = QFileDialog.getExistingDirectory(self, "选择图片保存目录", start_dir)
        if path:
            self.edit_img_dir.setText(path)

    def save_images(self):
        if not self.bag_info or self.combo_topic.currentData() is None:
            QMessageBox.warning(self, "提示", "请先选择含图像 topic 的 bag")
            return
        if self.img_save_th and self.img_save_th.isRunning():
            return
        output_dir = self.edit_img_dir.text().strip()
        if not output_dir:
            QMessageBox.warning(self, "提示", "请选择图片保存目录")
            return

        topic = self.combo_topic.currentData()
        topic_info = self.bag_info["topics"].get(topic, (None, 0))
        expected_count = topic_info[1]
        self.bar_img_save.setRange(0, max(expected_count, 1))
        self.bar_img_save.setValue(0)
        self.bar_img_save.setFormat("%v/%m")
        self.lbl_img_save.setText("正在导出 %s，频率 %.2f Hz…" % (
            topic, self.spin_img_frequency.value()))
        self.btn_img_save.setEnabled(False)
        self.btn_img_save_stop.setEnabled(True)
        self.btn_img_dir.setEnabled(False)
        self.edit_img_dir.setEnabled(False)
        self.spin_img_frequency.setEnabled(False)
        self.img_save_th = ImageSaveThread(
            self.bag_path, topic, self.bag_info["start"],
            self.spin_img_frequency.value(), output_dir, expected_count)
        self.img_save_th.progress.connect(self._on_image_save_progress)
        self.img_save_th.done.connect(self._on_image_save_done)
        self.img_save_th.finished.connect(self._on_image_save_finished)
        self.img_save_th.start()

    def stop_image_save(self):
        if self.img_save_th and self.img_save_th.isRunning():
            self.img_save_th.abort()
            self.btn_img_save_stop.setEnabled(False)
            self.lbl_img_save.setText("正在停止导出…")

    def _on_image_save_progress(self, scanned, expected):
        if expected > 0:
            self.bar_img_save.setRange(0, expected)
            self.bar_img_save.setValue(min(scanned, expected))

    def _on_image_save_done(self, saved, scanned, err, aborted):
        if self.sender() is not self.img_save_th:
            return
        if self.bag_path != self.img_save_th.path and self.bag_info:
            if self.combo_topic.currentData() is not None:
                self.edit_img_dir.setText(os.path.splitext(self.bag_path)[0] + "_images")
        self.btn_img_save_stop.setEnabled(False)
        self.bar_img_save.setRange(0, max(scanned, 1))
        self.bar_img_save.setValue(scanned)
        self.bar_img_save.setFormat("%v/%m")
        if err:
            self.lbl_img_save.setText("导出失败：已保存 %d 张，扫描 %d 帧" % (
                saved, scanned))
            QMessageBox.warning(self, "图片导出失败", err)
        elif aborted:
            self.lbl_img_save.setText("已停止：保存 %d 张，扫描 %d 帧" % (
                saved, scanned))
        else:
            self.lbl_img_save.setText("导出完成：保存 %d 张，扫描 %d 帧到 %s" % (
                saved, scanned, self.img_save_th.output_dir))

    def _on_image_save_finished(self):
        if self.sender() is not self.img_save_th:
            return
        self.btn_img_save.setEnabled(bool(self.combo_topic.currentData()))
        self.btn_img_dir.setEnabled(True)
        self.edit_img_dir.setEnabled(True)
        self.spin_img_frequency.setEnabled(True)

    def copy_bag_path(self):
        if not self.bag_path:
            return
        QApplication.clipboard().setText(self.bag_path)
        self.btn_copy_path.setText("已复制")
        QTimer.singleShot(1200, lambda: self.btn_copy_path.setText("复制路径"))

    def _load_bag(self, path):
        self.stop_play()
        self._clear_imu()
        self._clear_cloud()
        self._clear_proj()
        self._clear_l2l()
        self.bag_path = path
        self.lbl_path.setText(path)
        self.btn_copy_path.setEnabled(True)
        self.txt_info.setPlainText("读取索引中, 大包请稍候...")
        self.btn_open.setEnabled(False)
        self.load_th = LoadThread(path)
        self.load_th.done.connect(self.on_loaded)
        self.load_th.start()

    def on_loaded(self, info, err):
        self.btn_open.setEnabled(True)
        if info is None:
            self.txt_info.setPlainText("读取失败: " + err)
            return
        self.bag_info = info
        dur = info["end"] - info["start"]
        lines = ["时长: %.2f s" % dur,
                 "起始: %.3f  结束: %.3f" % (info["start"], info["end"]), "",
                 "%-40s %-28s %s" % ("topic", "类型", "数量")]
        self.combo_topic.blockSignals(True)
        self.combo_topic.clear()
        self.combo_imu.clear()
        img_topics = []
        imu_topics = []
        cloud_topics = []
        for name, (mtype, cnt) in info["topics"].items():
            lines.append("%-40s %-28s %d" % (name, mtype, cnt))
            if mtype in IMAGE_TYPES:
                img_topics.append((name, mtype, cnt))
            if mtype == IMU_TYPE:
                imu_topics.append((name, cnt))
            if cloud_view is not None and cloud_view.is_cloud_type(mtype):
                cloud_topics.append((name, mtype, cnt))
        for name, mtype, cnt in sorted(img_topics, key=lambda x: -x[2]):
            self.combo_topic.addItem("%s  (%d帧)" % (name, cnt), name)
        self.combo_topic.blockSignals(False)
        img_save_running = bool(self.img_save_th and self.img_save_th.isRunning())
        self.btn_img_save.setEnabled(bool(img_topics) and not img_save_running)
        if img_topics and not img_save_running:
            base = os.path.splitext(self.bag_path)[0]
            self.edit_img_dir.setText(base + "_images")
        self._fill_cloud_topics(cloud_topics)
        self._fill_proj_topics(cloud_topics, img_topics)
        self._fill_l2l_topics(cloud_topics)
        # 默认优先选 /imu/data
        imu_topics.sort(key=lambda x: (0 if x[0] == DEFAULT_IMU_TOPIC else 1, -x[1]))
        for name, cnt in imu_topics:
            self.combo_imu.addItem("%s  (%d条)" % (name, cnt), name)
        self.btn_imu.setEnabled(bool(imu_topics))
        if imu_topics:
            self.lbl_imu.setText("找到 %d 个 Imu topic,点「读取并绘制」加载全部消息"
                                 % len(imu_topics))
        else:
            self.lbl_imu.setText("此 bag 没有 sensor_msgs/Imu topic")
        self.txt_info.setPlainText("\n".join(lines))

        for s in (self.spin_start, self.spin_end):
            s.setRange(0.0, dur)
        self.spin_start.setValue(0.0)
        self.spin_end.setValue(dur)
        base, ext = os.path.splitext(self.bag_path)
        self.edit_out.setText(base + "_sub" + ext)
        self.lbl_time.setText("0.0 / %.1f s" % dur)
        self.slider.setValue(0)

    # ---------- 导出 ----------
    def do_export(self):
        if self.export_th and self.export_th.isRunning():
            self.export_th.abort()
            return
        if not self.bag_info:
            QMessageBox.warning(self, "提示", "请先选择 bag")
            return
        t0 = self.bag_info["start"] + self.spin_start.value()
        t1 = self.bag_info["start"] + self.spin_end.value()
        if t1 <= t0:
            QMessageBox.warning(self, "提示", "结束时间必须大于起始时间")
            return
        out = self.edit_out.text().strip()
        if not out:
            QMessageBox.warning(self, "提示", "请填写输出路径")
            return
        if os.path.abspath(out) == os.path.abspath(self.bag_path):
            QMessageBox.warning(self, "提示", "输出路径不能与输入相同")
            return
        self.bar.setValue(0)
        self.btn_export.setText("取消")
        self.export_th = ExportThread(self.bag_path, out, t0, t1)
        self.export_th.progress.connect(self.bar.setValue)
        self.export_th.done.connect(self.on_exported)
        self.export_th.start()

    def on_exported(self, err):
        self.btn_export.setText("导出")
        if err:
            QMessageBox.warning(self, "导出失败", err)
        else:
            QMessageBox.information(self, "完成", "已导出: " + self.edit_out.text())

    # ---------- MCAP 转 Bag ----------
    def choose_mcap(self):
        start = self.edit_mcap.text().strip()
        if start and os.path.isdir(os.path.dirname(start)):
            start_dir = os.path.dirname(start)
        else:
            start_dir = self._default_data_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 MCAP", start_dir, "MCAP (*.mcap);;所有文件 (*)")
        if not path:
            return
        old_src = self.edit_mcap.text().strip()
        self.edit_mcap.setText(path)
        old_default = (os.path.splitext(old_src)[0] + ".bag") if old_src else ""
        cur_out = self.edit_mcap_out.text().strip()
        if not cur_out or cur_out == old_default:
            self.edit_mcap_out.setText(os.path.splitext(path)[0] + ".bag")

    def do_mcap_convert(self):
        if self.mcap_th and self.mcap_th.isRunning():
            self.mcap_th.abort()
            self.lbl_mcap.setText("正在取消…")
            return
        src = self.edit_mcap.text().strip()
        dst = self.edit_mcap_out.text().strip()
        if not src:
            self.choose_mcap()
            src = self.edit_mcap.text().strip()
            dst = dst or self.edit_mcap_out.text().strip()
        if not src:
            return
        if not os.path.isfile(src):
            QMessageBox.warning(self, "提示", "找不到 MCAP 文件:\n%s" % src)
            return
        if not dst:
            dst = os.path.splitext(src)[0] + ".bag"
            self.edit_mcap_out.setText(dst)
        if os.path.abspath(dst) == os.path.abspath(src):
            QMessageBox.warning(self, "提示", "输出路径不能与输入相同")
            return
        overwrite = False
        if os.path.exists(dst):
            ret = QMessageBox.question(
                self, "覆盖确认",
                "输出已存在,要覆盖吗?\n%s" % dst,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                return
            overwrite = True
        self.bar_mcap.setRange(0, 0)  # busy until first count
        self.bar_mcap.setValue(0)
        self.btn_mcap.setText("取消")
        self.btn_mcap_browse.setEnabled(False)
        self.lbl_mcap.setText("正在转换(无压缩)…")
        self.mcap_th = McapConvertThread(src, dst, overwrite=overwrite)
        self.mcap_th.progress.connect(self._on_mcap_progress)
        self.mcap_th.done.connect(self._on_mcap_done)
        self.mcap_th.start()

    def _on_mcap_progress(self, done, total, status):
        if total > 0:
            self.bar_mcap.setRange(0, 100)
            pct = min(int(done * 100 / total), 100)
            self.bar_mcap.setValue(pct)
            self.bar_mcap.setFormat("%d / %d  (%d%%)" % (done, total, pct))
        else:
            self.bar_mcap.setRange(0, 0)
            self.bar_mcap.setFormat("%d 条" % done)
        self.lbl_mcap.setText(status)

    def _on_mcap_done(self, result, err):
        self.btn_mcap.setText("转换")
        self.btn_mcap_browse.setEnabled(True)
        self.bar_mcap.setRange(0, 100)
        if result is None:
            self.bar_mcap.setValue(0)
            self.bar_mcap.setFormat("%p%")
            self.lbl_mcap.setText("转换失败: " + err)
            if err != "已取消":
                QMessageBox.warning(self, "MCAP 转换失败", err)
            else:
                self.lbl_mcap.setText("已取消")
            return
        self.bar_mcap.setValue(100)
        self.bar_mcap.setFormat("完成 %d 条" % result.get("n", 0))
        lines = []
        for topic, src_t, dst_t in result.get("topics", []):
            if dst_t != src_t:
                lines.append("%s  %s → %s" % (topic, src_t, dst_t))
            else:
                lines.append("%s  %s" % (topic, src_t))
        self.lbl_mcap.setText("完成 %d 条 → %s" % (result["n"], result["dst"]))
        msg = "已写出无压缩 bag:\n%s\n\n%d 条消息\n\n%s" % (
            result["dst"], result["n"], "\n".join(lines) or "")
        ret = QMessageBox.question(
            self, "转换完成", msg + "\n\n是否现在打开这个 bag?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ret == QMessageBox.Yes:
            self._load_bag(result["dst"])

    # ---------- ROS2 Bag 转 Bag ----------
    def choose_ros2(self):
        start = self.edit_ros2.text().strip()
        if start and os.path.isdir(start):
            start_dir = start
        elif start and os.path.isdir(os.path.dirname(start)):
            start_dir = os.path.dirname(start)
        else:
            start_dir = self._default_data_dir()
        path = QFileDialog.getExistingDirectory(self, "选择 ROS2 bag 目录", start_dir)
        if not path:
            return
        old_src = self.edit_ros2.text().strip()
        self.edit_ros2.setText(path)
        old_default = os.path.join(os.path.dirname(old_src), os.path.basename(old_src) + ".bag") if old_src else ""
        cur_out = self.edit_ros2_out.text().strip()
        if not cur_out or cur_out == old_default:
            self.edit_ros2_out.setText(os.path.join(os.path.dirname(path), os.path.basename(path) + ".bag"))

    def do_ros2_convert(self):
        if self.ros2_th and self.ros2_th.isRunning():
            self.ros2_th.abort()
            self.lbl_ros2.setText("正在取消…")
            return
        src = self.edit_ros2.text().strip()
        dst = self.edit_ros2_out.text().strip()
        if not src:
            self.choose_ros2()
            src = self.edit_ros2.text().strip()
            dst = dst or self.edit_ros2_out.text().strip()
        if not src:
            return
        try:
            import ros2_to_rosbag
            if not ros2_to_rosbag.is_ros2_bag(src):
                QMessageBox.warning(self, "提示", "不是 ROS2 bag 目录(缺少 metadata.yaml):\n%s" % src)
                return
        except Exception as e:
            QMessageBox.warning(self, "提示", "无法加载 ROS2 转换模块: %s" % e)
            return
        if not dst:
            dst = os.path.join(os.path.dirname(src), os.path.basename(src) + ".bag")
            self.edit_ros2_out.setText(dst)
        if os.path.abspath(dst) == os.path.abspath(src):
            QMessageBox.warning(self, "提示", "输出路径不能与输入相同")
            return
        overwrite = False
        if os.path.exists(dst):
            ret = QMessageBox.question(
                self, "覆盖确认",
                "输出已存在,要覆盖吗?\n%s" % dst,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                return
            overwrite = True
        self.bar_ros2.setRange(0, 0)
        self.bar_ros2.setValue(0)
        self.btn_ros2.setText("取消")
        self.btn_ros2_browse.setEnabled(False)
        self.lbl_ros2.setText("正在转换(无压缩)…")
        self.ros2_th = Ros2ConvertThread(src, dst, overwrite=overwrite)
        self.ros2_th.progress.connect(self._on_ros2_progress)
        self.ros2_th.done.connect(self._on_ros2_done)
        self.ros2_th.start()

    def _on_ros2_progress(self, done, total, status):
        if total > 0:
            self.bar_ros2.setRange(0, 100)
            pct = min(int(done * 100 / total), 100)
            self.bar_ros2.setValue(pct)
            self.bar_ros2.setFormat("%d / %d  (%d%%)" % (done, total, pct))
        else:
            self.bar_ros2.setRange(0, 0)
            self.bar_ros2.setFormat("%d 条" % done)
        self.lbl_ros2.setText(status)

    def _on_ros2_done(self, result, err):
        self.btn_ros2.setText("转换")
        self.btn_ros2_browse.setEnabled(True)
        self.bar_ros2.setRange(0, 100)
        if result is None:
            self.bar_ros2.setValue(0)
            self.bar_ros2.setFormat("%p%")
            self.lbl_ros2.setText("转换失败: " + err)
            if err != "已取消":
                QMessageBox.warning(self, "ROS2 转换失败", err)
            else:
                self.lbl_ros2.setText("已取消")
            return
        self.bar_ros2.setValue(100)
        self.bar_ros2.setFormat("完成 %d 条" % result.get("n", 0))
        lines = []
        for topic, src_t, dst_t in result.get("topics", []):
            if dst_t != src_t:
                lines.append("%s  %s → %s" % (topic, src_t, dst_t))
            else:
                lines.append("%s  %s" % (topic, src_t))
        self.lbl_ros2.setText("完成 %d 条 → %s" % (result["n"], result["dst"]))
        msg = "已写出无压缩 bag:\n%s\n\n%d 条消息\n\n%s" % (
            result["dst"], result["n"], "\n".join(lines) or "")
        ret = QMessageBox.question(
            self, "转换完成", msg + "\n\n是否现在打开这个 bag?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ret == QMessageBox.Yes:
            self._load_bag(result["dst"])

    # ---------- 播放 ----------
    def toggle_play(self):
        if self.play_th and self.play_th.isRunning():
            paused = not self.play_th.is_paused()
            self.play_th.set_paused(paused)
            self.btn_play.setText("播放" if paused else "暂停")
            return
        self.start_play(self._slider_offset())

    def start_play(self, offset, paused=False):
        if not self.bag_info or self.combo_topic.currentData() is None:
            QMessageBox.warning(self, "提示", "请先选择含图像 topic 的 bag")
            return
        self.stop_play()
        self.play_th = PlayThread(
            self.bag_path, self.combo_topic.currentData(), offset,
            self.bag_info["start"], float(self.combo_speed.currentText()),
            paused=paused)
        self.play_th.frame.connect(self.on_frame)
        self.play_th.done.connect(self._on_play_done)
        self.play_th.start()
        self.btn_play.setText("播放" if paused else "暂停")

    def _on_play_done(self):
        # 拖动进度条会停掉旧线程再开新线程;旧线程滞后的 done 不能改当前按钮
        if self.sender() is not self.play_th:
            return
        self.btn_play.setText("播放")
        self.play_th = None

    def stop_play(self):
        th = self.play_th
        self.play_th = None
        if th is None:
            return
        for signal, slot in ((th.done, self._on_play_done), (th.frame, self.on_frame)):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        if th.isRunning():
            th.stop()
            th.wait(2000)

    def on_frame(self, qimg, offset):
        pix = QPixmap.fromImage(qimg).scaled(
            self.lbl_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lbl_img.setPixmap(pix)
        dur = self.bag_info["end"] - self.bag_info["start"]
        self.lbl_time.setText("%.1f / %.1f s" % (offset, dur))
        if not self.slider_pressed and dur > 0:
            self.slider.blockSignals(True)
            self.slider.setValue(int(offset / dur * 1000))
            self.slider.blockSignals(False)

    def _slider_offset(self):
        if not self.bag_info:
            return 0.0
        dur = self.bag_info["end"] - self.bag_info["start"]
        return self.slider.value() / 1000.0 * dur

    def seek(self):
        self.slider_pressed = False
        if not self.bag_info or self.combo_topic.currentData() is None:
            return
        offset = self._slider_offset()
        dur = self.bag_info["end"] - self.bag_info["start"]
        self.lbl_time.setText("%.1f / %.1f s" % (offset, dur))
        playing = bool(
            self.play_th and self.play_th.isRunning() and not self.play_th.is_paused())
        # 正在播才从新位置继续播;暂停/未播只跳到该帧,不自动开播
        self.start_play(offset, paused=not playing)

    def _on_image_topic_changed(self, *_):
        topic = self.combo_topic.currentData()
        if not self.bag_info or topic is None:
            return
        if self.play_th and self.play_th.isRunning() and self.play_th.topic == topic:
            return
        offset = self._slider_offset()
        playing = bool(
            self.play_th and self.play_th.isRunning() and not self.play_th.is_paused())
        self.start_play(offset, paused=not playing)

    def change_speed(self, text):
        if self.play_th:
            self.play_th.set_speed(float(text))

    # ---------- IMU ----------
    def _clear_imu(self):
        """换包时清掉已读数据和画布。"""
        self._imu_req += 1
        self.imu_th = None
        self.imu_data = None
        self._imu_filt_cache = {}
        self._clear_imu_plot()
        self.btn_imu.setEnabled(False)
        self.combo_imu.clear()
        self.lbl_imu.setText("选择 bag 后点「读取并绘制」;勾选需要的曲线再画")
        self.lbl_win.setText("(~0.0 s)")
        self.bar_imu.setVisible(False)
        self.bar_imu.setValue(0)
        for key, _lb, group, _c in IMU_CHANNELS:
            cb = self.imu_chs[key]
            if group == "orient":
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.setEnabled(False)
                cb.blockSignals(False)

    def _clear_imu_plot(self):
        self._imu_line_objs = []
        self._imu_ignore_xlim = False
        while self.imu_plot_host.count():
            item = self.imu_plot_host.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.imu_fig = self.imu_canvas = self.imu_toolbar = None

    def _update_win_hint(self, *_):
        rate = self.imu_data["rate"] if self.imu_data else 0.0
        if rate > 1e-6:
            self.lbl_win.setText("(~%.3f s)" % (self.spin_win.value() / rate))
        else:
            self.lbl_win.setText("(~0.0 s)")

    def _imu_plot_raw(self):
        return self.combo_plot_style.currentText() == PLOT_RAW

    def _imu_plot_filter_params(self):
        """连线模式用界面上的滤波; 原始散点为未滤波的原始序列。"""
        if self._imu_plot_raw():
            return FILTER_NONE, 1
        return self.combo_filt.currentText(), self.spin_win.value()

    def _on_imu_plot_style_changed(self, text):
        raw = text == PLOT_RAW
        self.combo_filt.setEnabled(not raw)
        self.spin_win.setEnabled(not raw)

    def _set_imu_chs(self, checked):
        for key, _lb, group, _c in IMU_CHANNELS:
            cb = self.imu_chs[key]
            if group == "orient" and not (self.imu_data and self.imu_data.get("has_orient")):
                continue
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)
        self.redraw_imu()

    def _selected_imu_channels(self):
        """返回 [(key, label, group, color), ...] 仅勾选且数据可用的。"""
        out = []
        has_o = bool(self.imu_data and self.imu_data.get("has_orient"))
        for key, label, group, color in IMU_CHANNELS:
            if not self.imu_chs[key].isChecked():
                continue
            if group == "orient" and not has_o:
                continue
            out.append((key, label, group, color))
        return out

    def _prep_imu_series(self, key, mode, win):
        """对单通道滤波;大包中值在抽样序列上做,并缓存结果。"""
        d = self.imu_data
        n = d["n"]
        raw = d[key]
        # 中值: n*win 过大时先均匀抽到可接受长度再滤
        work_step = 1
        if mode == FILTER_MEDIAN and win > 1 and n * win > IMU_MEDIAN_MEM_LIMIT:
            work_step = max(1, int(np.ceil(n * win / float(IMU_MEDIAN_MEM_LIMIT))))
        cache_key = (key, mode, win, work_step)
        if cache_key in self._imu_filt_cache:
            return self._imu_filt_cache[cache_key], work_step

        if work_step > 1:
            src = raw[::work_step]
            # 窗口按抽样比例缩小,近似保持同样时间尺度
            win_w = max(1, int(round(win / float(work_step))))
        else:
            src = raw
            win_w = win

        if key in ("roll", "pitch", "yaw"):
            filled = _fill_nan_1d(src)
            filt = sliding_filter(filled, win_w, mode)
            filt[~np.isfinite(src)] = np.nan
        else:
            filt = sliding_filter(src, win_w, mode)

        self._imu_filt_cache[cache_key] = filt
        return filt, work_step

    def _slice_imu_view(self, key, mode, win, t0, t1):
        """取时间窗 [t0,t1] 内最多 IMU_MAX_PLOT_POINTS 个点(放大时自动变密)。

        窗口足够小时直接对原始片段滤波,可突破全局中值抽样的分辨率上限。
        """
        d = self.imu_data
        t = d["t"]
        raw = d[key]
        n = d["n"]
        if n == 0:
            return np.empty(0), np.empty(0)

        i0 = int(np.searchsorted(t, t0, side="left"))
        i1 = int(np.searchsorted(t, t1, side="right"))
        i0 = max(0, i0 - 1)
        i1 = min(n, i1 + 1)
        n_win = i1 - i0
        if n_win <= 0:
            return np.empty(0), np.empty(0)

        # 窗口内做全分辨率滤波是否划算
        can_full = not (mode == FILTER_MEDIAN and win > 1
                        and n_win * win > IMU_MEDIAN_MEM_LIMIT)

        if can_full:
            pad = win if (mode != FILTER_NONE and win > 1) else 0
            a = max(0, i0 - pad)
            b = min(n, i1 + pad)
            chunk = raw[a:b]
            if key in ("roll", "pitch", "yaw"):
                filled = _fill_nan_1d(chunk)
                filt = sliding_filter(filled, win, mode)
                filt[~np.isfinite(chunk)] = np.nan
            else:
                filt = sliding_filter(chunk, win, mode)
            lo = i0 - a
            hi = lo + n_win
            t_out = t[i0:i1]
            y_out = filt[lo:hi]
        else:
            # 退回全局缓存的抽样滤波序列,再切窗
            series, work_step = self._prep_imu_series(key, mode, win)
            t_work = t[::work_step]
            j0 = int(np.searchsorted(t_work, t0, side="left"))
            j1 = int(np.searchsorted(t_work, t1, side="right"))
            j0 = max(0, j0 - 1)
            j1 = min(len(t_work), j1 + 1)
            t_out = t_work[j0:j1]
            y_out = series[j0:j1]

        m = len(t_out)
        if m == 0:
            return t_out, y_out
        step = max(1, m // IMU_MAX_PLOT_POINTS)
        return t_out[::step], y_out[::step]

    def _on_imu_xlim(self, ax):
        """缩放/平移后按当前视野从原始数据重采样,放大自动变密。"""
        if self._imu_ignore_xlim or not self.imu_data or not self._imu_line_objs:
            return
        xlim = ax.get_xlim()
        self._imu_ignore_xlim = True
        try:
            mode, win = self._imu_plot_filter_params()
            for line, key in self._imu_line_objs:
                tx, yx = self._slice_imu_view(key, mode, win, xlim[0], xlim[1])
                line.set_data(tx, yx)
            if self.imu_canvas is not None:
                self.imu_canvas.draw_idle()
        finally:
            self._imu_ignore_xlim = False

    def load_imu(self):
        if not self.bag_info:
            QMessageBox.warning(self, "提示", "请先选择 bag")
            return
        topic = self.combo_imu.currentData()
        if not topic:
            QMessageBox.warning(self, "提示", "没有可选的 Imu topic")
            return
        if self.imu_th and self.imu_th.isRunning():
            return
        self.btn_imu.setEnabled(False)
        self.lbl_imu.setText("正在读取 %s …" % topic)
        expected = 0
        info = self.bag_info["topics"].get(topic)
        if info:
            expected = int(info[1])
        self.bar_imu.setMaximum(100)
        self.bar_imu.setValue(0)
        if expected > 0:
            self.bar_imu.setFormat("0 / %d" % expected)
        else:
            self.bar_imu.setFormat("%v 条")
        self.bar_imu.setVisible(True)
        self._imu_req += 1
        req = self._imu_req
        self.imu_th = ImuLoadThread(
            self.bag_path, topic, self.bag_info["start"], expected_count=expected)
        self.imu_th.progress.connect(self._on_imu_progress)
        self.imu_th.done.connect(lambda data, err, r=req: self.on_imu_loaded(data, err, r))
        self.imu_th.start()

    def _on_imu_progress(self, done, total):
        topic = self.combo_imu.currentData() or ""
        if total > 0:
            pct = min(int(done * 100 / total), 100)
            self.bar_imu.setValue(pct)
            # 注意: 不能写 "%p%%" % (...), Python % 会把 Qt 的 %p 吃掉并抛错,
            # 导致进度文字一直停在初始的 "0 / N"
            self.bar_imu.setFormat("%d / %d  (%d%%)" % (done, total, pct))
            self.lbl_imu.setText("正在读取 %s … %d / %d" % (topic, done, total))
        else:
            self.bar_imu.setMaximum(max(done, 1))
            self.bar_imu.setValue(done)
            self.bar_imu.setFormat("%d 条" % done)
            self.lbl_imu.setText("正在读取 %s … %d 条" % (topic, done))

    def on_imu_loaded(self, data, err, req):
        if req != self._imu_req:
            return  # 已换包或重新发起读取
        self.btn_imu.setEnabled(self.combo_imu.count() > 0)
        self.bar_imu.setMaximum(100)
        if data is None:
            self.bar_imu.setVisible(False)
            self.lbl_imu.setText("读取失败: " + err)
            QMessageBox.warning(self, "IMU 读取失败", err)
            return
        self.bar_imu.setValue(100)
        self.bar_imu.setFormat("绘图中…")
        self.bar_imu.setVisible(True)
        self.imu_data = data
        self._imu_filt_cache = {}
        # 姿态通道随数据有效性开关
        for key, _lb, group, _c in IMU_CHANNELS:
            if group != "orient":
                continue
            cb = self.imu_chs[key]
            cb.blockSignals(True)
            cb.setEnabled(bool(data.get("has_orient")))
            if not data.get("has_orient"):
                cb.setChecked(False)
            cb.blockSignals(False)
        orient = ("姿态有效 %.0f%%" % (data["orient_valid_ratio"] * 100.0)
                  if data.get("has_orient") else "无有效姿态")
        self.lbl_imu.setText(
            "%s  |  %d 条 / %.1f s / %.1f Hz  |  %s"
            % (data["topic"], data["n"], data["duration"], data["rate"], orient))
        self._update_win_hint()
        self.redraw_imu()
        self.bar_imu.setVisible(False)

    def redraw_imu(self, *_):
        if not self.imu_data:
            return
        try:
            from matplotlib.backends.backend_qt5agg import (
                FigureCanvasQTAgg as FigureCanvas,
                NavigationToolbar2QT as NavToolbar,
            )
            from matplotlib.figure import Figure
        except Exception as ex:
            self.lbl_imu.setText("matplotlib 不可用: %s" % ex)
            return

        _setup_cn_font()
        d = self.imu_data
        t = d["t"]
        n = d["n"]
        mode, win = self._imu_plot_filter_params()
        self._update_win_hint()
        selected = self._selected_imu_channels()
        plot_raw = self._imu_plot_raw()

        self._imu_ignore_xlim = True
        self._imu_line_objs = []

        # 复用画布,勾选切换时少重建控件
        if self.imu_canvas is None:
            fig = Figure(figsize=(10, 8), tight_layout=True)
            canvas = FigureCanvas(fig)
            toolbar = NavToolbar(canvas, self)
            self.imu_plot_host.addWidget(toolbar)
            self.imu_plot_host.addWidget(canvas, 1)
            self.imu_fig, self.imu_canvas, self.imu_toolbar = fig, canvas, toolbar
        else:
            fig = self.imu_fig
            fig.clear()

        if not selected:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "请勾选上方通道以绘制曲线",
                    ha="center", va="center", transform=ax.transAxes, color="0.45")
            ax.set_axis_off()
            self.imu_canvas.draw_idle()
            self._imu_ignore_xlim = False
            return

        # 按分组动态建子图(只出现有勾选通道的组)
        groups_present = []
        for gkey, ylabel in IMU_GROUPS:
            chs = [c for c in selected if c[2] == gkey]
            if chs:
                groups_present.append((gkey, ylabel, chs))

        nrows = len(groups_present)
        axes = fig.subplots(nrows, 1, sharex=True)
        if nrows == 1:
            axes = [axes]

        if plot_raw:
            filt_txt = PLOT_RAW
        else:
            filt_txt = mode if mode == FILTER_NONE else "%s (窗=%d)" % (mode, win)
        t0 = float(t[0]) if n else 0.0
        t1 = float(t[-1]) if n else 1.0
        plot_step_global = max(1, n // IMU_MAX_PLOT_POINTS)

        for i, (gkey, ylabel, chs) in enumerate(groups_present):
            ax = axes[i]
            for key, label, _g, color in chs:
                tx, yx = self._slice_imu_view(key, mode, win, t0, t1)
                if plot_raw:
                    line, = ax.plot(
                        tx, yx, linestyle="none", marker=".", color=color,
                        markersize=1.5, label=label, alpha=0.85,
                    )
                else:
                    line, = ax.plot(tx, yx, "-", color=color, lw=0.8, label=label)
                self._imu_line_objs.append((line, key))
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper right", fontsize=8, ncol=min(3, len(chs)))
            if i == 0:
                title = "%s  |  %s" % (d["topic"], filt_txt)
                if plot_step_global > 1:
                    title += "  |  显示≤%d点,放大自动加密" % IMU_MAX_PLOT_POINTS
                if not d.get("has_orient"):
                    title += "  |  无有效姿态"
                ax.set_title(title)
            if gkey == "orient":
                ratio = d.get("orient_valid_ratio", 1.0)
                if ratio < 1.0:
                    ax.set_title("orientation → ZYX  |  有效 %.0f%%" % (ratio * 100.0),
                                 fontsize=9)
            if i == nrows - 1:
                ax.set_xlabel("时间 [秒,相对包头]")

        # sharex: 只监听一张子图的 xlim 即可
        axes[0].callbacks.connect("xlim_changed", self._on_imu_xlim)
        self.imu_canvas.draw_idle()
        self._imu_ignore_xlim = False

    # ---------- 点云 ----------
    def _fill_cloud_topics(self, cloud_topics):
        """on_loaded 扫完 topic 后调用,填点云下拉框。"""
        if cloud_view is None:
            return
        self.cloud_topics = list(cloud_topics)
        self.combo_cloud.clear()
        for name, mtype, cnt in sorted(cloud_topics, key=lambda x: -x[2]):
            self.combo_cloud.addItem("%s  (%d帧, %s)" % (name, cnt, mtype),
                                     (name, mtype))
        self.btn_cloud.setEnabled(bool(cloud_topics))
        if getattr(self, "btn_l2l", None) is not None:
            self.btn_l2l.setEnabled(len(cloud_topics) >= 2)
        if cloud_topics:
            self.lbl_cloud.setText("找到 %d 个点云 topic,点「加载」后拖下方进度条看每一帧"
                                   % len(cloud_topics))
        else:
            self.lbl_cloud.setText(
                "此 bag 没有 PointCloud2 / Livox CustomMsg topic"
                "（含 livox_msgs、livox_ros_driver、livox_ros_driver2）")


    # ---------- 点云投影页 ----------
    def _reload_calibs(self):
        """扫描 calib/ 目录 + 浏览过的文件,刷新标定下拉框。不自动替用户选定。"""
        if proj_view is None:
            return
        cur = self.combo_calib.currentData()
        cur_path = cur.path if cur is not None else ""
        self.combo_calib.blockSignals(True)
        self.combo_calib.clear()
        self.combo_calib.addItem("（未选择，点右边「浏览…」或从下拉框里挑）", None)
        for name, calib in proj_view.list_calibs():
            self.combo_calib.addItem("%s  —  %s" % (name, os.path.basename(calib.path)),
                                     calib)
        for path in self._extra_calibs:
            try:
                calib = proj_view.load_calib_file(path)
            except Exception:
                continue
            self.combo_calib.addItem("%s  —  %s" % (calib.name, path), calib)
        idx = 0
        for i in range(self.combo_calib.count()):
            c = self.combo_calib.itemData(i)
            if c is not None and c.path == cur_path:
                idx = i
                break
        self.combo_calib.setCurrentIndex(idx)
        self.combo_calib.blockSignals(False)
        self._on_calib_changed()

    def focus_projection(self, bag_path, calib_path):
        """切到点云投影页，打开 bag，并选中标定 yaml。"""
        tabs = getattr(self, "right_tabs", None)
        if tabs is not None:
            for i in range(tabs.count()):
                if tabs.tabText(i) == "点云投影":
                    tabs.setCurrentIndex(i)
                    break
        if bag_path and os.path.isfile(bag_path):
            if os.path.abspath(bag_path) != os.path.abspath(self.bag_path or ""):
                self._load_bag(bag_path)
        if proj_view is None or not hasattr(self, "combo_calib"):
            return
        if calib_path and os.path.isfile(calib_path):
            outside = os.path.abspath(os.path.dirname(calib_path)) != os.path.abspath(proj_view.CALIB_DIR)
            if outside and calib_path not in self._extra_calibs:
                self._extra_calibs.append(calib_path)
        self._reload_calibs()
        if not calib_path:
            return
        target = os.path.abspath(calib_path)
        for i in range(self.combo_calib.count()):
            c = self.combo_calib.itemData(i)
            if c is not None and os.path.abspath(c.path) == target:
                self.combo_calib.setCurrentIndex(i)
                break

    def choose_calib(self):
        """浏览任意位置的标定文件。"""
        if proj_view is None:
            return
        start = self._extra_calibs[-1] if self._extra_calibs else proj_view.CALIB_DIR
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标定文件", start,
            "标定文件 (*.yaml *.yml *.txt);;所有文件 (*)")
        if not path:
            return
        try:
            calib = proj_view.load_calib_file(path)
        except Exception as e:
            QMessageBox.warning(self, "标定文件读不了", "%s\n\n%s" % (path, e))
            return
        if path not in self._extra_calibs:
            self._extra_calibs.append(path)
        self._reload_calibs()
        for i in range(self.combo_calib.count()):
            c = self.combo_calib.itemData(i)
            if c is not None and c.path == path:
                self.combo_calib.setCurrentIndex(i)
                break

    def _current_calib(self):
        return self.combo_calib.currentData() if proj_view is not None else None

    def _on_calib_changed(self):
        """换标定: 按它写的 topic 预选下拉框,并重画当前帧。"""
        calib = self._current_calib()
        if calib is None:
            self.btn_proj.setEnabled(False)
            self.lbl_proj.setText(
                "先选一个标定文件: 下拉框列的是 %s 里的文件,别处的用「浏览…」。\n"
                "支持本页的 yaml 格式,以及 FAST-Calib 输出的 single/multi_calib_result.txt。"
                % proj_view.CALIB_DIR)
            return
        self.btn_proj.setEnabled(
            self.combo_proj_cloud.count() > 0 and self.combo_proj_img.count() > 0)
        # 标定文件里写了 topic 才预选,txt 那种没写的就保持用户自己的选择
        for combo, want in ((self.combo_proj_cloud, calib.lidar_topic),
                            (self.combo_proj_img, calib.image_topic)):
            if not want:
                continue
            for i in range(combo.count()):
                data = combo.itemData(i)
                if data and data[0] == want:
                    combo.setCurrentIndex(i)
                    break
        if self._proj_cur is None:
            self.lbl_proj.setText(calib.summary())
        else:
            self._render_proj()

    def _fill_proj_topics(self, cloud_topics, img_topics):
        """on_loaded 扫完 topic 后调用,填投影页的两个下拉框。"""
        if proj_view is None:
            return
        self.combo_proj_cloud.clear()
        self.combo_proj_img.clear()
        for name, mtype, cnt in sorted(cloud_topics, key=lambda x: -x[2]):
            self.combo_proj_cloud.addItem("%s  (%d帧)" % (name, cnt), (name, mtype))
        for name, mtype, cnt in sorted(img_topics, key=lambda x: -x[2]):
            self.combo_proj_img.addItem("%s  (%d帧)" % (name, cnt), (name, mtype))
        self._on_calib_changed()

    def load_proj(self):
        if not self.bag_info:
            QMessageBox.warning(self, "提示", "请先选择 bag")
            return
        calib = self._current_calib()
        if calib is None:
            QMessageBox.warning(self, "提示", "请先选一个标定文件（下拉框或「浏览…」）")
            return
        lidar = self.combo_proj_cloud.currentData()
        image = self.combo_proj_img.currentData()
        if not lidar or not image:
            QMessageBox.warning(self, "提示", "需要同时选一个点云 topic 和一个图像 topic")
            return
        mismatch = ((calib.lidar_topic and lidar[0] != calib.lidar_topic) or
                    (calib.image_topic and image[0] != calib.image_topic))
        if mismatch:
            r = QMessageBox.question(
                self, "topic 和标定对不上",
                "标定「%s」对应的是\n  %s\n  %s\n\n现在选的是\n  %s\n  %s\n\n"
                "投影结果只有在 topic 和标定一致时才有意义。仍然继续?" %
                (calib.name, calib.lidar_topic, calib.image_topic, lidar[0], image[0]),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
        self._stop_proj_thread()
        self._proj_req += 1
        req = self._proj_req
        self._proj_cur = None
        self.proj_times = None
        self.btn_proj_save.setEnabled(False)
        self.lbl_proj.setText("正在建帧索引 %s …" % lidar[0])
        self.proj_th = proj_view.ProjSeekThread(
            self.bag_path, lidar[0], lidar[1], image[0], image[1],
            self.bag_info["start"])
        self.proj_th.indexed.connect(
            lambda times, err, r=req, tp=lidar[0]: self._on_proj_indexed(times, err, r, tp))
        self.proj_th.frame.connect(
            lambda i, xyz, f, rgb, dt, err, r=req:
            self._on_proj_frame(i, xyz, f, rgb, dt, err, r))
        self.proj_th.start()

    def _on_proj_indexed(self, times, err, req, topic):
        if req != self._proj_req:
            return
        if times is None:
            self.lbl_proj.setText("加载失败: " + err)
            QMessageBox.warning(self, "投影加载失败", err)
            return
        self.proj_times = times
        n = len(times)
        self.slider_proj.blockSignals(True)
        self.slider_proj.setRange(0, n - 1)
        self.slider_proj.setValue(0)
        self.slider_proj.blockSignals(False)
        self.slider_proj.setEnabled(True)
        self.btn_proj_prev.setEnabled(True)
        self.btn_proj_next.setEnabled(True)
        self.lbl_proj.setText("%s  |  %d 帧" % (topic, n))
        self.proj_th.request(0)

    def _on_proj_frame(self, idx, xyz, fields, rgb, dt, err, req):
        if req != self._proj_req:
            return
        if xyz is None:
            self.lbl_proj_frame.setText("帧 %d 读取失败" % idx)
            self.lbl_proj.setText("取帧失败: " + err)
            return
        self._proj_cur = (idx, xyz, fields, rgb, dt)
        self.btn_proj_save.setEnabled(True)
        self._render_proj()

    def _render_proj(self):
        """用当前帧数据 + 当前选项重画,不重新读 bag。"""
        if proj_view is None or not self._proj_cur:
            return
        calib = self._current_calib()
        if calib is None:
            return
        idx, xyz, fields, rgb, dt = self._proj_cur
        mode = self.combo_proj_mode.currentText()
        img = calib.undistort(rgb) if mode == proj_view.MODE_UNDIST else rgb
        try:
            out, info = proj_view.overlay(
                img, xyz, fields, calib, mode,
                color_mode=self.combo_proj_color.currentText(),
                point_size=self.spin_proj_size.value(),
                max_dist=self.spin_proj_dist.value(),
                alpha=self.spin_proj_alpha.value(),
                occlusion=self.ck_proj_occ.isChecked())
        except Exception as e:
            self.lbl_proj.setText("投影失败: %s" % e)
            return
        self._proj_img = out
        h, w = out.shape[:2]
        qimg = QImage(np.ascontiguousarray(out).data, w, h, w * 3,
                      QImage.Format_RGB888).copy()
        self.lbl_proj_img.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.lbl_proj_img.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        n = len(self.proj_times) if self.proj_times is not None else 0
        t = float(self.proj_times[idx]) if n else 0.0
        self.lbl_proj_frame.setText("帧 %d/%d   t=%.2f s   图像差 %+.0f ms"
                                    % (idx + 1, n, t, dt * 1000.0))
        self.lbl_proj.setText("%s\n%s" % (calib.summary(), info))

    def _on_proj_slider(self, v):
        if self.proj_th is not None and self.proj_times is not None:
            self.proj_th.request(v)

    def _step_proj(self, d):
        if self.proj_times is None:
            return
        self.slider_proj.setValue(
            int(np.clip(self.slider_proj.value() + d, 0, len(self.proj_times) - 1)))

    def save_proj_frame(self):
        if self._proj_img is None:
            return
        base = "proj"
        if self._proj_cur:
            base = "proj_%05d" % self._proj_cur[0]
        start = os.path.join(self._default_data_dir(), base + ".png")
        path, _ = QFileDialog.getSaveFileName(self, "保存投影图", start, "PNG (*.png)")
        if not path:
            return
        cv2.imwrite(path, cv2.cvtColor(self._proj_img, cv2.COLOR_RGB2BGR))
        self.lbl_proj.setText("已保存: " + path)

    def _stop_proj_thread(self):
        if self.proj_th is not None:
            self.proj_th.stop()
            self.proj_th.wait(3000)
            self.proj_th = None

    def _clear_proj(self):
        """换包时停线程、清画面。"""
        if proj_view is None:
            return
        self._proj_req += 1
        self._stop_proj_thread()
        self.proj_times = None
        self._proj_cur = None
        self._proj_img = None
        self.combo_proj_cloud.clear()
        self.combo_proj_img.clear()
        self.btn_proj.setEnabled(False)
        self._on_calib_changed()
        self.btn_proj_save.setEnabled(False)
        self.slider_proj.blockSignals(True)
        self.slider_proj.setRange(0, 0)
        self.slider_proj.setValue(0)
        self.slider_proj.blockSignals(False)
        self.slider_proj.setEnabled(False)
        self.btn_proj_prev.setEnabled(False)
        self.btn_proj_next.setEnabled(False)
        self.lbl_proj_frame.setText("帧 -/-")
        self.lbl_proj_img.setText("投影显示区")
        self.lbl_proj_img.setPixmap(QPixmap())
        self.lbl_proj.setText("选择 bag 后挑标定和 topic,点「加载」")
    def _clear_cloud(self):
        """换包时停线程、清画布。"""
        if cloud_view is None:
            return
        self._cloud_req += 1
        self._stop_cloud_thread()
        self.cloud_times = None
        self.cloud_topics = []
        self._cloud_cur = None
        self.combo_cloud.clear()
        self.btn_cloud.setEnabled(False)
        self.btn_pcl.setEnabled(False)
        if getattr(self, "btn_l2l", None) is not None:
            self.btn_l2l.setEnabled(False)
        if getattr(self, "sl_imin", None) is not None:
            self.sl_imin.setEnabled(False)
            self.sp_imin.setEnabled(False)
            self.sl_imin.blockSignals(True)
            self.sl_imin.setValue(0)
            self.sl_imin.blockSignals(False)
            self.sp_imin.blockSignals(True)
            self.sp_imin.setValue(0)
            self.sp_imin.blockSignals(False)
            self.lbl_ifilt.setText("显示全部")
        self.slider_cloud.blockSignals(True)
        self.slider_cloud.setRange(0, 0)
        self.slider_cloud.setValue(0)
        self.slider_cloud.blockSignals(False)
        self.slider_cloud.setEnabled(False)
        self.btn_cloud_prev.setEnabled(False)
        self.btn_cloud_next.setEnabled(False)
        self.lbl_cloud_frame.setText("帧 -/-")
        self.lbl_cloud.setText("选择 bag 后挑一个点云 topic,点「加载」")
        self.cloud_canvas.clear()

    def _stop_cloud_thread(self):
        if self.cloud_th is not None:
            self.cloud_th.stop()
            self.cloud_th.wait(3000)
            self.cloud_th = None

    def load_cloud(self):
        if not self.bag_info:
            QMessageBox.warning(self, "提示", "请先选择 bag")
            return
        data = self.combo_cloud.currentData()
        if not data:
            QMessageBox.warning(self, "提示", "没有可选的点云 topic")
            return
        topic, mtype = data
        self._stop_cloud_thread()
        self._cloud_req += 1
        req = self._cloud_req
        self._cloud_cur = None
        self.cloud_times = None
        self.btn_pcl.setEnabled(False)
        self.cloud_canvas.arm_reset()
        self.lbl_cloud.setText("正在打开 %s …" % topic)
        self.cloud_th = cloud_view.CloudSeekThread(
            self.bag_path, topic, mtype, self.bag_info["start"])
        self.cloud_th.indexed.connect(
            lambda times, err, r=req, tp=topic: self._on_cloud_indexed(times, err, r, tp))
        self.cloud_th.frame.connect(
            lambda i, xyz, f, err, r=req: self._on_cloud_frame(i, xyz, f, err, r))
        self.cloud_th.start()

    def _on_cloud_indexed(self, times, err, req, topic):
        if req != self._cloud_req:
            return
        if times is None:
            self.lbl_cloud.setText("加载失败: " + err)
            QMessageBox.warning(self, "点云加载失败", err)
            return
        self.cloud_times = times
        n = len(times)
        self.slider_cloud.blockSignals(True)
        self.slider_cloud.setRange(0, n - 1)
        self.slider_cloud.setValue(0)
        self.slider_cloud.blockSignals(False)
        self.slider_cloud.setEnabled(True)
        self.btn_cloud_prev.setEnabled(True)
        self.btn_cloud_next.setEnabled(True)
        dur = times[-1] - times[0]
        rate = (n - 1) / dur if dur > 1e-6 else 0.0
        self.lbl_cloud.setText("%s  |  %d 帧 / %.1f s / %.1f Hz"
                               % (topic, n, dur, rate))
        self.cloud_th.request(0)

    def _on_cloud_frame(self, idx, xyz, fields, err, req):
        if req != self._cloud_req:
            return  # 已换包或换 topic
        if xyz is None:
            self.lbl_cloud_frame.setText("帧 %d 读取失败" % idx)
            self.lbl_cloud.setText("取帧失败: " + err)
            return
        self._cloud_cur = (idx, xyz, fields)
        self._sync_color_modes(fields)
        self._sync_intensity_filter(fields)
        self._draw_cloud()
        self.btn_pcl.setEnabled(True)

    def _sync_color_modes(self, fields):
        """按当前帧真有的字段刷新着色下拉框,尽量保留原选择。"""
        modes = cloud_view.available_color_modes(fields)
        cur = [self.combo_cloud_color.itemText(i)
               for i in range(self.combo_cloud_color.count())]
        if cur == modes:
            return
        keep = self.combo_cloud_color.currentText()
        self.combo_cloud_color.blockSignals(True)
        self.combo_cloud_color.clear()
        self.combo_cloud_color.addItems(modes)
        if keep in modes:
            self.combo_cloud_color.setCurrentText(keep)
        self.combo_cloud_color.blockSignals(False)

    def _sync_intensity_filter(self, fields):
        """有强度字段就打开过滤条,按本帧量程设上限(不把已设阈值打回 0)。"""
        inten = cloud_view.intensity_of(fields)
        if inten is None or len(inten) == 0:
            self.sl_imin.setEnabled(False)
            self.sp_imin.setEnabled(False)
            self.lbl_ifilt.setText("无强度字段")
            return
        mx = float(np.nanmax(inten))
        if not np.isfinite(mx) or mx <= 0:
            mx = 1.0
        if mx <= 1.5:
            self._imax = 1.0
            self._i_scale = 1000.0
            self.sp_imin.setDecimals(3)
            self.sp_imin.setSingleStep(0.01)
        else:
            self._imax = max(255.0, mx)
            self._i_scale = 10.0
            self.sp_imin.setDecimals(1)
            self.sp_imin.setSingleStep(1.0)
        self.sp_imin.blockSignals(True)
        self.sl_imin.blockSignals(True)
        self.sp_imin.setRange(0.0, self._imax)
        self.sl_imin.setRange(0, int(round(self._imax * self._i_scale)))
        cur = min(self.sp_imin.value(), self._imax)
        self.sp_imin.setValue(cur)
        self.sl_imin.setValue(int(round(cur * self._i_scale)))
        self.sp_imin.blockSignals(False)
        self.sl_imin.blockSignals(False)
        self.sl_imin.setEnabled(True)
        self.sp_imin.setEnabled(True)

    def _on_imin_slider(self, val):
        self.sp_imin.blockSignals(True)
        self.sp_imin.setValue(val / float(self._i_scale))
        self.sp_imin.blockSignals(False)
        self._draw_cloud()

    def _on_imin_spin(self, val):
        self.sl_imin.blockSignals(True)
        self.sl_imin.setValue(int(round(val * self._i_scale)))
        self.sl_imin.blockSignals(False)
        self._draw_cloud()

    def _on_cloud_range_enabled(self, enabled):
        self.sp_cloud_range_min.setEnabled(enabled)
        self.sp_cloud_range_max.setEnabled(enabled)
        self._draw_cloud()

    def _on_cloud_range_min(self, val):
        if val > self.sp_cloud_range_max.value():
            self.sp_cloud_range_max.blockSignals(True)
            self.sp_cloud_range_max.setValue(val)
            self.sp_cloud_range_max.blockSignals(False)
        self._draw_cloud()

    def _on_cloud_range_max(self, val):
        if val < self.sp_cloud_range_min.value():
            self.sp_cloud_range_min.blockSignals(True)
            self.sp_cloud_range_min.setValue(val)
            self.sp_cloud_range_min.blockSignals(False)
        self._draw_cloud()

    def _draw_cloud(self):
        if not self._cloud_cur:
            return
        _idx, xyz, fields = self._cloud_cur[:3]
        n_all = len(xyz)
        inten = cloud_view.intensity_of(fields)
        thr = float(self.sp_imin.value()) if self.sp_imin.isEnabled() else 0.0
        keep = np.ones(n_all, dtype=bool)
        if inten is not None and thr > 0:
            keep &= np.asarray(inten, dtype=np.float32) >= thr
            self.lbl_ifilt.setText("强度后 %d / %d" % (int(keep.sum()), n_all))
        elif inten is not None:
            self.lbl_ifilt.setText("强度未过滤")
        else:
            self.lbl_ifilt.setText("无强度字段")

        if self.ck_cloud_range.isChecked():
            min_range = float(self.sp_cloud_range_min.value())
            max_range = float(self.sp_cloud_range_max.value())
            dist2 = np.einsum("ij,ij->i", xyz, xyz)
            keep &= (dist2 >= min_range * min_range) & (dist2 <= max_range * max_range)
            self.lbl_cloud_range.setText("距离后 %d / %d" % (int(keep.sum()), n_all))
        else:
            self.lbl_cloud_range.setText("未启用")

        xyz = xyz[keep]
        fields = {k: v[keep] for k, v in fields.items()}
        scalars, srange = cloud_view.pick_scalars(
            xyz, fields, self.combo_cloud_color.currentText())
        self.cloud_canvas.show_cloud(xyz, scalars, srange)
        n = len(self.cloud_times) if self.cloud_times is not None else 0
        t = float(self.cloud_times[_idx]) if n else 0.0
        self.lbl_cloud_frame.setText("帧 %d/%d   t=%.2f s   显示 %d / %d 点"
                                     % (_idx + 1, n, t, len(xyz), n_all))

    def _recolor_cloud(self, *_):
        self._draw_cloud()

    def _on_cloud_slider(self, value):
        if self.cloud_th is not None and self.cloud_times is not None:
            self.cloud_th.request(value)

    def _step_cloud(self, delta):
        self.slider_cloud.setValue(
            max(0, min(self.slider_cloud.maximum(), self.slider_cloud.value() + delta)))

    def export_to_l2l(self):
        """把当前帧时刻的多雷达点云抽成 PCD,交给 LiDAR↔LiDAR 标定页。"""
        if not self.bag_path or not self.bag_info:
            return QMessageBox.warning(self, "提示", "请先选择 bag")
        if self.cloud_times is None or self._cloud_cur is None:
            return QMessageBox.warning(
                self, "提示",
                "请先加载主雷达点云,拖到要标的那一帧(车停着、场景静止),再点这个按钮。")
        master = self.combo_cloud.currentData()
        if not master:
            return QMessageBox.warning(self, "提示", "没有选主雷达 topic")
        slaves = [(n, t) for n, t, _c in self.cloud_topics if n != master[0]]
        if not slaves:
            return QMessageBox.warning(
                self, "提示",
                "这个 bag 里只有一个点云 topic,雷达间标定至少还要一台从雷达。")
        idx = int(self.slider_cloud.value())
        t_rel = float(self.cloud_times[idx])
        lines = ["主雷达: %s" % master[0],
                 "从雷达: %s" % ", ".join(s[0] for s in slaves),
                 "时刻: t=%.3f s (第 %d 帧)" % (t_rel, idx + 1),
                 "",
                 "将抽各雷达离该时刻最近的一帧,送到「6. LiDAR↔LiDAR」页。"]
        if QMessageBox.question(self, "抽帧到 LiDAR 标定", "\n".join(lines),
                                QMessageBox.Ok | QMessageBox.Cancel,
                                QMessageBox.Ok) != QMessageBox.Ok:
            return
        self.sig_l2l_extract.emit(
            self.bag_path, float(self.bag_info["start"]), t_rel, master, slaves)

    def open_in_pcl_viewer(self):
        if not self._cloud_cur:
            return
        idx, xyz, fields = self._cloud_cur[:3]
        inten = cloud_view.intensity_of(fields)
        thr = float(self.sp_imin.value()) if self.sp_imin.isEnabled() else 0.0
        if inten is not None and thr > 0:
            keep = np.asarray(inten, dtype=np.float32) >= thr
            xyz = xyz[keep]
            inten = inten[keep]
        if self._cloud_pcd is None:
            self._cloud_pcd = tempfile.mkdtemp(prefix="bag_tool_cloud_")
        path = os.path.join(self._cloud_pcd, "frame_%06d.pcd" % idx)
        try:
            cloud_view.write_pcd(path, xyz, inten)
            subprocess.Popen(["pcl_viewer", path])
        except Exception as e:
            QMessageBox.warning(self, "pcl_viewer 打开失败", str(e))

    def _shutdown_cloud(self):
        self._cloud_req += 1
        self._stop_cloud_thread()
        if self.cloud_canvas is not None:
            self.cloud_canvas.shutdown()
        if self._cloud_pcd:
            shutil.rmtree(self._cloud_pcd, ignore_errors=True)
            self._cloud_pcd = None

    def _fill_l2l_topics(self, cloud_topics):
        if getattr(self, "l2l_page", None) is None:
            return
        self.l2l_page.set_bag(self.bag_path, self.bag_info["start"])
        self.l2l_page.set_cloud_topics(cloud_topics)

    def _clear_l2l(self):
        if getattr(self, "l2l_page", None) is not None:
            self.l2l_page.clear_bag()

    def closeEvent(self, ev):
        self.stop_play()
        self._shutdown_cloud()
        self._proj_req += 1
        self._stop_proj_thread()
        if getattr(self, "l2l_page", None) is not None:
            self.l2l_page.shutdown()
        if self.img_save_th and self.img_save_th.isRunning():
            self.img_save_th.abort()
            self.img_save_th.wait(5000)
        if self.export_th and self.export_th.isRunning():
            self.export_th.abort()
            self.export_th.wait(3000)
        if self.mcap_th and self.mcap_th.isRunning():
            self.mcap_th.abort()
            self.mcap_th.wait(5000)
        if self.ros2_th and self.ros2_th.isRunning():
            self.ros2_th.abort()
            self.ros2_th.wait(5000)
        if self.imu_th and self.imu_th.isRunning():
            self.imu_th.wait(3000)
        ev.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = BagTool()
    win.show()
    sys.exit(app.exec_())

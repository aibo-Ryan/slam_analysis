#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""点云投影到图像: 标定文件读取 + 取帧线程 + 叠加绘制。

用法见 bag_tool.py 的「点云投影」页。标定文件放在本文件同级的 calib/ 目录,
一个 yaml 一组 雷达→相机 外参,格式见 calib/front_up__s36_left.yaml。
"""
import os

import cv2
import numpy as np
import rosbag
import yaml
from PyQt5.QtCore import QMutex, QThread, QWaitCondition, pyqtSignal

import cloud_view

CALIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib")

MODE_UNDIST = "去畸变图"
MODE_RAW = "原始图"

COLOR_DEPTH = "深度"
COLOR_INTENSITY = "强度"
COLOR_RING = "线号"


# ────────────────────────── 标定文件 ──────────────────────────

class Calib(object):
    """一组 雷达→相机 的标定参数。"""

    def __init__(self, d, path):
        self.path = path
        self.name = str(d.get("name") or os.path.splitext(os.path.basename(path))[0])
        self.lidar_topic = d.get("lidar_topic") or ""
        self.image_topic = d.get("image_topic") or ""
        self.model = str(d.get("camera_model", "pinhole")).lower()
        self.K = np.array(d["K"], dtype=np.float64).reshape(3, 3)
        self.D = np.array(d.get("D") or [], dtype=np.float64).ravel()
        self.R = np.array(d["R"], dtype=np.float64).reshape(3, 3)
        self.t = np.array(d["t"], dtype=np.float64).reshape(3)
        size = d.get("image_size") or []
        self.size = (int(size[0]), int(size[1])) if len(size) == 2 else None
        self._maps = None

    def summary(self):
        c = -self.R.T @ self.t
        s = ("标定文件 %s\n%s   |   %s\n相机模型 %s   fx=%.1f fy=%.1f cx=%.1f cy=%.1f\n"
             "相机在雷达系: (%.3f, %.3f, %.3f) m" %
             (self.path,
              self.lidar_topic or "(文件里没写点云 topic)",
              self.image_topic or "(文件里没写图像 topic)", self.model,
              self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2],
              c[0], c[1], c[2]))
        if not self.has_distortion():
            s += ("\n⚠ 这个文件的畸变系数是 0,图像不会去畸变。"
                  "若外参是在去畸变图上标的(FAST-Calib 的结果就是),画面边缘会对不上,"
                  "改用带 D 的 yaml。")
        return s

    def has_distortion(self):
        return self.D.size > 0 and float(np.abs(self.D).max()) > 1e-9

    def undistort(self, img):
        """按标定的畸变系数去畸变(保持 K 不变);没有畸变系数时原样返回。"""
        if not self.has_distortion():
            return img
        h, w = img.shape[:2]
        if self.model == "fisheye" and self.D.size == 4:
            m1, m2 = self.undistort_maps(w, h)
            return cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
        return cv2.undistort(img, self.K, self.D.reshape(1, -1))

    def undistort_maps(self, w, h):
        """鱼眼去畸变映射表(保持 K 不变),按图像尺寸缓存。"""
        if self._maps is not None and self._maps[0] == (w, h):
            return self._maps[1], self._maps[2]
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(
            self.K, self.D.reshape(4, 1), np.eye(3), self.K, (w, h), cv2.CV_16SC2)
        self._maps = ((w, h), m1, m2)
        return m1, m2


def _parse_fastcalib_txt(path):
    """读 FAST-Calib 输出的 single_calib_result.txt / multi_calib_result.txt。

    认 cam_fx/cam_fy/cam_cx/cam_cy、cam_d0..d3、cam_model、cam_width/cam_height,
    以及跨行的 Rcl: [...] 和 Pcl: [...]。
    """
    text = open(path, "r").read()
    scal = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line or "[" in line:
            continue
        k, v = line.split(":", 1)
        scal[k.strip()] = v.strip()

    def num(key, default=None):
        try:
            return float(scal[key])
        except (KeyError, ValueError):
            if default is None:
                raise KeyError("标定文件里缺少 %s" % key)
            return default

    def vec(key):
        i = text.index(key + ":")
        j = text.index("[", i)
        k = text.index("]", j)
        return [float(x) for x in text[j + 1:k].replace("\n", " ").split(",") if x.strip()]

    d = {
        "name": os.path.splitext(os.path.basename(path))[0],
        "camera_model": scal.get("cam_model", "Pinhole").lower(),
        "K": [num("cam_fx"), 0.0, num("cam_cx"),
              0.0, num("cam_fy"), num("cam_cy"),
              0.0, 0.0, 1.0],
        "D": [num("cam_d%d" % i, 0.0) for i in range(4)],
        "R": vec("Rcl"),
        "t": vec("Pcl"),
    }
    if "cam_width" in scal and "cam_height" in scal:
        d["image_size"] = [num("cam_width"), num("cam_height")]
    # FAST-LIVO2 的 Pinhole 走 OpenCV 针孔模型
    if d["camera_model"].startswith("pinhole"):
        d["camera_model"] = "pinhole"
    return d


def load_calib_file(path):
    """读一个标定文件,返回 Calib。支持 yaml 和 FAST-Calib 的结果 txt。"""
    if path.lower().endswith((".yaml", ".yml")):
        with open(path, "r") as fh:
            return Calib(yaml.safe_load(fh), path)
    return Calib(_parse_fastcalib_txt(path), path)


def list_calibs():
    """返回 calib/ 下所有可用标定, [(名字, Calib)],读失败的跳过。"""
    out = []
    if not os.path.isdir(CALIB_DIR):
        return out
    for fn in sorted(os.listdir(CALIB_DIR)):
        if not fn.lower().endswith((".yaml", ".yml", ".txt")):
            continue
        try:
            c = load_calib_file(os.path.join(CALIB_DIR, fn))
            out.append((c.name, c))
        except Exception:
            continue
    return out


# ────────────────────────── 投影 ──────────────────────────

def project(xyz, calib, mode, min_z=0.3, max_dist=0.0):
    """点云投到像素平面。

    返回 (uv Nx2 float32, depth N, keep 原始下标)。
    mode=MODE_UNDIST 时按针孔投到去畸变图, MODE_RAW 时按鱼眼/针孔投到原始图。
    """
    if len(xyz) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    pc = xyz.astype(np.float64) @ calib.R.T + calib.t
    z = pc[:, 2]
    keep = z > float(min_z)
    if max_dist > 0:
        keep &= np.linalg.norm(pc, axis=1) < max_dist
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.float32), idx
    pc = pc[idx]

    if mode == MODE_RAW and calib.model == "fisheye" and calib.D.size == 4:
        uv, _ = cv2.fisheye.projectPoints(
            pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), calib.K, calib.D.reshape(4, 1))
        uv = uv.reshape(-1, 2)
    elif mode == MODE_RAW and calib.D.size >= 4:
        uv, _ = cv2.projectPoints(
            pc, np.zeros(3), np.zeros(3), calib.K, calib.D.reshape(1, -1))
        uv = uv.reshape(-1, 2)
    else:
        uv = (pc @ calib.K.T)
        uv = uv[:, :2] / uv[:, 2:3]
    return uv.astype(np.float32), pc[:, 2].astype(np.float32), idx


def _colors(values, vmin, vmax, cmap=cv2.COLORMAP_JET, log=False):
    v = np.asarray(values, dtype=np.float64)
    if log:
        v = np.log(np.clip(v, 1e-3, None))
        vmin, vmax = np.log(max(vmin, 1e-3)), np.log(max(vmax, 1e-2))
    span = max(vmax - vmin, 1e-6)
    u8 = np.clip((v - vmin) / span * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8.reshape(-1, 1), cmap).reshape(-1, 3)[:, ::-1]  # BGR→RGB


def cull_occluded(u, v, depth, cell=8, ratio=1.15, margin=0.5):
    """粗粒度 z-buffer: 每 cell×cell 像素只保留接近最近深度的点。

    雷达和相机几乎同轴,所以被前景挡住的背景点本不该出现在前景上。
    投影本身不知道遮挡关系,这里按局部最近深度把明显更远的点去掉。
    返回布尔掩码。
    """
    if len(u) == 0:
        return np.zeros(0, bool)
    bu = (u // cell).astype(np.int64)
    bv = (v // cell).astype(np.int64)
    key = bv * (bu.max() + 2) + bu
    order = np.argsort(key, kind="stable")
    k_sorted, d_sorted = key[order], depth[order]
    # 每个格子的最小深度
    start = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    gmin = np.minimum.reduceat(d_sorted, start)
    gid = np.cumsum(np.r_[False, k_sorted[1:] != k_sorted[:-1]])
    keep_sorted = d_sorted <= gmin[gid] * ratio + margin
    keep = np.empty(len(u), bool)
    keep[order] = keep_sorted
    return keep


def overlay(rgb, xyz, fields, calib, mode, color_mode=COLOR_DEPTH,
            point_size=2, min_z=0.3, max_dist=0.0, alpha=1.0, occlusion=False):
    """把点云画到图像上,返回新的 RGB 数组和一行统计信息。"""
    img = np.ascontiguousarray(rgb).copy()
    h, w = img.shape[:2]
    uv, depth, idx = project(xyz, calib, mode, min_z, max_dist)
    if len(idx) == 0:
        return img, "没有点落在相机前方"

    u = np.rint(uv[:, 0]).astype(np.int64)
    v = np.rint(uv[:, 1]).astype(np.int64)
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, depth, idx = u[ok], v[ok], depth[ok], idx[ok]
    if len(u) == 0:
        return img, "没有点落在画面内"

    n_before = len(u)
    culled = 0
    if occlusion:
        keep = cull_occluded(u, v, depth)
        culled = int((~keep).sum())
        u, v, depth, idx = u[keep], v[keep], depth[keep], idx[keep]
        if len(u) == 0:
            return img, "遮挡剔除后没有点剩下"

    if color_mode == COLOR_INTENSITY and fields is not None and "intensity" in fields:
        s = np.asarray(fields["intensity"], dtype=np.float64)[idx]
        lo, hi = np.percentile(s, 1), np.percentile(s, 99)
        col = _colors(s, lo, hi)
    elif color_mode == COLOR_RING and fields is not None and "ring" in fields:
        s = np.asarray(fields["ring"], dtype=np.float64)[idx]
        col = _colors(s % 24, 0, 23, cv2.COLORMAP_HSV)
    else:
        col = _colors(depth, 0.5, max(float(np.percentile(depth, 98)), 2.0), log=True)

    # 远的先画,近的后画,这样近处的点盖住远处的点
    order = np.argsort(-depth)
    u, v, col = u[order], v[order], col[order]

    r = max(int(point_size) // 2, 0)
    if r == 0:
        img[v, u] = col if alpha >= 1.0 else _blend(img[v, u], col, alpha)
    else:
        du, dv = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
        du, dv = du.ravel(), dv.ravel()
        uu = np.clip(u[:, None] + du[None, :], 0, w - 1).ravel()
        vv = np.clip(v[:, None] + dv[None, :], 0, h - 1).ravel()
        cc = np.repeat(col, len(du), axis=0)
        img[vv, uu] = cc if alpha >= 1.0 else _blend(img[vv, uu], cc, alpha)

    info = "投影 %d / %d 点   深度 %.2f–%.2f m" % (
        len(u), len(xyz), float(depth.min()), float(depth.max()))
    if occlusion:
        info += "   遮挡剔除 %d 点 (%.1f%%)" % (culled, 100.0 * culled / max(n_before, 1))
    return img, info


def _blend(dst, src, alpha):
    return (dst.astype(np.float32) * (1 - alpha) + src.astype(np.float32) * alpha).astype(np.uint8)


# ────────────────────────── 图像解码 ──────────────────────────

def decode_image(msg, datatype):
    """Image / CompressedImage → RGB,失败返回 None。"""
    if datatype == "sensor_msgs/CompressedImage":
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    enc = msg.encoding.lower()
    h, w = msg.height, msg.width
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("mono8", "8uc1"):
        return cv2.cvtColor(data.reshape(h, msg.step)[:, :w], cv2.COLOR_GRAY2RGB)
    if enc in ("bgr8", "8uc3"):
        return cv2.cvtColor(data.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3), cv2.COLOR_BGR2RGB)
    if enc == "rgb8":
        return data.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3).copy()
    if enc == "bgra8":
        return cv2.cvtColor(data.reshape(h, msg.step)[:, :w * 4].reshape(h, w, 4), cv2.COLOR_BGRA2RGB)
    codes = {"bayer_rggb8": cv2.COLOR_BayerBG2RGB, "bayer_bggr8": cv2.COLOR_BayerRG2RGB,
             "bayer_gbrg8": cv2.COLOR_BayerGR2RGB, "bayer_grbg8": cv2.COLOR_BayerGB2RGB}
    if enc in codes:
        return cv2.cvtColor(data.reshape(h, msg.step)[:, :w], codes[enc])
    return None


# ────────────────────────── 取帧线程 ──────────────────────────

class ProjSeekThread(QThread):
    """常驻一个打开的 bag,按雷达帧号取「点云 + 时间最近的图像」。

    和 cloud_view.CloudSeekThread 一样: bag 访问全收在线程里,只处理最新请求。
    """
    indexed = pyqtSignal(object, str)              # (雷达帧时间 ndarray | None, 错误)
    frame = pyqtSignal(int, object, object, object, float, str)
    # (帧号, xyz | None, fields, rgb, 图像与点云的时间差, 错误)

    def __init__(self, path, lidar_topic, lidar_type, image_topic, image_type, bag_start):
        super().__init__()
        self.path = path
        self.lidar_topic, self.lidar_type = lidar_topic, lidar_type
        self.image_topic, self.image_type = image_topic, image_type
        self.bag_start = bag_start
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._pending = None
        self._quit = False

    def request(self, idx):
        self._mutex.lock()
        self._pending = int(idx)
        self._cond.wakeAll()
        self._mutex.unlock()

    def stop(self):
        self._mutex.lock()
        self._quit = True
        self._cond.wakeAll()
        self._mutex.unlock()

    def _entries(self, bag, topic):
        conns = list(bag._get_connections(topic))
        return list(bag._get_entries(conns))

    def run(self):
        try:
            bag = rosbag.Bag(self.path, "r")
        except Exception as e:
            self.indexed.emit(None, str(e))
            return
        try:
            le = self._entries(bag, self.lidar_topic)
            ie = self._entries(bag, self.image_topic)
        except Exception as e:
            bag.close()
            self.indexed.emit(None, "读取索引失败(包可能未建索引,先跑 rosbag reindex): %s" % e)
            return
        if not le or not ie:
            bag.close()
            self.indexed.emit(None, "topic 中没有消息: %s" %
                              (self.lidar_topic if not le else self.image_topic))
            return

        lpos = [e.position for e in le]
        ltimes = np.array([e.time.to_sec() for e in le], dtype=np.float64)
        ipos = [e.position for e in ie]          # position 是 (chunk_pos, offset) 元组,别塞进 ndarray
        itimes = np.array([e.time.to_sec() for e in ie], dtype=np.float64)
        self.indexed.emit(ltimes - self.bag_start, "")

        try:
            while True:
                self._mutex.lock()
                while self._pending is None and not self._quit:
                    self._cond.wait(self._mutex)
                if self._quit:
                    self._mutex.unlock()
                    break
                idx = self._pending
                self._pending = None
                self._mutex.unlock()

                if not 0 <= idx < len(lpos):
                    continue
                try:
                    _, lmsg, _ = bag._read_message(lpos[idx])
                    xyz, fields = cloud_view.decode_cloud(lmsg, self.lidar_type)
                    # 用消息头时间配对,没有头时间(全 0)就退回记录时间
                    lt = lmsg.header.stamp.to_sec() or ltimes[idx]
                    j = int(np.argmin(np.abs(itimes - lt)))
                    _, imsg, _ = bag._read_message(ipos[j])
                    rgb = decode_image(imsg, self.image_type)
                    if rgb is None:
                        self.frame.emit(idx, None, None, None, 0.0, "图像解码失败")
                        continue
                    it = imsg.header.stamp.to_sec() or itimes[j]
                    self.frame.emit(idx, xyz, fields, rgb, it - lt, "")
                except Exception as e:
                    self.frame.emit(idx, None, None, None, 0.0, str(e))
        finally:
            bag.close()

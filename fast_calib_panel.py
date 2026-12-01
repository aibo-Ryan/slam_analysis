#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fast_calib_panel.py —— LiDAR-相机外参页。

把 fast_calib_ws 里的圆孔靶标流水线接到工具箱里:

    1 找静止段   stereo_pipeline/01_find_still.py
    2 切场景     02_extract_scenes.py（子 bag + 左右目去畸变图）
    3 提圆心     03_run_scenes.py（调 fast_calib 二进制）
    4 联合求解   04_solve.py，yaml 写到 analysis/calib/，给「点云投影」页用
    5 检验       05_verify.py

每步都是原来的脚本，这里只负责选路径、在后台跑、把日志刷出来。
"""
import glob
import os
import shlex
import signal
import subprocess
import sys

from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QMessageBox, QProgressBar, QPushButton,
    QSplitter, QTextEdit, QVBoxLayout, QWidget)

HERE = os.path.dirname(os.path.abspath(__file__))
ORG, APP = "wuba", "analysis_ui"
PIPE = ("/home/abo/ros_workspace/fast_calib_ws/src/FAST-Calib/"
        "scripts/stereo_pipeline")
WS_SETUP = "/home/abo/ros_workspace/fast_calib_ws/devel/setup.bash"
ROS_SETUP = "/opt/ros/noetic/setup.bash"
CALIB_DIR = os.path.join(HERE, "calib")
FAST_BIN = ("/home/abo/ros_workspace/fast_calib_ws/devel/lib/"
            "fast_calib/fast_calib")
DEFAULT_VENDOR = ("/home/abo/slam_dataset_home/fusion_percept/"
                  "H120UA-D60-I04230020.txt")

IMU_TYPES = ("sensor_msgs/Imu",)
LIDAR_TYPES = ("sensor_msgs/PointCloud2",)
IMAGE_TYPES = ("sensor_msgs/Image", "sensor_msgs/CompressedImage")


def _ros_argv(argv):
    """在已 source 的 ROS + fast_calib_ws 环境里 exec 这条命令。"""
    script = (
        "source %s && source %s && export PYTHONUNBUFFERED=1 && exec %s"
        % (shlex.quote(ROS_SETUP), shlex.quote(WS_SETUP),
           " ".join(shlex.quote(a) for a in argv)))
    return ["bash", "-c", script]


class _ProcThread(QThread):
    """后台跑一组命令，stdout 逐行送出来。停止时杀掉整组进程。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal()
    sig_fail = pyqtSignal(str)

    def __init__(self, commands):
        super(_ProcThread, self).__init__()
        self.commands = commands
        self._proc = None
        self._abort = False

    def abort(self):
        self._abort = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (OSError, ProcessLookupError):
                proc.terminate()

    def run(self):
        try:
            for argv in self.commands:
                if self._abort:
                    self.sig_fail.emit("已取消")
                    return
                self.sig_log.emit("$ " + " ".join(argv))
                self._proc = subprocess.Popen(
                    _ros_argv(argv), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, universal_newlines=True,
                    bufsize=1, start_new_session=True)
                for line in self._proc.stdout:
                    self.sig_log.emit(line.rstrip("\n"))
                rc = self._proc.wait()
                if self._abort:
                    self.sig_fail.emit("已取消")
                    return
                if rc != 0:
                    self.sig_fail.emit("退出码 %d" % rc)
                    return
            self.sig_done.emit()
        except Exception as ex:
            self.sig_fail.emit(str(ex))


class _ScanThread(QThread):
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)

    def __init__(self, bag):
        super(_ScanThread, self).__init__()
        self.bag = bag

    def run(self):
        code = (
            "import json,sys,rosbag\n"
            "b=rosbag.Bag(sys.argv[1],'r')\n"
            "info=b.get_type_and_topic_info()[1]\n"
            "b.close()\n"
            "print(json.dumps([[n,info[n].msg_type] for n in sorted(info)]))\n"
        )
        try:
            proc = subprocess.Popen(
                _ros_argv([sys.executable, "-c", code, self.bag]),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, start_new_session=True)
            out, err = proc.communicate()
            if proc.returncode != 0:
                self.sig_fail.emit((err or out or "扫描失败").strip())
                return
            import json
            self.sig_done.emit(json.loads(out.strip().splitlines()[-1]))
        except Exception as ex:
            self.sig_fail.emit(str(ex))


class FastCalibPanel(QWidget):
    """圆孔靶标 LiDAR-相机标定。跑完后 yaml 落在 analysis/calib/。"""

    sig_open_proj = pyqtSignal(str, str)  # bag, yaml

    def __init__(self):
        super(FastCalibPanel, self).__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.scan_th = None
        self.yaml_paths = []
        self._expect_yaml = False
        self._build_ui()
        self._restore()

    def _build_ui(self):
        root = QVBoxLayout(self)

        hint = QLabel(
            "用 FAST-Calib 的圆孔靶标标定雷达与相机外参，支持双目和独立单目相机。"
            "单目可用厂家 txt 或 ROS/OpenCV 相机内参 YAML；没有 IMU 时可按图像变化找稳定场景。"
            "求解结果写入 calib/，可在 Bag 工具的「点云投影」页叠上去看。")
        hint.setWordWrap(True)
        root.addWidget(hint)

        box = QGroupBox("输入")
        g = QGridLayout(box)
        self.ed_bag = self._path_row(g, 0, "标定包:", "含雷达、双目和 IMU 的 rosbag",
                                     self._pick_bag, "bag")
        self.ed_vendor = self._path_row(g, 1, "相机内参:", "厂家 txt 或 ROS/OpenCV YAML",
                                        self._pick_vendor, "txt")
        self.ed_work = self._path_row(g, 2, "工作目录:", "静止段、场景和圆心记录写在这里",
                                      self._pick_work, "dir")
        self.ed_verify = self._path_row(g, 3, "检验包:", "可留空，检验时再用标定包",
                                        self._pick_verify, "bag")
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        topics = QGroupBox("话题")
        tg = QGridLayout(topics)
        self.b_scan = QPushButton("从标定包扫描")
        self.b_scan.clicked.connect(self._scan_topics)
        tg.addWidget(self.b_scan, 0, 2)
        self.cb_imu = self._topic_row(tg, 1, "IMU:", "/imu/data")
        self.cb_still = self._topic_row(tg, 2, "找静止用的图像:",
                                        "/s36/left/image/compressed")
        self.cb_lidar = self._topic_row(tg, 3, "雷达:", "/front_up/rslidar_points")
        self.cb_left = self._topic_row(tg, 4, "左目:", "/s36/left/image/compressed")
        self.cb_right = self._topic_row(tg, 5, "右目:", "/s36/right/image/compressed")
        self.cb_camera = self._topic_row(tg, 6, "单目相机:", "/cam1/image/compressed")
        tg.setColumnStretch(1, 1)
        root.addWidget(topics)

        opt = QHBoxLayout()
        opt.addWidget(QLabel("求解:"))
        self.cb_mode = QComboBox()
        for label, value in (("双目联合 (stereo)", "stereo"),
                             ("左目单独 (left)", "left"),
                             ("右目单独 (right)", "right"),
                             ("独立单目相机 (mono)", "mono")):
            self.cb_mode.addItem(label, value)
        self.cb_mode.setToolTip(
            "stereo: 左右目一起解，右目用厂家双目外参约束。\n"
            "left / right: 只用双目中的一边。\n"
            "mono: 单路图像和单相机内参，不需要第二相机。")
        self.cb_mode.currentIndexChanged.connect(self._update_mode_controls)
        opt.addWidget(self.cb_mode)
        opt.addWidget(QLabel("点云坐标:"))
        self.cb_frame = QComboBox()
        self.cb_frame.addItems(["frd", "flu"])
        self.cb_frame.setToolTip(
            "坐标系必须和点云话题一致。前向 Airy 常用 frd；本次 back_down 原始点云验证用 flu。")
        opt.addWidget(self.cb_frame)
        opt.addWidget(QLabel("检验时刻:"))
        self.ed_times = QLineEdit()
        self.ed_times.setPlaceholderText("相对包头的秒，空格分开，例如 10 60 120")
        self.ed_times.setText("10 60 120")
        opt.addWidget(self.ed_times, 1)
        root.addLayout(opt)

        mono_opt = QHBoxLayout()
        self.ck_no_imu = QCheckBox("没有 IMU：仅用图像找静止段")
        self.ck_no_imu.setChecked(False)
        self.ck_no_imu.toggled.connect(self._update_mode_controls)
        mono_opt.addWidget(self.ck_no_imu)
        mono_opt.addWidget(QLabel("ROI朝向:"))
        self.cb_roi_orientation = QComboBox()
        self.cb_roi_orientation.addItems(["front", "rear"])
        self.cb_roi_orientation.setToolTip("只用于自动框出靶板的粗略位置；不确定时可填手动 ROI")
        mono_opt.addWidget(self.cb_roi_orientation)
        mono_opt.addWidget(QLabel("粗略光心 xyz(m):"))
        self.ed_roi_origin = QLineEdit("0.135 0 -0.032")
        self.ed_roi_origin.setMaximumWidth(150)
        self.ed_roi_origin.setToolTip("相机光心在所选雷达点云坐标系中的粗略位置")
        mono_opt.addWidget(self.ed_roi_origin)
        mono_opt.addWidget(QLabel("手动 ROI xyz 范围:"))
        self.ed_roi_bounds = QLineEdit()
        self.ed_roi_bounds.setPlaceholderText("xmin xmax ymin ymax zmin zmax（可留空）")
        self.ed_roi_bounds.setToolTip("设置后覆盖自动 ROI，例如 0.5 4 -1.2 1.2 -1.2 1.2")
        mono_opt.addWidget(self.ed_roi_bounds, 1)
        root.addLayout(mono_opt)
        mono_opt2 = QHBoxLayout()
        mono_opt2.addWidget(QLabel("靶孔半径(m):"))
        self.ed_circle_radius = QLineEdit()
        self.ed_circle_radius.setMaximumWidth(80)
        self.ed_circle_radius.setPlaceholderText("默认")
        self.ed_circle_radius.setToolTip(
            "留空使用 FAST-Calib 基础参数；若日志拟合半径超出默认范围，可按靶板/点云测量值调整。")
        mono_opt2.addWidget(self.ed_circle_radius)
        mono_opt2.addWidget(QLabel("保留场景验证:"))
        self.ed_holdout_scenes = QLineEdit()
        self.ed_holdout_scenes.setPlaceholderText("scene03 scene07（这些场景不参与求解，只报告验证误差）")
        mono_opt2.addWidget(self.ed_holdout_scenes, 1)
        root.addLayout(mono_opt2)

        row = QHBoxLayout()
        self.b_1 = self._step_btn(row, "1 找静止", lambda: self._start([1]))
        self.b_2 = self._step_btn(row, "2 切场景", lambda: self._start([2]))
        self.b_3 = self._step_btn(row, "3 提圆心", lambda: self._start([3]))
        self.b_4 = self._step_btn(row, "4 求解", lambda: self._start([4]))
        self.b_all = self._step_btn(row, "跑完 1–4", lambda: self._start([1, 2, 3, 4]))
        f = QFont()
        f.setBold(True)
        self.b_all.setFont(f)
        self.b_5 = self._step_btn(row, "5 检验", lambda: self._start([5]))
        self.b_stop = QPushButton("停止")
        self.b_stop.setMinimumHeight(36)
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        row.addWidget(self.b_stop)
        self.b_proj = QPushButton("去投影页")
        self.b_proj.setMinimumHeight(36)
        self.b_proj.setEnabled(False)
        self.b_proj.setToolTip("打开 Bag 工具的点云投影页，并选中刚写出的 yaml")
        self.b_proj.clicked.connect(self._open_proj)
        row.addWidget(self.b_proj)
        self.b_dir = QPushButton("打开工作目录")
        self.b_dir.setMinimumHeight(36)
        self.b_dir.clicked.connect(self._open_dir)
        row.addWidget(self.b_dir)
        row.addStretch(1)
        root.addLayout(row)

        self.lbl_stat = QLabel("选标定包和厂家内参，然后从第 1 步开始，或直接跑完 1–4")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        sf = QFont()
        sf.setPointSize(12)
        sf.setBold(True)
        self.lbl_stat.setFont(sf)
        self._stat_normal()
        root.addWidget(self.lbl_stat)

        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setVisible(False)
        root.addWidget(self.bar)

        sp = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setLineWrapMode(QTextEdit.NoWrap)
        self.console.setFont(QFont("Monospace", 9))
        sp.addWidget(self.console)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("场景去畸变图"))
        self.list_scenes = QListWidget()
        self.list_scenes.currentRowChanged.connect(lambda _i: self._show_scene())
        rv.addWidget(self.list_scenes)
        self.img = QLabel("切完场景后，这里显示去畸变图")
        self.img.setAlignment(Qt.AlignCenter)
        self.img.setMinimumSize(360, 240)
        self.img.setStyleSheet("background:#222;color:#aaa;")
        rv.addWidget(self.img, 1)
        sp.addWidget(right)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 2)
        root.addWidget(sp, 1)

        self._step_buttons = (self.b_1, self.b_2, self.b_3, self.b_4,
                              self.b_all, self.b_5, self.b_scan)
        self._mono_initialized = False
        self._update_mode_controls()

    def _path_row(self, grid, row, label, placeholder, slot, kind):
        grid.addWidget(QLabel(label), row, 0)
        ed = QLineEdit()
        ed.setPlaceholderText(placeholder)
        grid.addWidget(ed, row, 1)
        b = QPushButton("浏览…")
        b.clicked.connect(slot)
        grid.addWidget(b, row, 2)
        ed._kind = kind
        return ed

    def _topic_row(self, grid, row, label, default):
        label_widget = QLabel(label)
        grid.addWidget(label_widget, row, 0)
        cb = QComboBox()
        cb.setEditable(True)
        cb.setCurrentText(default)
        grid.addWidget(cb, row, 1, 1, 2)
        cb._default = default
        cb._label = label_widget
        return cb

    def _mode(self):
        return str(self.cb_mode.currentData() or "stereo")

    def _update_mode_controls(self, *_):
        mono = self._mode() == "mono"
        show_imu = not mono or not self.ck_no_imu.isChecked()
        for widget, visible in ((self.cb_imu, show_imu), (self.cb_still, not mono)):
            widget.setVisible(visible)
            widget._label.setVisible(visible)
        for widget in (self.cb_left, self.cb_right):
            widget.setVisible(not mono)
            widget._label.setVisible(not mono)
        for widget in (self.cb_camera,):
            widget.setVisible(mono)
            widget._label.setVisible(mono)
        for widget in (self.ck_no_imu, self.cb_roi_orientation, self.ed_roi_origin,
                       self.ed_roi_bounds):
            widget.setVisible(mono)
        self.ed_holdout_scenes.setVisible(mono)
        self.ed_circle_radius.setVisible(mono)
        for widget in self.findChildren(QLabel):
            if widget.text() in ("ROI朝向:", "粗略光心 xyz(m):", "手动 ROI xyz 范围:",
                                 "保留场景验证:", "靶孔半径(m):"):
                widget.setVisible(mono)
        if mono and not self._mono_initialized:
            if not self.st.contains("last/fc_no_imu"):
                self.ck_no_imu.setChecked(True)
            self._mono_initialized = True

    def _step_btn(self, row, text, slot):
        b = QPushButton(text)
        b.setMinimumHeight(36)
        b.clicked.connect(slot)
        row.addWidget(b)
        return b

    # ---------- 路径 ----------
    def _pick_bag(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标定包", self._start_dir(self.ed_bag.text()),
            "ROS Bag (*.bag)")
        if not path:
            return
        self.ed_bag.setText(path)
        if not self.ed_work.text().strip():
            stem = os.path.splitext(os.path.basename(path))[0]
            self.ed_work.setText(os.path.join(os.path.dirname(path),
                                              "fast_calib_" + stem))
        self.st.setValue("dir/fc", os.path.dirname(path))

    def _pick_vendor(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择相机内参", self._start_dir(self.ed_vendor.text()),
            "相机内参 (*.txt *.yaml *.yml);;所有文件 (*)")
        if path:
            self.ed_vendor.setText(path)
            self.st.setValue("dir/fc_vendor", os.path.dirname(path))

    def _pick_work(self):
        path = QFileDialog.getExistingDirectory(
            self, "选择工作目录", self._start_dir(self.ed_work.text()))
        if path:
            self.ed_work.setText(path)

    def _pick_verify(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择检验包", self._start_dir(self.ed_verify.text() or self.ed_bag.text()),
            "ROS Bag (*.bag)")
        if path:
            self.ed_verify.setText(path)

    def _start_dir(self, current):
        current = (current or "").strip()
        if current and os.path.isdir(current):
            return current
        if current and os.path.isfile(current):
            return os.path.dirname(current)
        remembered = self.st.value("dir/fc", "")
        return remembered if remembered and os.path.isdir(remembered) else os.getcwd()

    def _restore(self):
        self.ed_bag.setText(self.st.value("last/fc_bag", ""))
        if self.st.contains("last/fc_vendor"):
            vendor = self.st.value("last/fc_vendor", "")
        elif os.path.isfile(DEFAULT_VENDOR):
            vendor = DEFAULT_VENDOR
        else:
            vendor = ""
        self.ed_vendor.setText(vendor)
        self.ed_work.setText(self.st.value("last/fc_work", ""))
        self.ed_verify.setText(self.st.value("last/fc_verify", ""))
        for cb, key in ((self.cb_imu, "last/fc_imu"),
                        (self.cb_still, "last/fc_still"),
                        (self.cb_lidar, "last/fc_lidar"),
                        (self.cb_left, "last/fc_left"),
                        (self.cb_right, "last/fc_right"),
                        (self.cb_camera, "last/fc_camera")):
            saved = self.st.value(key, "")
            if saved:
                cb.setCurrentText(saved)
        mode = self.st.value("last/fc_mode", "stereo")
        i = self.cb_mode.findData(mode)
        if i >= 0:
            self.cb_mode.setCurrentIndex(i)
        frame = self.st.value("last/fc_frame", "frd")
        i = self.cb_frame.findText(frame)
        if i >= 0:
            self.cb_frame.setCurrentIndex(i)
        self.ck_no_imu.setChecked(self.st.value("last/fc_no_imu", mode == "mono", type=bool))
        self.cb_roi_orientation.setCurrentText(self.st.value("last/fc_roi_orientation", "front"))
        self.ed_roi_origin.setText(self.st.value("last/fc_roi_origin", "0.135 0 -0.032"))
        self.ed_roi_bounds.setText(self.st.value("last/fc_roi_bounds", ""))
        self.ed_holdout_scenes.setText(self.st.value("last/fc_holdout_scenes", ""))
        self.ed_circle_radius.setText(self.st.value("last/fc_circle_radius", ""))
        times = self.st.value("last/fc_times", "")
        if times:
            self.ed_times.setText(times)
        self._mono_initialized = self._mode() == "mono"
        self._update_mode_controls()
        self._refresh_scenes()

    def _save_settings(self):
        self.st.setValue("last/fc_bag", self.ed_bag.text().strip())
        self.st.setValue("last/fc_vendor", self.ed_vendor.text().strip())
        self.st.setValue("last/fc_work", self.ed_work.text().strip())
        self.st.setValue("last/fc_verify", self.ed_verify.text().strip())
        self.st.setValue("last/fc_imu", self.cb_imu.currentText().strip())
        self.st.setValue("last/fc_still", self.cb_still.currentText().strip())
        self.st.setValue("last/fc_lidar", self.cb_lidar.currentText().strip())
        self.st.setValue("last/fc_left", self.cb_left.currentText().strip())
        self.st.setValue("last/fc_right", self.cb_right.currentText().strip())
        self.st.setValue("last/fc_camera", self.cb_camera.currentText().strip())
        self.st.setValue("last/fc_mode", self._mode())
        self.st.setValue("last/fc_frame", self.cb_frame.currentText())
        self.st.setValue("last/fc_times", self.ed_times.text().strip())
        self.st.setValue("last/fc_no_imu", self.ck_no_imu.isChecked())
        self.st.setValue("last/fc_roi_orientation", self.cb_roi_orientation.currentText())
        self.st.setValue("last/fc_roi_origin", self.ed_roi_origin.text().strip())
        self.st.setValue("last/fc_roi_bounds", self.ed_roi_bounds.text().strip())
        self.st.setValue("last/fc_holdout_scenes", self.ed_holdout_scenes.text().strip())
        self.st.setValue("last/fc_circle_radius", self.ed_circle_radius.text().strip())

    # ---------- 话题扫描 ----------
    def _scan_topics(self):
        bag = self.ed_bag.text().strip()
        if not os.path.isfile(bag):
            self._warn("先选一个标定包")
            return
        if self.scan_th is not None and self.scan_th.isRunning():
            return
        self.b_scan.setEnabled(False)
        self._log("扫描话题: %s" % bag)
        self.scan_th = _ScanThread(bag)
        self.scan_th.sig_done.connect(self._on_topics)
        self.scan_th.sig_fail.connect(self._on_scan_fail)
        self.scan_th.start()

    def _on_topics(self, pairs):
        self.b_scan.setEnabled(True)
        by_type = {}
        for name, typ in pairs:
            by_type.setdefault(typ, []).append(name)
        imus, lidars, images = [], [], []
        for typ, names in by_type.items():
            if typ in IMU_TYPES or typ.endswith("/Imu"):
                imus.extend(names)
            elif "PointCloud2" in typ or "CustomMsg" in typ:
                lidars.extend(names)
            elif typ in IMAGE_TYPES or typ.endswith("/Image") or typ.endswith("/CompressedImage"):
                images.extend(names)
        self._fill_topic(self.cb_imu, imus, ["/imu/data"])
        self._fill_topic(self.cb_lidar, lidars, ["/front_up/rslidar_points"])
        self._fill_topic(self.cb_left, images, ["/s36/left/image/compressed"])
        self._fill_topic(self.cb_right, images, ["/s36/right/image/compressed"])
        self._fill_topic(self.cb_camera, images, ["/cam1/image/compressed"])
        self._fill_topic(self.cb_still, images, ["/s36/left/image/compressed"])
        self._log("话题: IMU %d, 雷达 %d, 图像 %d" % (len(imus), len(lidars), len(images)))
        self.lbl_stat.setText("话题已填上，确认后从第 1 步开始")

    def _on_scan_fail(self, msg):
        self.b_scan.setEnabled(True)
        self._log("[ERR] %s" % msg)
        self._warn("扫描话题失败:\n\n%s" % msg.splitlines()[0])

    def _fill_topic(self, combo, names, prefer):
        cur = combo.currentText().strip()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        if cur and cur in names:
            combo.setCurrentText(cur)
        else:
            pick = next((p for p in prefer if p in names), names[0] if names else cur)
            combo.setCurrentText(pick or combo._default)
        combo.blockSignals(False)

    # ---------- 跑流水线 ----------
    def _start(self, steps):
        if self.th is not None and self.th.isRunning():
            return
        err = self._check(steps)
        if err:
            self._warn(err)
            return
        self._save_settings()
        if 4 in steps:
            self.yaml_paths = []
        self._expect_yaml = 4 in steps
        os.makedirs(self.ed_work.text().strip(), exist_ok=True)
        cmds = self._commands(steps)
        self._set_busy(True)
        self.lbl_stat.setText("正在跑第 %s 步…" % "、".join(str(s) for s in steps))
        self._log("\n======== %s ========" % " ".join(str(s) for s in steps))
        self.th = _ProcThread(cmds)
        self.th.sig_log.connect(self._on_log_line)
        self.th.sig_done.connect(self._on_done)
        self.th.sig_fail.connect(self._on_fail)
        self.th.start()

    def _check(self, steps):
        if not os.path.isfile(ROS_SETUP) or not os.path.isfile(WS_SETUP):
            return "找不到 ROS 或 fast_calib_ws 的 setup.bash:\n%s\n%s" % (
                ROS_SETUP, WS_SETUP)
        bag = self.ed_bag.text().strip()
        vendor = self.ed_vendor.text().strip()
        work = self.ed_work.text().strip()
        if not os.path.isfile(bag):
            return "标定包不存在"
        if not os.path.isfile(vendor):
            return "相机内参文件不存在"
        if not work:
            return "先选工作目录"
        mode = self._mode()
        required = [(self.cb_lidar, "雷达")]
        if mode == "mono":
            required.append((self.cb_camera, "单目相机"))
            if 1 in steps and not self.ck_no_imu.isChecked():
                required.append((self.cb_imu, "IMU"))
        else:
            required.extend([(self.cb_imu, "IMU"), (self.cb_left, "左目"),
                             (self.cb_right, "右目"), (self.cb_still, "找静止用的图像")])
        for cb, name in required:
            if not cb.currentText().strip():
                return "还没填%s话题" % name
        if mode == "mono" and 3 in steps:
            bounds = self.ed_roi_bounds.text().split()
            origin = self.ed_roi_origin.text().split()
            if bounds:
                try:
                    values = [float(v) for v in bounds]
                except ValueError:
                    return "手动 ROI 要填 6 个数字：xmin xmax ymin ymax zmin zmax"
                if len(values) != 6 or any(values[i] >= values[i + 1] for i in (0, 2, 4)):
                    return "手动 ROI 要填 6 个递增范围：xmin xmax ymin ymax zmin zmax"
            else:
                try:
                    [float(v) for v in origin]
                except ValueError:
                    return "粗略光心位置要填 3 个数字：x y z"
                if len(origin) != 3:
                    return "粗略光心位置要填 3 个数字：x y z"
            if self.ed_circle_radius.text().strip():
                try:
                    if float(self.ed_circle_radius.text()) <= 0:
                        return "靶孔半径必须大于 0"
                except ValueError:
                    return "靶孔半径要填米制数字，例如 0.16"
        if 2 in steps and not os.path.isfile(os.path.join(work, "segs.json")) and 1 not in steps:
            return "还没有 segs.json，先跑第 1 步"
        if 3 in steps:
            if not os.path.isfile(FAST_BIN):
                return "找不到 fast_calib:\n%s\n先在 fast_calib_ws 里 catkin_make" % FAST_BIN
            if not glob.glob(os.path.join(work, "scenes", "scene*.bag")) and 2 not in steps:
                return "还没有场景 bag，先跑第 2 步"
        if 4 in steps and 3 not in steps:
            need = []
            if mode in ("stereo", "left"):
                need.append(os.path.join(work, "out_left"))
            if mode in ("stereo", "right"):
                need.append(os.path.join(work, "out_right"))
            if mode == "mono":
                need.append(os.path.join(work, "out_mono"))
            if not any(glob.glob(os.path.join(d, "scene*", "circle_center_record.txt"))
                       for d in need):
                return "还没有圆心记录，先跑第 3 步"
        if 5 in steps:
            bag5 = self.ed_verify.text().strip() or bag
            if not os.path.isfile(bag5):
                return "检验包不存在"
            if not self._verify_yaml():
                return "还没有投影 yaml，先跑第 4 步"
            times = self.ed_times.text().split()
            if not times:
                return "填几个检验时刻（相对包头的秒）"
            try:
                [float(x) for x in times]
            except ValueError:
                return "检验时刻要是数字，空格分开"
        return ""

    def _commands(self, steps):
        py = sys.executable
        work = self.ed_work.text().strip()
        bag = self.ed_bag.text().strip()
        vendor = self.ed_vendor.text().strip()
        mode = self._mode()
        cmds = []
        if 1 in steps:
            if mode == "mono":
                cmd = [py, os.path.join(PIPE, "01_find_still.py"),
                       "--bag", bag, "--out", os.path.join(work, "segs.json"),
                       "--image-topic", self.cb_camera.currentText().strip(),
                       "--time-source", "bag"]
                if self.ck_no_imu.isChecked():
                    cmd.append("--no-imu")
                else:
                    cmd.extend(["--imu-topic", self.cb_imu.currentText().strip()])
                cmds.append(cmd)
            else:
                cmds.append([
                    py, os.path.join(PIPE, "01_find_still.py"),
                    "--bag", bag, "--out", os.path.join(work, "segs.json"),
                    "--imu-topic", self.cb_imu.currentText().strip(),
                    "--image-topic", self.cb_still.currentText().strip()])
        if 2 in steps:
            if mode == "mono":
                cmds.append([
                    py, os.path.join(PIPE, "02_extract_scenes.py"),
                    "--bag", bag, "--segs", os.path.join(work, "segs.json"),
                    "--intrinsics", vendor, "--out-dir", os.path.join(work, "scenes"),
                    "--lidar-topic", self.cb_lidar.currentText().strip(),
                    "--camera-topic", self.cb_camera.currentText().strip(),
                    "--camera-key", "mono", "--time-source", "bag"])
            else:
                cmds.append([
                    py, os.path.join(PIPE, "02_extract_scenes.py"),
                    "--bag", bag, "--segs", os.path.join(work, "segs.json"),
                    "--intrinsics", vendor, "--out-dir", os.path.join(work, "scenes"),
                    "--lidar-topic", self.cb_lidar.currentText().strip(),
                    "--left-topic", self.cb_left.currentText().strip(),
                    "--right-topic", self.cb_right.currentText().strip()])
        if 3 in steps:
            cams = {"stereo": ("left", "right"), "left": ("left",),
                    "right": ("right",), "mono": ("mono",)}[mode]
            for cam in cams:
                cmd = [
                    py, os.path.join(PIPE, "03_run_scenes.py"),
                    "--scenes", os.path.join(work, "scenes"),
                    "--intrinsics", vendor, "--cam", cam,
                    "--out-dir", os.path.join(work, "out_" + cam),
                    "--lidar-topic", self.cb_lidar.currentText().strip(),
                    "--lidar-frame", self.cb_frame.currentText(),
                    "--binary", FAST_BIN]
                if mode == "mono":
                    cmd.extend(["--roi-orientation", self.cb_roi_orientation.currentText()])
                    if self.ed_roi_bounds.text().strip():
                        cmd.extend(["--roi-bounds"] + self.ed_roi_bounds.text().split())
                    else:
                        cmd.extend(["--roi-origin"] + self.ed_roi_origin.text().split())
                    if self.ed_circle_radius.text().strip():
                        cmd.extend(["--circle-radius", self.ed_circle_radius.text().strip()])
                cmds.append(cmd)
        if 4 in steps:
            cmd = [
                py, os.path.join(PIPE, "04_solve.py"),
                "--intrinsics", vendor, "--mode", mode,
                "--out-dir", work, "--yaml-dir", CALIB_DIR,
                "--lidar-topic", self.cb_lidar.currentText().strip(),
                "--left-topic", self.cb_left.currentText().strip(),
                "--right-topic", self.cb_right.currentText().strip()]
            if mode == "mono":
                name = self.cb_camera.currentText().strip().strip("/").split("/")[0] or "camera"
                cmd.extend(["--mono", os.path.join(work, "out_mono"),
                            "--camera-topic", self.cb_camera.currentText().strip(),
                            "--camera-name", name])
                holdouts = self.ed_holdout_scenes.text().split()
                if holdouts:
                    cmd.extend(["--holdout-scenes"] + holdouts)
            if mode in ("stereo", "left"):
                cmd.extend(["--left", os.path.join(work, "out_left")])
            if mode in ("stereo", "right"):
                cmd.extend(["--right", os.path.join(work, "out_right")])
            cmds.append(cmd)
        if 5 in steps:
            yaml_path = self._verify_yaml()
            verify_bag = self.ed_verify.text().strip() or bag
            cmds.append([
                py, os.path.join(PIPE, "05_verify.py"),
                "--bag", verify_bag, "--calib", yaml_path,
                "--times"] + self.ed_times.text().split() + [
                "--save-dir", os.path.join(work, "verify")] +
                (["--generic-projection"] if mode == "mono" else []))
        return cmds

    def _verify_yaml(self):
        mode = self._mode()
        if mode == "mono":
            hits = [p for p in self.yaml_paths if os.path.isfile(p)]
            if hits:
                return hits[-1]
            lidar = self.cb_lidar.currentText().strip().strip("/").replace("/", "_") or "lidar"
            image = self.cb_camera.currentText().strip().strip("/").replace("/", "_") or "camera"
            path = os.path.join(CALIB_DIR, "%s__%s.yaml" % (lidar, image))
            return path if os.path.isfile(path) else ""
        prefer = "right" if mode == "right" else "left"
        hits = [p for p in self.yaml_paths if os.path.isfile(p)]
        for path in hits:
            if prefer in os.path.basename(path):
                return path
        if hits:
            return hits[-1]
        path = os.path.join(CALIB_DIR, "front_up__s36_%s.yaml" % prefer)
        return path if os.path.isfile(path) else ""

    def stop(self):
        if self.th is not None and self.th.isRunning():
            self.th.abort()
            self._log("正在停止…")

    def shutdown(self):
        self.stop()
        if self.th is not None and self.th.isRunning():
            self.th.wait(3000)

    def _on_log_line(self, line):
        text = line.strip()
        if text.startswith("->") and text.endswith(".yaml"):
            path = text[2:].strip()
            if path not in self.yaml_paths:
                self.yaml_paths.append(path)
            self.b_proj.setEnabled(True)
        self._log(line)

    def _on_done(self):
        self._set_busy(False)
        self._refresh_scenes()
        if self._expect_yaml and self.yaml_paths:
            self.lbl_stat.setText("完成。yaml: " + self._verify_yaml())
            self.b_proj.setEnabled(True)
        else:
            self.lbl_stat.setText("这一步跑完了")
        self._stat_normal()

    def _on_fail(self, msg):
        self._set_busy(False)
        self._refresh_scenes()
        self.lbl_stat.setText(msg)
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#5a3030;color:#ffd0d0;padding:8px;border-radius:4px;}")
        if msg != "已取消":
            self._warn(msg)

    def _set_busy(self, busy):
        for b in self._step_buttons:
            b.setEnabled(not busy)
        self.b_stop.setEnabled(busy)
        self.bar.setVisible(busy)
        if busy:
            self.lbl_stat.setStyleSheet(
                "QLabel{background:#1e3a5f;color:#d6e8ff;padding:8px;border-radius:4px;}")

    def _stat_normal(self):
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")

    def _open_proj(self):
        yaml_path = self._verify_yaml()
        bag = self.ed_verify.text().strip() or self.ed_bag.text().strip()
        if not yaml_path or not os.path.isfile(yaml_path):
            self._warn("还没有可投影的 yaml")
            return
        self.sig_open_proj.emit(bag, yaml_path)

    def _open_dir(self):
        d = self.ed_work.text().strip()
        if not d or not os.path.isdir(d):
            self._warn("工作目录还不存在")
            return
        os.system("xdg-open %s >/dev/null 2>&1 &" % shlex.quote(d))

    def _refresh_scenes(self):
        work = self.ed_work.text().strip()
        self.list_scenes.clear()
        if not work:
            return
        pngs = sorted(glob.glob(os.path.join(work, "scenes", "scene*_undist.png")))
        for path in pngs:
            self.list_scenes.addItem(os.path.basename(path))
            self.list_scenes.item(self.list_scenes.count() - 1).setData(Qt.UserRole, path)
        if self.list_scenes.count():
            self.list_scenes.setCurrentRow(0)
        else:
            self._show_scene()

    def _show_scene(self):
        item = self.list_scenes.currentItem()
        path = item.data(Qt.UserRole) if item is not None else ""
        if not path or not os.path.isfile(path):
            self.img.setPixmap(QPixmap())
            self.img.setText("切完场景后，这里显示左右目去畸变图")
            return
        pm = QPixmap(path)
        if pm.isNull():
            self.img.setText(path)
            return
        self.img.setPixmap(pm.scaled(self.img.size(), Qt.KeepAspectRatio,
                                      Qt.SmoothTransformation))

    def resizeEvent(self, ev):
        super(FastCalibPanel, self).resizeEvent(ev)
        self._show_scene()

    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "LiDAR-相机标定", msg)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lidar2lidar_calib.py —— 雷达↔雷达外参标定页。

手动: 主/从 PCD 叠画,改 roll/pitch/yaw/xyz 点云即时跟着转,看齐了再保存。
自动: 后台调 auto_calib/bin/run_lidar2lidar（用当前外参做 ICP,不再抽地面）。

输入: 主雷达 PCD + 从雷达 PCD 及外参(度 + 米);也可从 bag 抽同一时刻。
输出: 工作目录下 stitching.pcd 和 refined_extrinsic.txt。
Bag 工具「LiDAR叠画」页用这份外参,在整包上翻帧验证对齐。
"""
import json
import os
import subprocess
import traceback

import numpy as np

from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QTextEdit, QVBoxLayout, QWidget)

import cloud_view
import pcd_view

HERE = os.path.dirname(os.path.abspath(__file__))
ORG, APP = "wuba", "analysis_ui"
BIN = os.path.join(HERE, "lidar2lidar", "auto_calib", "bin", "run_lidar2lidar")
SAMPLE_DIR = os.path.join(HERE, "lidar2lidar", "auto_calib", "data", "0001")
MAX_POINTS = 2_000_000


def write_inputs(out_dir, master, slaves):
    """写二进制要的两份 txt。slaves: [(path, roll, pitch, yaw, tx, ty, tz), ...]"""
    cloud = os.path.join(out_dir, "lidar_cloud_path.txt")
    calib = os.path.join(out_dir, "initial_extrinsic.txt")
    with open(cloud, "w") as f:
        f.write("device_id: 0\npath: %s\n" % master)
        for i, s in enumerate(slaves, 1):
            f.write("device_id: %d\npath: %s\n" % (i, s[0]))
    with open(calib, "w") as f:
        f.write("device_id: 0\n(Roll,Pitch,Yaw,tx,ty,tz): 0 0 0 0 0 0\n")
        for i, s in enumerate(slaves, 1):
            f.write("device_id: %d\n(Roll,Pitch,Yaw,tx,ty,tz): "
                    "%.8g %.8g %.8g %.8g %.8g %.8g\n" % ((i,) + tuple(s[1:])))
    return cloud, calib


def rpyxyz_to_Rt(roll, pitch, yaw, tx, ty, tz):
    """度 + 米 → (R 3x3, t 3,), 和 C++ 一样 Rz(yaw)*Ry(pitch)*Rx(roll)。"""
    r, p, y = np.deg2rad([roll, pitch, yaw])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], np.float32)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], np.float32)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], np.float32)
    t = np.array([tx, ty, tz], np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32), t


def transform_xyz(xyz, rpyxyz):
    R, t = rpyxyz_to_Rt(*rpyxyz)
    return np.ascontiguousarray(xyz, np.float32) @ R.T + t


def write_refined(path, slaves, topics=None):
    """slaves: [(path, roll, pitch, yaw, tx, ty, tz), ...]

    可额外写 path / topic。C++ 只读 initial_extrinsic.txt 的两行一组格式,
    不会读这个文件,所以这里多两行不影响自动标定。
    """
    with open(path, "w") as f:
        for i, s in enumerate(slaves, 1):
            f.write("device_id: %d\n" % i)
            if s and s[0]:
                f.write("path: %s\n" % s[0])
            topic = ""
            if topics and i - 1 < len(topics):
                topic = topics[i - 1] or ""
            if topic:
                f.write("topic: %s\n" % topic)
            f.write("(Roll,Pitch,Yaw,tx,ty,tz): "
                    "%.8f %.8f %.8f %.8f %.8f %.8f\n" % tuple(s[1:]))


def parse_cloud_paths(path):
    """lidar_cloud_path.txt → {device_id: pcd_path}。"""
    out, cur_id = {}, None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition(":")
            key, val = key.strip().lower(), val.strip()
            if key == "device_id":
                cur_id = int(val)
            elif key == "path" and cur_id is not None:
                out[cur_id] = val
                cur_id = None
    return out


def parse_extrinsic(path):
    """读 refined_extrinsic.txt / initial_extrinsic.txt。

    返回 [{id, rpyxyz, topic, path}, ...]。跳过主雷达 device_id=0 的单位外参。
    """
    items, cur = [], None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            low = key.lower()
            if low == "device_id":
                if cur is not None:
                    items.append(cur)
                cur = {"id": int(val), "rpyxyz": None, "topic": "", "path": ""}
            elif cur is None:
                continue
            elif low == "topic":
                cur["topic"] = val
            elif low == "path":
                cur["path"] = val
            elif cur["rpyxyz"] is None:
                nums = val.split()
                if len(nums) >= 6:
                    cur["rpyxyz"] = tuple(float(x) for x in nums[:6])
    if cur is not None:
        items.append(cur)

    out = []
    for it in items:
        if it["rpyxyz"] is None:
            continue
        if it["id"] == 0 and all(abs(x) < 1e-12 for x in it["rpyxyz"]):
            continue
        out.append(it)
    return out


def parse_l2l_bundle(extrinsic_path):
    """外参文件 + 同目录 lidar_cloud_path.txt → (master_pcd, [slave dict, ...])。"""
    slaves = parse_extrinsic(extrinsic_path)
    master_path = ""
    sibling = os.path.join(os.path.dirname(os.path.abspath(extrinsic_path)),
                           "lidar_cloud_path.txt")
    paths = parse_cloud_paths(sibling) if os.path.isfile(sibling) else {}
    master_path = paths.get(0, "")
    for it in slaves:
        if not it.get("path"):
            it["path"] = paths.get(it["id"], "")
    return master_path, slaves


def annotate_refined_topics(path, topics):
    """C++ 写出的 refined_extrinsic.txt 没有 topic,补上方便 bag 叠画匹配。"""
    if not path or not os.path.isfile(path) or not topics:
        return
    items = parse_extrinsic(path)
    if not items:
        return
    slaves = []
    for it in items:
        slaves.append((it.get("path") or "",) + tuple(it["rpyxyz"]))
    write_refined(path, slaves, topics=list(topics)[:len(slaves)])


def _load_xyz(path):
    xyz, fields, _vp = pcd_view.read_pcd(path)
    n = len(xyz)
    if n > MAX_POINTS:
        step = int(max(1, (n + MAX_POINTS - 1) // MAX_POINTS))
        xyz = xyz[::step]
        fields = {k: v[::step] for k, v in fields.items()}
    return xyz, fields


class BagInfoThread(QThread):
    """后台扫 bag 里的点云 topic。"""
    sig_done = pyqtSignal(object, str)

    def __init__(self, path):
        super(BagInfoThread, self).__init__()
        self.path = path

    def run(self):
        try:
            start, end, clouds = cloud_view.list_cloud_topics(self.path)
            self.sig_done.emit(
                {"path": self.path, "start": start, "end": end, "clouds": clouds},
                "")
        except Exception as ex:
            self.sig_done.emit(None, "%s\n\n%s" % (ex, traceback.format_exc()))


class ExtractThread(QThread):
    """按时刻从 bag 抽各雷达最近一帧,写成 PCD。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal(object, str)  # results, out_dir
    sig_fail = pyqtSignal(str)

    def __init__(self, bag_path, bag_start, t_rel, items, out_dir):
        super(ExtractThread, self).__init__()
        self.bag_path = bag_path
        self.bag_start = bag_start
        self.t_rel = t_rel
        self.items = items
        self.out_dir = out_dir
        self._abort = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            results = cloud_view.extract_synced_clouds(
                self.bag_path, self.bag_start, self.t_rel, self.items,
                self.out_dir, log=lambda s: self.sig_log.emit(str(s)),
                aborted=lambda: self._abort)
            if self._abort:
                self.sig_fail.emit("已取消")
                return
            self.sig_done.emit(results, self.out_dir)
        except Exception as ex:
            if self._abort or str(ex) == "已取消":
                self.sig_fail.emit("已取消")
            else:
                self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


class CalibThread(QThread):
    """后台跑 C++ 标定,把 stdout 刷到界面。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal(str)   # stitching.pcd
    sig_fail = pyqtSignal(str)

    def __init__(self, binary, cloud_txt, calib_txt, cwd):
        super(CalibThread, self).__init__()
        self.binary = binary
        self.cloud_txt = cloud_txt
        self.calib_txt = calib_txt
        self.cwd = cwd
        self._abort = False
        self._proc = None

    def abort(self):
        self._abort = True
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()

    def run(self):
        try:
            cmd = [self.binary, self.cloud_txt, self.calib_txt]
            self.sig_log.emit("$ cd %s\n$ %s\n" % (self.cwd, " ".join(cmd)))
            self._proc = subprocess.Popen(
                cmd, cwd=self.cwd, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
            for line in self._proc.stdout:
                self.sig_log.emit(line.rstrip("\n"))
            rc = self._proc.wait()
            if self._abort:
                self.sig_fail.emit("已取消")
                return
            if rc != 0:
                self.sig_fail.emit("标定进程退出码 %d" % rc)
                return
            stitched = os.path.join(self.cwd, "stitching.pcd")
            if not os.path.isfile(stitched):
                self.sig_fail.emit("标定结束但没写出 stitching.pcd")
                return
            self.sig_done.emit(stitched)
        except Exception as ex:
            self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


class SlaveRow(QWidget):
    """一行从雷达: 路径 + 初值 roll/pitch/yaw(°) + xyz(m)。"""
    removed = pyqtSignal(object)
    changed = pyqtSignal()

    def __init__(self, path="", rpyxyz=(0, 0, 0, 0, 0, 0)):
        super(SlaveRow, self).__init__()
        self.ed = QLineEdit(path)
        self.ed.setPlaceholderText("从雷达 PCD")
        self.ed.editingFinished.connect(self.changed)
        b_pick = QPushButton("浏览…")
        b_pick.clicked.connect(self._pick)
        b_del = QPushButton("删除")
        b_del.clicked.connect(lambda: self.removed.emit(self))
        self.sp = []
        labels = ("R°", "P°", "Y°", "tx", "ty", "tz")
        ranges = ((-180, 180, 3, 0.5), (-180, 180, 3, 0.5), (-180, 180, 3, 0.5),
                  (-20, 20, 4, 0.01), (-20, 20, 4, 0.01), (-20, 20, 4, 0.01))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.ed, 1)
        lay.addWidget(b_pick)
        for lab, rng, val in zip(labels, ranges, rpyxyz):
            lay.addWidget(QLabel(lab))
            s = QDoubleSpinBox()
            s.setRange(rng[0], rng[1])
            s.setDecimals(rng[2])
            s.setSingleStep(rng[3])
            s.setValue(float(val))
            s.setMaximumWidth(96)
            s.valueChanged.connect(self.changed)
            self.sp.append(s)
            lay.addWidget(s)
        lay.addWidget(b_del)

    def _pick(self):
        start = self.ed.text().strip() or os.path.expanduser("~")
        if os.path.isfile(start):
            start = os.path.dirname(start)
        f, _ = QFileDialog.getOpenFileName(self, "选择从雷达 PCD", start,
                                           "PCD (*.pcd);;所有文件 (*)")
        if f:
            self.ed.setText(f)
            self.changed.emit()

    def set_steps(self, deg, metre):
        for s in self.sp[:3]:
            s.setSingleStep(deg)
        for s in self.sp[3:]:
            s.setSingleStep(metre)

    def nudge(self, axis, delta):
        """axis 0..5 = R P Y tx ty tz。"""
        s = self.sp[axis]
        s.setValue(s.value() + delta)

    def data(self):
        path = os.path.expanduser(self.ed.text().strip())
        vals = tuple(s.value() for s in self.sp)
        return (path,) + vals


class Lidar2LidarPanel(QWidget):
    """选主/从雷达 PCD,手动叠画调外参,也可跑 C++ 自动标定。"""

    def __init__(self):
        super(Lidar2LidarPanel, self).__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.bag_th = None
        self.ext_th = None
        self.res = None          # (xyz, fields, src)
        self.out_dir = ""
        self._bag_info = None
        self._pending_sel = None   # (master_topic, [slave_topics], t_rel)
        self._bag_req = 0
        self._ov_key = None        # (master_path, (slave_paths,))
        self._ov_master = None     # xyz
        self._ov_slaves = []       # [xyz, ...]
        self._suspend_preview = False
        self._slave_topics = []    # 从 bag 抽帧时记下,写入 refined 方便叠画验证
        self._build_ui()
        self._restore()

    def _build_ui(self):
        root = QVBoxLayout(self)

        bag = QGroupBox("从 bag 抽一帧（多雷达同一时刻）")
        bg = QGridLayout(bag)
        bg.addWidget(QLabel("Bag:"), 0, 0)
        self.ed_bag = QLineEdit()
        self.ed_bag.setPlaceholderText("含多个雷达 topic 的 rosbag,抽完会填到下面的 PCD 路径")
        bg.addWidget(self.ed_bag, 0, 1)
        b_bag = QPushButton("浏览…")
        b_bag.clicked.connect(self._pick_bag)
        bg.addWidget(b_bag, 0, 2)

        bg.addWidget(QLabel("主雷达 topic:"), 1, 0)
        self.combo_bag_master = QComboBox()
        self.combo_bag_master.currentIndexChanged.connect(self._on_master_topic)
        bg.addWidget(self.combo_bag_master, 1, 1, 1, 2)

        bg.addWidget(QLabel("从雷达 topic:"), 2, 0, 1, 1, Qt.AlignTop)
        self.list_slaves = QListWidget()
        self.list_slaves.setMaximumHeight(92)
        self.list_slaves.setToolTip("勾上要一起抽的从雷达,主雷达那条会自动排除")
        bg.addWidget(self.list_slaves, 2, 1, 1, 2)

        bg.addWidget(QLabel("时刻 (相对包头):"), 3, 0)
        trow = QHBoxLayout()
        self.sl_t = QSlider(Qt.Horizontal)
        self.sl_t.setRange(0, 1)
        self.sl_t.setEnabled(False)
        self.sl_t.valueChanged.connect(self._on_t_slider)
        trow.addWidget(self.sl_t, 1)
        self.sp_t = QDoubleSpinBox()
        self.sp_t.setDecimals(3)
        self.sp_t.setSingleStep(0.1)
        self.sp_t.setSuffix(" s")
        self.sp_t.setEnabled(False)
        self.sp_t.valueChanged.connect(self._on_t_spin)
        trow.addWidget(self.sp_t)
        self.lbl_tdur = QLabel("")
        trow.addWidget(self.lbl_tdur)
        bg.addLayout(trow, 3, 1, 1, 2)

        self.b_extract = QPushButton("抽这一时刻写成 PCD")
        self.b_extract.setEnabled(False)
        self.b_extract.setToolTip("每台雷达取离该时刻最近的一帧,写入输出目录并填到下面")
        self.b_extract.clicked.connect(self._extract_clicked)
        bg.addWidget(self.b_extract, 4, 1, 1, 1, Qt.AlignLeft)
        bg.setColumnStretch(1, 1)
        root.addWidget(bag)

        box = QGroupBox("输入")
        g = QGridLayout(box)
        g.addWidget(QLabel("主雷达 PCD (id=0):"), 0, 0)
        self.ed_master = QLineEdit()
        self.ed_master.setPlaceholderText("目标雷达点云,其它雷达往它对齐")
        g.addWidget(self.ed_master, 0, 1)
        b_m = QPushButton("浏览…")
        b_m.clicked.connect(self._pick_master)
        g.addWidget(b_m, 0, 2)
        b_ex = QPushButton("填入示例 0001")
        b_ex.setToolTip("用自带的 top/left/right 三雷达样例")
        b_ex.clicked.connect(self._fill_sample)
        g.addWidget(b_ex, 0, 3)

        g.addWidget(QLabel("从雷达 (外参: 度 / 米, T_主←从):"), 1, 0, 1, 1, Qt.AlignTop)
        slaves = QWidget()
        self.slave_lay = QVBoxLayout(slaves)
        self.slave_lay.setContentsMargins(0, 0, 0, 0)
        g.addWidget(slaves, 1, 1, 1, 3)
        b_add = QPushButton("添加从雷达")
        b_add.clicked.connect(lambda: self._add_slave())
        g.addWidget(b_add, 2, 1, 1, 1, Qt.AlignLeft)

        g.addWidget(QLabel("输出目录:"), 3, 0)
        self.ed_out = QLineEdit()
        self.ed_out.setPlaceholderText("留空则写到主雷达同目录的 lidar2lidar_out/")
        g.addWidget(self.ed_out, 3, 1)
        b_out = QPushButton("浏览…")
        b_out.clicked.connect(self._pick_out)
        g.addWidget(b_out, 3, 2)
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        row = QHBoxLayout()
        self.b_preview = QPushButton("叠画预览")
        self.b_preview.setMinimumHeight(46)
        self.b_preview.setMinimumWidth(120)
        f = QFont(); f.setPointSize(11); f.setBold(True)
        self.b_preview.setFont(f)
        self.b_preview.setToolTip(
            "把从雷达按当前外参变到主雷达坐标系叠画。\n"
            "bag 点云已乘过驱动 yaml 时,外参从 0 0 0 0 0 0 开始调。")
        self.b_preview.clicked.connect(lambda: self._preview(reset=True))
        row.addWidget(self.b_preview)
        self.b_save = QPushButton("保存手动结果")
        self.b_save.setMinimumHeight(46)
        self.b_save.setEnabled(False)
        self.b_save.setToolTip("写出 refined_extrinsic.txt 和 stitching.pcd")
        self.b_save.clicked.connect(self._save_manual)
        row.addWidget(self.b_save)
        self.b_run = QPushButton("自动标定")
        self.b_run.setMinimumHeight(46)
        self.b_run.setToolTip("用当前从雷达外参当起点做点面 ICP,不再抽地面。初值请先手动叠画调准。")
        self.b_run.clicked.connect(self.start)
        row.addWidget(self.b_run)
        self.b_stop = QPushButton("停止")
        self.b_stop.setMinimumHeight(46)
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        row.addWidget(self.b_stop)
        self.b_pcl = QPushButton("用 pcl_viewer 打开")
        self.b_pcl.setMinimumHeight(46)
        self.b_pcl.setEnabled(False)
        self.b_pcl.clicked.connect(self.open_pcl)
        row.addWidget(self.b_pcl)
        self.b_open = QPushButton("打开输出目录")
        self.b_open.setMinimumHeight(46)
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self.open_dir)
        row.addWidget(self.b_open)
        row.addStretch(1)
        root.addLayout(row)

        nudge = QHBoxLayout()
        nudge.addWidget(QLabel("微调步距:"))
        self.sp_dstep = QDoubleSpinBox()
        self.sp_dstep.setRange(0.01, 15.0)
        self.sp_dstep.setDecimals(2)
        self.sp_dstep.setValue(0.5)
        self.sp_dstep.setSuffix(" °")
        self.sp_dstep.valueChanged.connect(self._sync_steps)
        nudge.addWidget(self.sp_dstep)
        self.sp_tstep = QDoubleSpinBox()
        self.sp_tstep.setRange(0.001, 1.0)
        self.sp_tstep.setDecimals(3)
        self.sp_tstep.setValue(0.02)
        self.sp_tstep.setSuffix(" m")
        self.sp_tstep.valueChanged.connect(self._sync_steps)
        nudge.addWidget(self.sp_tstep)
        for i, lab in enumerate(("R", "P", "Y", "x", "y", "z")):
            bp = QPushButton(lab + "+")
            bm = QPushButton(lab + "−")
            bp.setFixedWidth(40)
            bm.setFixedWidth(40)
            bp.clicked.connect(lambda _=False, a=i, s=1: self._nudge(a, s))
            bm.clicked.connect(lambda _=False, a=i, s=-1: self._nudge(a, s))
            nudge.addWidget(bp)
            nudge.addWidget(bm)
        nudge.addWidget(QLabel("调第一台从雷达;改上面数字也会立刻叠画"))
        nudge.addStretch(1)
        root.addLayout(nudge)

        self.lbl_stat = QLabel("选主雷达 + 从雷达,点「叠画预览」,改外参看点云对齐")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        self._stat_normal()
        sf = QFont(); sf.setPointSize(12); sf.setBold(True)
        self.lbl_stat.setFont(sf)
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
        self.console.setMinimumWidth(320)
        sp.addWidget(self.console)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        tb = QHBoxLayout()
        tb.addWidget(QLabel("着色:"))
        self.combo_color = QComboBox()
        self.combo_color.addItem(cloud_view.COLOR_LIDAR)
        self.combo_color.addItem(cloud_view.COLOR_Z)
        self.combo_color.currentTextChanged.connect(self._recolor)
        tb.addWidget(self.combo_color)
        tb.addWidget(QLabel("点大小:"))
        self.sp_size = QSpinBox()
        self.sp_size.setRange(1, 10)
        self.sp_size.setValue(1)
        self.sp_size.valueChanged.connect(lambda v: self.canvas.set_point_size(v))
        tb.addWidget(self.sp_size)
        self.ck_axes = QCheckBox("显示坐标轴")
        self.ck_axes.setChecked(True)
        self.ck_axes.toggled.connect(lambda v: self.canvas.set_axes_visible(v))
        tb.addWidget(self.ck_axes)
        b_rst = QPushButton("重置视角")
        b_rst.clicked.connect(lambda: self.canvas.reset_view())
        tb.addWidget(b_rst)
        tb.addStretch(1)
        rv.addLayout(tb)
        self.canvas = cloud_view.CloudCanvas()
        self.canvas.setMinimumSize(320, 240)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        rv.addWidget(self.canvas, 1)
        sp.addWidget(right)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([380, 1200])
        root.addWidget(sp, 1)

        if self.slave_lay.count() == 0:
            self._add_slave()

    def _slave_rows(self):
        return [self.slave_lay.itemAt(i).widget()
                for i in range(self.slave_lay.count())]

    def _add_slave(self, path="", rpyxyz=(0, 0, 0, 0, 0, 0)):
        row = SlaveRow(path, rpyxyz)
        row.removed.connect(self._del_slave)
        row.changed.connect(self._on_slave_changed)
        row.set_steps(self.sp_dstep.value(), self.sp_tstep.value())
        self.slave_lay.addWidget(row)
        return row

    def _del_slave(self, row):
        if len(self._slave_rows()) <= 1:
            return self._warn("至少留一台从雷达")
        self.slave_lay.removeWidget(row)
        row.setParent(None)
        row.deleteLater()

    def _clear_slaves(self):
        while self.slave_lay.count():
            item = self.slave_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _pick_master(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择主雷达 PCD", self._last_dir(),
            "PCD (*.pcd);;所有文件 (*)")
        if f:
            self.ed_master.setText(f)
            self.st.setValue("dir/l2l", os.path.dirname(f))

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(
            self, "选择输出目录", self._last_dir())
        if d:
            self.ed_out.setText(d)

    def _pick_bag(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择含多雷达的 Bag", self._last_dir("dir/l2l_bag"),
            "ROS Bag (*.bag);;所有文件 (*)")
        if f:
            self.ed_bag.setText(f)
            self.st.setValue("dir/l2l_bag", os.path.dirname(f))
            self._load_bag(f)

    def _last_dir(self, key="dir/l2l"):
        d = self.st.value(key, "")
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _load_bag(self, path):
        path = os.path.expanduser(path)
        if not os.path.isfile(path):
            return self._warn("bag 不存在:\n%s" % path)
        if self.bag_th is not None:
            self.bag_th.wait(2000)
        self._bag_info = None
        self.b_extract.setEnabled(False)
        self.combo_bag_master.clear()
        self.list_slaves.clear()
        self.lbl_stat.setText("正在读 bag 索引…")
        self._log("扫描 bag: %s\n" % path)
        self._bag_req += 1
        req = self._bag_req
        self.bag_th = BagInfoThread(path)
        self.bag_th.sig_done.connect(
            lambda info, err, r=req: self._on_bag_info(info, err, r))
        self.bag_th.finished.connect(lambda: setattr(self, "bag_th", None))
        self.bag_th.start()

    def _on_bag_info(self, info, err, req=None):
        if req is not None and req != self._bag_req:
            return
        if info is None:
            self.lbl_stat.setText("读 bag 失败")
            return self._warn("读 bag 失败:\n%s" % err.splitlines()[0])
        self._bag_info = info
        clouds = info["clouds"]
        dur = max(0.0, info["end"] - info["start"])
        self.combo_bag_master.blockSignals(True)
        self.combo_bag_master.clear()
        self.list_slaves.clear()
        for name, mtype, cnt in clouds:
            self.combo_bag_master.addItem("%s  (%d帧, %s)" % (name, cnt, mtype),
                                          (name, mtype))
            item = QListWidgetItem("%s  (%d帧)" % (name, cnt))
            item.setData(Qt.UserRole, (name, mtype))
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.list_slaves.addItem(item)
        self.combo_bag_master.blockSignals(False)
        self.sl_t.blockSignals(True)
        self.sp_t.blockSignals(True)
        self.sl_t.setRange(0, max(1, int(round(dur * 1000))))
        self.sl_t.setValue(0)
        self.sl_t.setEnabled(True)
        self.sp_t.setRange(0.0, max(dur, 0.001))
        self.sp_t.setValue(0.0)
        self.sp_t.setEnabled(True)
        self.sl_t.blockSignals(False)
        self.sp_t.blockSignals(False)
        self.lbl_tdur.setText("/ %.1f s" % dur)
        self.b_extract.setEnabled(len(clouds) >= 2)
        if not clouds:
            self.lbl_stat.setText("这个 bag 没有点云 topic")
            return self._warn("没有 PointCloud2 / Livox CustomMsg topic")
        self.lbl_stat.setText("bag 里 %d 个雷达 topic,拖时刻后点「抽这一时刻」"
                              % len(clouds))
        self._stat_normal()
        self.st.setValue("last/l2l_bag", info["path"])
        if not self.ed_out.text().strip():
            stem = os.path.splitext(os.path.basename(info["path"]))[0]
            self.ed_out.setText(os.path.join(os.path.dirname(info["path"]),
                                             stem + "_l2l"))
        if self._pending_sel is None:
            self.combo_bag_master.setCurrentIndex(0)
            self._on_master_topic()
            if self.list_slaves.count() >= 2:
                for i in range(1, self.list_slaves.count()):
                    self.list_slaves.item(i).setCheckState(Qt.Checked)
        self._apply_pending_sel()

    def _apply_pending_sel(self):
        if not self._pending_sel or not self._bag_info:
            return
        mname, snames, t_rel = self._pending_sel
        self._pending_sel = None
        for i in range(self.combo_bag_master.count()):
            data = self.combo_bag_master.itemData(i)
            if data and data[0] == mname:
                self.combo_bag_master.setCurrentIndex(i)
                break
        sset = set(snames)
        for i in range(self.list_slaves.count()):
            item = self.list_slaves.item(i)
            topic = item.data(Qt.UserRole)[0]
            item.setCheckState(Qt.Checked if topic in sset else Qt.Unchecked)
        dur = max(0.0, self._bag_info["end"] - self._bag_info["start"])
        self.sp_t.setValue(min(max(float(t_rel), 0.0), dur if dur > 0 else float(t_rel)))

    def _on_master_topic(self, *_):
        data = self.combo_bag_master.currentData()
        if not data:
            return
        master = data[0]
        for i in range(self.list_slaves.count()):
            item = self.list_slaves.item(i)
            topic = item.data(Qt.UserRole)[0]
            if topic == master:
                item.setCheckState(Qt.Unchecked)

    def _on_t_slider(self, val):
        self.sp_t.blockSignals(True)
        self.sp_t.setValue(val / 1000.0)
        self.sp_t.blockSignals(False)

    def _on_t_spin(self, val):
        self.sl_t.blockSignals(True)
        self.sl_t.setValue(int(round(val * 1000)))
        self.sl_t.blockSignals(False)

    def _checked_slaves(self):
        master = self.combo_bag_master.currentData()
        mname = master[0] if master else None
        out = []
        for i in range(self.list_slaves.count()):
            item = self.list_slaves.item(i)
            if item.checkState() != Qt.Checked:
                continue
            data = item.data(Qt.UserRole)
            if data[0] == mname:
                continue
            out.append(data)
        return out

    def _extract_clicked(self):
        if self._bag_info is None:
            return self._warn("请先选择 bag")
        master = self.combo_bag_master.currentData()
        if not master:
            return self._warn("请选择主雷达 topic")
        slaves = self._checked_slaves()
        if not slaves:
            return self._warn("请至少勾一台从雷达 topic")
        self.extract_from_bag(
            self._bag_info["path"], self._bag_info["start"],
            self.sp_t.value(), master, slaves)

    def extract_from_bag(self, bag_path, bag_start, t_rel, master, slaves,
                         out_dir=None):
        """从 bag 抽对齐帧。Bag 工具页也可以调这个。

        master: (topic, mtype); slaves: [(topic, mtype), ...]
        """
        if self.th is not None:
            return self._warn("正在标定,先停掉再抽帧")
        if self.ext_th is not None:
            return self._warn("正在抽帧")
        bag_path = os.path.expanduser(bag_path)
        if not os.path.isfile(bag_path):
            return self._warn("bag 不存在:\n%s" % bag_path)
        if out_dir is None:
            out_dir = os.path.expanduser(self.ed_out.text().strip())
        if not out_dir:
            stem = os.path.splitext(os.path.basename(bag_path))[0]
            out_dir = os.path.join(os.path.dirname(os.path.abspath(bag_path)),
                                   stem + "_l2l")
        self.ed_bag.setText(bag_path)
        self.ed_out.setText(out_dir)
        self._pending_sel = (master[0], [s[0] for s in slaves], t_rel)
        items = [("master", master[0], master[1])]
        items += [("slave", s[0], s[1]) for s in slaves]
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            return self._warn("创建输出目录失败:\n%s" % e)

        self.b_extract.setEnabled(False)
        self.b_run.setEnabled(False)
        self.b_preview.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.bar.setVisible(True)
        self._stat_normal()
        self.lbl_stat.setText("正在从 bag 抽帧 t=%.3f s …" % t_rel)
        self._log("抽帧  bag=%s  t=%.3f s  主=%s  从=%s\n输出 %s\n"
                  % (bag_path, t_rel, master[0],
                     ", ".join(s[0] for s in slaves), out_dir))
        self.ext_th = ExtractThread(bag_path, bag_start, t_rel, items, out_dir)
        self.ext_th.sig_log.connect(self._log)
        self.ext_th.sig_done.connect(self._on_extracted)
        self.ext_th.sig_fail.connect(self._on_extract_fail)
        self.ext_th.finished.connect(self._extract_finished)
        self.ext_th.start()
        if self._bag_info is None or self._bag_info.get("path") != bag_path:
            self._load_bag(bag_path)
        else:
            self._apply_pending_sel()

    def _on_extracted(self, results, out_dir):
        master = next((r for r in results if r["role"] == "master"), None)
        slaves = [r for r in results if r["role"] == "slave"]
        if master is None or not slaves:
            return self._on_extract_fail("抽帧结果不完整")
        old_rpy = [row.data()[1:] for row in self._slave_rows()]
        self.ed_master.setText(master["path"])
        self.ed_out.setText(out_dir)
        self.out_dir = out_dir
        self._suspend_preview = True
        self._clear_slaves()
        for i, s in enumerate(slaves):
            # bag 点云已乘驱动 yaml,相对外参从 0 开始;不要沿用上次手填的数
            self._add_slave(s["path"], (0, 0, 0, 0, 0, 0))
        self._suspend_preview = False
        dts = [abs(r["dt"]) for r in results]
        worst = max(dts) if dts else 0.0
        self.lbl_stat.setText(
            "已抽 %d 台雷达  │  最大时间差 %.1f ms  │  外参从 0 调,点云已叠画"
            % (len(results), worst * 1000.0))
        self._stat_normal()
        self.b_open.setEnabled(True)
        self._slave_topics = [s["topic"] for s in slaves]
        self.st.setValue("last/l2l_master", master["path"])
        self.st.setValue("last/l2l_out", out_dir)
        self.st.setValue("dir/l2l", out_dir)
        self.st.setValue("last/l2l_topics", json.dumps({
            "master": master["topic"], "slaves": self._slave_topics}))
        self._log("最大 |Δt| = %.1f ms。bag 点云已乘过驱动 yaml,外参从 0 0 0 0 0 0 开始调。\n"
                  % (worst * 1000.0))
        self._preview(reset=True)

    def _on_extract_fail(self, msg):
        self.lbl_stat.setText("抽帧失败" if not msg.startswith("已取消") else "已取消")
        self._stat_normal()
        self._log("\n[ERR] %s\n" % msg)
        if not msg.startswith("已取消"):
            self._warn("抽帧失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    def _extract_finished(self):
        self.ext_th = None
        self.b_extract.setEnabled(self._bag_info is not None
                                  and len(self._bag_info.get("clouds") or []) >= 2)
        if self.th is None:
            self.b_run.setEnabled(True)
            self.b_preview.setEnabled(True)
            self.b_stop.setEnabled(False)
            self.bar.setVisible(False)

    def _fill_sample(self):
        top = os.path.join(SAMPLE_DIR, "top.pcd")
        left = os.path.join(SAMPLE_DIR, "left.pcd")
        right = os.path.join(SAMPLE_DIR, "right.pcd")
        if not os.path.isfile(top):
            return self._warn("找不到示例数据:\n%s" % SAMPLE_DIR)
        self.ed_master.setText(top)
        self._suspend_preview = True
        self._clear_slaves()
        self._add_slave(left, (0, 0, 90, -0.0676, 0.6258, -0.3515))
        self._add_slave(right, (0, 0, -90, -0.0001, -0.4633, -0.4660))
        self._suspend_preview = False
        self.ed_out.setText(os.path.join(SAMPLE_DIR, "lidar2lidar_out"))
        self.st.setValue("dir/l2l", SAMPLE_DIR)
        self._log("已填入示例: %s (top + left + right)\n" % SAMPLE_DIR)
        self._preview(reset=True)

    def _restore(self):
        self.ed_master.setText(self.st.value("last/l2l_master", ""))
        self.ed_out.setText(self.st.value("last/l2l_out", ""))
        bag = self.st.value("last/l2l_bag", "")
        if bag:
            self.ed_bag.setText(bag)
        raw = self.st.value("last/l2l_slaves", "")
        rows = []
        if raw:
            try:
                rows = json.loads(raw)
            except (TypeError, ValueError):
                rows = []
        if rows:
            self._suspend_preview = True
            self._clear_slaves()
            for item in rows:
                path = item.get("path", "")
                rpy = item.get("rpyxyz") or [0, 0, 0, 0, 0, 0]
                self._add_slave(path, tuple(rpy))
            self._suspend_preview = False
        elif self.slave_lay.count() == 0:
            self._add_slave()
        raw_tp = self.st.value("last/l2l_topics", "")
        if raw_tp:
            try:
                self._slave_topics = list(json.loads(raw_tp).get("slaves") or [])
            except (TypeError, ValueError):
                self._slave_topics = []

    def _sync_steps(self, *_):
        deg, metre = self.sp_dstep.value(), self.sp_tstep.value()
        for row in self._slave_rows():
            row.set_steps(deg, metre)

    def _nudge(self, axis, sign):
        rows = self._slave_rows()
        if not rows:
            return
        step = self.sp_dstep.value() if axis < 3 else self.sp_tstep.value()
        rows[0].nudge(axis, sign * step)

    def _on_slave_changed(self):
        if self._suspend_preview or self._ov_master is None:
            return
        got = self._collect()
        if not got:
            return
        master, slaves, _out = got
        key = (master, tuple(s[0] for s in slaves))
        if key != self._ov_key:
            return
        self._draw_overlay(slaves, reset=False)

    def _preview(self, reset=True):
        if self.th is not None:
            return self._warn("正在自动标定")
        got = self._collect()
        if not got:
            return
        master, slaves, out = got
        key = (master, tuple(s[0] for s in slaves))
        try:
            if key != self._ov_key:
                mxyz, _mf = _load_xyz(master)
                sxyz = []
                for s in slaves:
                    xyz, _f = _load_xyz(s[0])
                    sxyz.append(xyz)
                self._ov_master = mxyz
                self._ov_slaves = sxyz
                self._ov_key = key
                if reset:
                    self.canvas.arm_reset()
            elif reset:
                self.canvas.arm_reset()
        except Exception as ex:
            self._ov_key = None
            self._ov_master = None
            self._ov_slaves = []
            return self._warn("读 PCD 失败:\n%s" % ex)
        self.out_dir = out
        self.b_open.setEnabled(True)
        self._draw_overlay(slaves, reset=False)
        self.st.setValue("last/l2l_master", master)
        self.st.setValue("last/l2l_out", out)
        self.st.setValue("last/l2l_slaves", json.dumps([
            {"path": s[0], "rpyxyz": list(s[1:])} for s in slaves]))

    def _draw_overlay(self, slaves, reset=False):
        if self._ov_master is None:
            return
        parts = [self._ov_master]
        lids = [np.zeros(len(self._ov_master), np.float32)]
        for i, (xyz, s) in enumerate(zip(self._ov_slaves, slaves), 1):
            parts.append(transform_xyz(xyz, s[1:]))
            lids.append(np.full(len(xyz), float(i), np.float32))
        xyz = np.vstack(parts)
        fields = {"lidar_id": np.concatenate(lids)}
        if reset:
            self.canvas.arm_reset()
        self.res = (xyz, fields, None)
        self._sync_color_modes(fields)
        if not getattr(self, "_ov_colored", False):
            self.combo_color.blockSignals(True)
            self.combo_color.setCurrentText(cloud_view.COLOR_LIDAR)
            self.combo_color.blockSignals(False)
            self._ov_colored = True
        scalars, srange = cloud_view.pick_scalars(
            xyz, fields, self.combo_color.currentText())
        self.canvas.set_point_size(self.sp_size.value())
        self.canvas.set_axes_visible(self.ck_axes.isChecked())
        self.canvas.show_cloud(xyz, scalars, srange)
        n_s = sum(len(s) for s in self._ov_slaves)
        rpy = slaves[0][1:]
        self.lbl_stat.setText(
            "手动叠画  主 %d + 从 %d 点  │  R%.2f P%.2f Y%.2f  t %.3f %.3f %.3f"
            % ((len(self._ov_master), n_s) + rpy))
        self._stat_normal()
        self.b_save.setEnabled(True)
        self.b_pcl.setEnabled(True)

    def _save_manual(self):
        got = self._collect()
        if not got:
            return
        master, slaves, out = got
        if self._ov_master is None or self._ov_key != (master, tuple(s[0] for s in slaves)):
            self._preview(reset=False)
            if self._ov_master is None:
                return
        try:
            os.makedirs(out, exist_ok=True)
        except OSError as e:
            return self._warn("创建输出目录失败:\n%s" % e)
        self.out_dir = out
        write_inputs(out, master, slaves)
        extra = os.path.join(out, "refined_extrinsic.txt")
        write_refined(extra, slaves, topics=self._slave_topics or None)
        stitched = os.path.join(out, "stitching.pcd")
        xyz, fields, _ = self.res
        cloud_view.write_pcd(stitched, xyz, fields.get("lidar_id"))
        self.res = (xyz, fields, stitched)
        self.st.setValue("last/l2l_master", master)
        self.st.setValue("last/l2l_out", out)
        self.st.setValue("last/l2l_slaves", json.dumps([
            {"path": s[0], "rpyxyz": list(s[1:])} for s in slaves]))
        self._log("已保存\n  %s\n  %s\n可到「1. Bag 工具 → LiDAR叠画」翻帧验证这份外参\n"
                  % (extra, stitched))
        with open(extra) as f:
            self._log(f.read() + "\n")
        self.lbl_stat.setText("已保存  │  %s" % extra)
        self.b_open.setEnabled(True)
        self.b_pcl.setEnabled(True)

    def _collect(self):
        master = os.path.expanduser(self.ed_master.text().strip())
        if not master or not os.path.isfile(master):
            self._warn("请先选择主雷达 PCD")
            return None
        slaves = []
        for row in self._slave_rows():
            d = row.data()
            if not d[0]:
                continue
            if not os.path.isfile(d[0]):
                self._warn("从雷达 PCD 不存在:\n%s" % d[0])
                return None
            slaves.append(d)
        if not slaves:
            self._warn("请至少添加一台从雷达")
            return None
        out = os.path.expanduser(self.ed_out.text().strip())
        if not out:
            out = os.path.join(os.path.dirname(os.path.abspath(master)),
                               "lidar2lidar_out")
        return master, slaves, out

    def start(self):
        if self.ext_th is not None:
            return self._warn("正在抽帧,等它结束再标定")
        if not os.path.isfile(BIN):
            return self._warn(
                "找不到标定程序:\n%s\n\n请先编译:\n"
                "  cd %s && mkdir -p build && cd build && cmake .. && make"
                % (BIN, os.path.dirname(os.path.dirname(BIN))))
        got = self._collect()
        if not got:
            return
        master, slaves, out = got
        try:
            os.makedirs(out, exist_ok=True)
        except OSError as e:
            return self._warn("创建输出目录失败:\n%s" % e)
        cloud_txt, calib_txt = write_inputs(out, master, slaves)

        self.st.setValue("last/l2l_master", master)
        self.st.setValue("last/l2l_out", out)
        self.st.setValue("last/l2l_slaves", json.dumps([
            {"path": s[0], "rpyxyz": list(s[1:])} for s in slaves]))
        self.st.setValue("dir/l2l", os.path.dirname(master))

        self.console.clear()
        self.res = None
        self.out_dir = out
        self.canvas.arm_reset()
        self.canvas.clear()
        self.b_run.setEnabled(False)
        self.b_preview.setEnabled(False)
        self.b_save.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.b_pcl.setEnabled(False)
        self.b_open.setEnabled(True)
        self.bar.setVisible(True)
        self._stat_normal()
        self.lbl_stat.setText("标定中,请稍候…")
        self._log("主雷达: %s\n从雷达 %d 台\n输出: %s\n"
                  % (master, len(slaves), out))

        self.th = CalibThread(BIN, cloud_txt, calib_txt, out)
        self.th.sig_log.connect(self._log)
        self.th.sig_done.connect(self._done)
        self.th.sig_fail.connect(self._fail)
        self.th.finished.connect(self._finished)
        self.th.start()

    def stop(self):
        if self.ext_th is not None:
            self.ext_th.abort()
            self.lbl_stat.setText("正在停止抽帧…")
        if self.th is not None:
            self.th.abort()
            self.lbl_stat.setText("正在停止…")

    def _finished(self):
        self.b_run.setEnabled(True)
        self.b_preview.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.bar.setVisible(False)
        self.th = None

    def _done(self, stitched):
        try:
            xyz, fields, _vp = pcd_view.read_pcd(stitched)
        except Exception as ex:
            return self._fail("读 stitching.pcd 失败: %s" % ex)
        n = len(xyz)
        if n > MAX_POINTS:
            step = int(max(1, (n + MAX_POINTS - 1) // MAX_POINTS))
            xyz = xyz[::step]
            fields = {k: v[::step] for k, v in fields.items()}
            self._log("点太多,显示抽稀 %d → %d\n" % (n, len(xyz)))
        self.res = (xyz, fields, stitched)
        self._sync_color_modes(fields)
        scalars, srange = cloud_view.pick_scalars(
            xyz, fields, self.combo_color.currentText())
        self.canvas.set_point_size(self.sp_size.value())
        self.canvas.set_axes_visible(self.ck_axes.isChecked())
        self.canvas.show_cloud(xyz, scalars, srange)
        extra = os.path.join(self.out_dir, "refined_extrinsic.txt")
        if os.path.isfile(extra):
            annotate_refined_topics(extra, self._slave_topics)
        self.lbl_stat.setText("完成  │  显示 %d 点  │  %s" % (len(xyz), stitched))
        self._stat_normal()
        self.b_pcl.setEnabled(len(xyz) > 0)
        if os.path.isfile(extra):
            with open(extra) as f:
                self._log("\n—— 精化外参 %s ——\n%s\n可到「1. Bag 工具 → LiDAR叠画」翻帧验证\n"
                          % (extra, f.read()))

    def _fail(self, msg):
        self.lbl_stat.setText("标定失败" if not msg.startswith("已取消") else "已取消")
        self._stat_normal()
        self._log("\n[ERR] %s\n" % msg)
        if not msg.startswith("已取消"):
            self._warn("标定失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    def _sync_color_modes(self, fields):
        modes = cloud_view.available_color_modes(fields)
        cur = [self.combo_color.itemText(i) for i in range(self.combo_color.count())]
        if cur == modes:
            return
        keep = self.combo_color.currentText()
        self.combo_color.blockSignals(True)
        self.combo_color.clear()
        self.combo_color.addItems(modes)
        if keep in modes:
            self.combo_color.setCurrentText(keep)
        self.combo_color.blockSignals(False)

    def _recolor(self, *_):
        if not self.res:
            return
        xyz, fields, _ = self.res
        scalars, srange = cloud_view.pick_scalars(
            xyz, fields, self.combo_color.currentText())
        self.canvas.show_cloud(xyz, scalars, srange)

    def open_pcl(self):
        if not self.res:
            return
        path = self.res[2]
        if not path or not os.path.isfile(path):
            got = self._collect()
            if not got:
                return
            out = got[2]
            try:
                os.makedirs(out, exist_ok=True)
            except OSError as e:
                return self._warn("创建输出目录失败:\n%s" % e)
            path = os.path.join(out, "stitching.pcd")
            xyz, fields, _ = self.res
            try:
                cloud_view.write_pcd(path, xyz, fields.get("lidar_id"))
            except Exception as e:
                return QMessageBox.warning(self, "写 PCD 失败", str(e))
            self.res = (xyz, fields, path)
        try:
            subprocess.Popen(["pcl_viewer", path])
        except Exception as e:
            QMessageBox.warning(self, "pcl_viewer 打开失败", str(e))

    def open_dir(self):
        d = self.out_dir or self.ed_out.text().strip()
        if not d:
            return
        os.system("xdg-open %s >/dev/null 2>&1 &" % d.replace(" ", r"\ "))

    def shutdown(self):
        if self.ext_th is not None:
            self.ext_th.abort()
            self.ext_th.wait(5000)
            self.ext_th = None
        if self.bag_th is not None:
            self.bag_th.wait(3000)
            self.bag_th = None
        if self.th is not None:
            self.th.abort()
            self.th.wait(5000)
            self.th = None
        if self.canvas is not None:
            self.canvas.shutdown()

    def _stat_normal(self):
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")

    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "提示", msg)

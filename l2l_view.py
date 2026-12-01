#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bag 多雷达叠画验证: 用 lidar2lidar 标定外参把从雷达变到主雷达坐标系,翻帧看齐不齐。

给 bag_tool.py 的「LiDAR叠画」页用。VTK 缺失时 import 会抛异常,调用方降级成说明页。
"""
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np

from PyQt5.QtCore import QMutex, QSettings, Qt, QThread, QWaitCondition, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSizePolicy, QSlider, QSpinBox, QVBoxLayout, QWidget)

import cloud_view
from lidar2lidar_calib import (
    APP, ORG, parse_l2l_bundle, transform_xyz)

DT_WARN = 0.08  # 配对时间差超过这个(秒)就在状态栏标出来


def _downsample(xyz, fields, max_points):
    n = len(xyz)
    if n <= max_points or max_points <= 0:
        return xyz, fields
    step = int(np.ceil(n / float(max_points)))
    xyz = xyz[::step]
    fields = {k: v[::step] for k, v in fields.items()}
    return xyz, fields


def topic_from_pcd(pcd_path, cloud_topics):
    """slave_front_up_rslidar_points.pcd → 对上 bag 里的 /front_up/rslidar_points。"""
    if not pcd_path:
        return ""
    stem = os.path.splitext(os.path.basename(pcd_path))[0]
    for prefix in ("master_", "slave_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for name, _mtype, _cnt in cloud_topics:
        if cloud_view.topic_stem(name) == stem:
            return name
    return ""


def remembered_topics():
    """标定页抽帧时记下的主/从 topic。"""
    raw = QSettings(ORG, APP).value("last/l2l_topics", "")
    if not raw:
        return "", []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return "", []
    return data.get("master") or "", list(data.get("slaves") or [])


def match_topics(master_pcd, slaves, cloud_topics):
    """给主雷达和每台从雷达猜 topic。返回 (master_topic, [slave_topic, ...])。"""
    names = [t[0] for t in cloud_topics]
    mem_m, mem_s = remembered_topics()
    master = ""
    if mem_m in names:
        master = mem_m
    if not master:
        master = topic_from_pcd(master_pcd, cloud_topics)
    if not master and names:
        master = names[0]

    used = set([master] if master else [])
    out = []
    for i, it in enumerate(slaves):
        cand = it.get("topic") or ""
        if cand not in names or cand in used:
            cand = topic_from_pcd(it.get("path") or "", cloud_topics)
        if (not cand or cand in used) and i < len(mem_s) and mem_s[i] in names:
            if mem_s[i] not in used:
                cand = mem_s[i]
        if not cand or cand in used:
            cand = ""
            for name in names:
                if name not in used:
                    cand = name
                    break
        out.append(cand)
        if cand:
            used.add(cand)
    return master, out


def stitch(parts, extr_by_id, apply_tf=True, visible=None):
    """把各雷达点云拼成一朵,带 lidar_id。visible 是要画的 device_id 集合。"""
    chunks, lids = [], []
    for p in parts:
        did = int(p["id"])
        if visible is not None and did not in visible:
            continue
        xyz = p["xyz"]
        if did != 0 and apply_tf:
            rpy = extr_by_id.get(did)
            if rpy is not None:
                xyz = transform_xyz(xyz, rpy)
        chunks.append(np.ascontiguousarray(xyz, np.float32))
        lids.append(np.full(len(xyz), float(did), np.float32))
    if not chunks:
        empty = np.empty((0, 3), np.float32)
        return empty, {"lidar_id": np.empty((0,), np.float32)}
    xyz = np.vstack(chunks)
    fields = {"lidar_id": np.concatenate(lids)}
    n = len(xyz)
    if n > cloud_view.MAX_POINTS:
        step = int(max(1, (n + cloud_view.MAX_POINTS - 1) // cloud_view.MAX_POINTS))
        xyz = xyz[::step]
        fields = {k: v[::step] for k, v in fields.items()}
    return xyz, fields


class L2LSeekThread(QThread):
    """常驻一个 bag:按主雷达帧号取帧,从雷达各取时间最近的一帧。

    和 CloudSeekThread 一样只处理最新请求;主雷达用 chunk 计数,从雷达用邻近 chunk 配对。
    """
    indexed = pyqtSignal(object, str)
    frame = pyqtSignal(int, object, str)

    def __init__(self, path, bag_start, master, slaves, max_points=cloud_view.MAX_POINTS):
        super(L2LSeekThread, self).__init__()
        self.path = path
        self.bag_start = float(bag_start)
        self.master_topic, self.master_type = master
        self.slaves = list(slaves)  # [(id, topic, datatype), ...]
        self.max_points = int(max_points)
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

    def _wait_idx(self):
        self._mutex.lock()
        while self._pending is None and not self._quit:
            self._cond.wait(self._mutex)
        if self._quit:
            self._mutex.unlock()
            return None
        idx = self._pending
        self._pending = None
        self._mutex.unlock()
        return idx

    def _read_cloud(self, bag, pos, datatype):
        _conn, msg, stamp = bag._read_message(pos)
        xyz, fields = cloud_view.decode_cloud(msg, datatype)
        xyz, fields = _downsample(xyz, fields, self.max_points)
        return xyz, fields, stamp.to_sec()

    def _read_master_chunk(self, bag, idx, conn_ids, cumsum, cache):
        k = int(np.searchsorted(cumsum, idx, side="right"))
        if k >= len(bag._chunks):
            raise RuntimeError("帧号超出范围")
        prev = 0 if k == 0 else int(cumsum[k - 1])
        local = idx - prev
        if cache[0] != k:
            cache[0] = k
            cache[1] = cloud_view._read_chunk_topic_index(
                bag, bag._chunks[k], conn_ids)
        entries = cache[1]
        if local < 0 or local >= len(entries):
            raise RuntimeError("chunk 内帧号不对: %d/%d" % (local, len(entries)))
        return self._read_cloud(bag, entries[local].position, self.master_type)

    def _read_slave(self, bag, topic, datatype, t_abs):
        entry, _n = cloud_view._nearest_topic_entry(bag, topic, t_abs)
        if entry is None:
            raise RuntimeError("topic 中没有消息: %s" % topic)
        return self._read_cloud(bag, entry.position, datatype)

    def _payload(self, t_abs, mxyz, mfields, slave_hits):
        parts = [{
            "id": 0, "topic": self.master_topic,
            "xyz": mxyz, "fields": mfields, "dt": 0.0,
        }]
        for (sid, topic, _typ), (xyz, fields, t_s) in zip(self.slaves, slave_hits):
            parts.append({
                "id": int(sid), "topic": topic,
                "xyz": xyz, "fields": fields, "dt": float(t_s - t_abs),
            })
        return {"t_rel": float(t_abs - self.bag_start), "parts": parts}

    def _loop_chunk(self, bag):
        conn_ids = cloud_view._topic_conn_ids(bag, self.master_topic)
        if not conn_ids or not getattr(bag, "_chunks", None):
            return False
        counts = cloud_view._chunk_counts(bag, conn_ids)
        n = int(counts.sum())
        if n <= 0:
            self.indexed.emit(None, "topic 中没有消息: %s" % self.master_topic)
            return True
        cumsum = np.cumsum(counts)
        t0 = t1 = None
        for ch, c in zip(bag._chunks, counts):
            if c <= 0:
                continue
            ts, te = ch.start_time.to_sec(), ch.end_time.to_sec()
            t0 = ts if t0 is None else min(t0, ts)
            t1 = te if t1 is None else max(t1, te)
        t0 = (t0 if t0 is not None else self.bag_start) - self.bag_start
        t1 = (t1 if t1 is not None else self.bag_start) - self.bag_start
        times = (np.linspace(t0, t1, n, dtype=np.float64)
                 if n > 1 else np.array([t0], dtype=np.float64))
        self.indexed.emit(times, "")
        cache = [-1, None]
        while True:
            idx = self._wait_idx()
            if idx is None:
                return True
            if not 0 <= idx < n:
                continue
            try:
                mxyz, mf, t_abs = self._read_master_chunk(
                    bag, idx, conn_ids, cumsum, cache)
                hits = [self._read_slave(bag, topic, typ, t_abs)
                        for _sid, topic, typ in self.slaves]
                times[idx] = t_abs - self.bag_start
                self.frame.emit(idx, self._payload(t_abs, mxyz, mf, hits), "")
            except Exception as e:
                self.frame.emit(idx, None, str(e))
        return True

    def _loop_full(self, bag):
        try:
            m_conns = list(bag._get_connections(self.master_topic))
            m_ent = list(bag._get_entries(m_conns))
        except Exception as e:
            self.indexed.emit(
                None, "读取索引失败(包可能未建索引,先跑 rosbag reindex): %s" % e)
            return
        if not m_ent:
            self.indexed.emit(None, "topic 中没有消息: %s" % self.master_topic)
            return
        mpos = [e.position for e in m_ent]
        mtimes = np.array([e.time.to_sec() for e in m_ent], dtype=np.float64)
        slave_idx = []
        for sid, topic, typ in self.slaves:
            try:
                conns = list(bag._get_connections(topic))
                ent = list(bag._get_entries(conns))
            except Exception as e:
                self.indexed.emit(None, "读取索引失败 %s: %s" % (topic, e))
                return
            if not ent:
                self.indexed.emit(None, "topic 中没有消息: %s" % topic)
                return
            spos = [e.position for e in ent]
            stimes = np.array([e.time.to_sec() for e in ent], dtype=np.float64)
            slave_idx.append((sid, topic, typ, spos, stimes))

        self.indexed.emit(mtimes - self.bag_start, "")
        n = len(mpos)
        while True:
            idx = self._wait_idx()
            if idx is None:
                return
            if not 0 <= idx < n:
                continue
            try:
                mxyz, mf, t_abs = self._read_cloud(
                    bag, mpos[idx], self.master_type)
                if abs(t_abs) < 1e-9:
                    t_abs = float(mtimes[idx])
                hits = []
                for _sid, _topic, typ, spos, stimes in slave_idx:
                    j = int(np.argmin(np.abs(stimes - t_abs)))
                    xyz, fields, t_s = self._read_cloud(bag, spos[j], typ)
                    if abs(t_s) < 1e-9:
                        t_s = float(stimes[j])
                    hits.append((xyz, fields, t_s))
                self.frame.emit(idx, self._payload(t_abs, mxyz, mf, hits), "")
            except Exception as e:
                self.frame.emit(idx, None, str(e))

    def run(self):
        try:
            bag = cloud_view.open_bag_ro(self.path)
        except Exception as e:
            self.indexed.emit(None, str(e))
            return
        try:
            if not self._loop_chunk(bag):
                self._loop_full(bag)
        finally:
            bag.close()


class SlaveSlot(QWidget):
    """一台从雷达: 是否显示 + topic + 外参摘要。"""
    changed = pyqtSignal()       # 显示开关,已加载时只重画
    topic_changed = pyqtSignal()  # 改 topic 后需要重新「加载」

    def __init__(self, device_id, rpyxyz, parent=None):
        super(SlaveSlot, self).__init__(parent)
        self.device_id = int(device_id)
        self.rpyxyz = tuple(rpyxyz)
        self.ck = QCheckBox("从 #%d" % self.device_id)
        self.ck.setChecked(True)
        self.ck.setToolTip("叠画时显示这台从雷达")
        self.combo = QComboBox()
        self.combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.lbl = QLabel()
        self.lbl.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        self._set_rpy_text()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.ck)
        lay.addWidget(self.combo, 1)
        lay.addWidget(self.lbl)
        self.ck.toggled.connect(self.changed)
        self.combo.currentIndexChanged.connect(self.topic_changed)

    def _set_rpy_text(self):
        r, p, y, tx, ty, tz = self.rpyxyz
        self.lbl.setText("R%.2f P%.2f Y%.2f  t %.3f %.3f %.3f"
                         % (r, p, y, tx, ty, tz))
        self.lbl.setToolTip("T_主←从 , 度和米。来自 refined_extrinsic.txt")

    def set_rpyxyz(self, rpyxyz):
        self.rpyxyz = tuple(rpyxyz)
        self._set_rpy_text()

    def set_topics(self, cloud_topics, selected="", exclude=(), force=False):
        self.combo.blockSignals(True)
        if force:
            keep = selected
        else:
            keep = selected or (
                self.combo.currentData()[0] if self.combo.currentData() else "")
        self.combo.clear()
        self.combo.addItem("（未选择）", None)
        for name, mtype, cnt in cloud_topics:
            if name in exclude:
                continue
            self.combo.addItem("%s  (%d帧)" % (name, cnt), (name, mtype))
            if name == keep:
                self.combo.setCurrentIndex(self.combo.count() - 1)
        self.combo.blockSignals(False)

    def topic_data(self):
        return self.combo.currentData()

    def visible(self):
        return self.ck.isChecked()


class L2LVerifyPage(QWidget):
    """Bag 工具右侧页: 选外参 + 主/从 topic,叠画翻帧验证标定。"""

    def __init__(self, parent=None):
        super(L2LVerifyPage, self).__init__(parent)
        self.st = QSettings(ORG, APP)
        self.bag_path = ""
        self.bag_start = 0.0
        self.cloud_topics = []
        self._extra_files = []
        self._master_pcd = ""
        self.th = None
        self.times = None
        self._req = 0
        self._cur = None
        self._pcd_dir = None
        self._slots = []
        self._build_ui()
        self._reload_files(select_default=True)

    def _build_ui(self):
        pv = QVBoxLayout(self)

        row = QHBoxLayout()
        row.addWidget(QLabel("外参文件:"))
        self.combo_ex = QComboBox()
        self.combo_ex.setToolTip(
            "「6. LiDAR↔LiDAR」写出的 refined_extrinsic.txt。\n"
            "同目录若有 lidar_cloud_path.txt,会按 PCD 文件名猜 topic。")
        self.combo_ex.currentIndexChanged.connect(self._on_file_changed)
        row.addWidget(self.combo_ex, 1)
        b_browse = QPushButton("浏览…")
        b_browse.clicked.connect(self._browse_file)
        row.addWidget(b_browse)
        b_scan = QPushButton("重新扫描")
        b_scan.setToolTip("标定页刚写出新外参时点这里刷新")
        b_scan.clicked.connect(lambda: self._reload_files(select_default=False))
        row.addWidget(b_scan)
        pv.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("主雷达:"))
        self.combo_master = QComboBox()
        self.combo_master.currentIndexChanged.connect(self._on_master_changed)
        row2.addWidget(self.combo_master, 1)
        self.btn_load = QPushButton("加载")
        self.btn_load.setEnabled(False)
        self.btn_load.setToolTip("按主雷达帧索引翻帧,从雷达取时间最近的一帧再按外参叠画")
        self.btn_load.clicked.connect(self.load)
        row2.addWidget(self.btn_load)
        pv.addLayout(row2)

        self.slot_host = QVBoxLayout()
        self.slot_host.setContentsMargins(0, 0, 0, 0)
        pv.addLayout(self.slot_host)

        row3 = QHBoxLayout()
        self.ck_tf = QCheckBox("应用外参")
        self.ck_tf.setChecked(True)
        self.ck_tf.setToolTip(
            "勾上:从雷达变到主雷达坐标系(看标定齐不齐)\n"
            "去掉:各雷达仍在自己坐标系(看没标之前差多少)")
        self.ck_tf.toggled.connect(self._draw)
        row3.addWidget(self.ck_tf)
        row3.addWidget(QLabel("着色:"))
        self.combo_color = QComboBox()
        self.combo_color.addItems([
            cloud_view.COLOR_LIDAR, cloud_view.COLOR_Z,
            cloud_view.COLOR_DIST, cloud_view.COLOR_SOLID])
        self.combo_color.currentTextChanged.connect(self._draw)
        row3.addWidget(self.combo_color)
        row3.addWidget(QLabel("点大小:"))
        self.sp_size = QSpinBox()
        self.sp_size.setRange(1, 10)
        self.sp_size.setValue(2)
        self.sp_size.valueChanged.connect(
            lambda v: self.canvas.set_point_size(v))
        row3.addWidget(self.sp_size)
        self.ck_axes = QCheckBox("显示坐标轴")
        self.ck_axes.setChecked(True)
        self.ck_axes.toggled.connect(
            lambda v: self.canvas.set_axes_visible(v))
        row3.addWidget(self.ck_axes)
        b_rst = QPushButton("重置视角")
        b_rst.clicked.connect(lambda: self.canvas.reset_view())
        row3.addWidget(b_rst)
        self.btn_pcl = QPushButton("用 pcl_viewer 打开当前帧")
        self.btn_pcl.setEnabled(False)
        self.btn_pcl.clicked.connect(self.open_pcl)
        row3.addWidget(self.btn_pcl)
        row3.addStretch(1)
        pv.addLayout(row3)

        self.lbl = QLabel(
            "选 bag 和外参(页 6 标定得到的 refined_extrinsic.txt),点「加载」翻帧看多雷达是否对齐")
        self.lbl.setWordWrap(True)
        pv.addWidget(self.lbl)

        self.canvas = cloud_view.CloudCanvas()
        self.canvas.setMinimumSize(320, 240)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        pv.addWidget(self.canvas, 1)

        row4 = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(36)
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        self.lbl_frame = QLabel("帧 -/-")
        for w in (self.btn_prev, self.btn_next):
            w.setEnabled(False)
        row4.addWidget(self.btn_prev)
        row4.addWidget(self.slider, 1)
        row4.addWidget(self.btn_next)
        row4.addWidget(self.lbl_frame)
        pv.addLayout(row4)

    # ---------- bag 生命周期 ----------
    def set_bag(self, path, bag_start):
        self.bag_path = path or ""
        self.bag_start = float(bag_start or 0.0)

    def set_cloud_topics(self, cloud_topics):
        self.cloud_topics = list(cloud_topics or [])
        self.combo_master.blockSignals(True)
        keep = self.combo_master.currentData()
        keep_name = keep[0] if keep else ""
        self.combo_master.clear()
        for name, mtype, cnt in sorted(self.cloud_topics, key=lambda x: -x[2]):
            self.combo_master.addItem("%s  (%d帧)" % (name, cnt), (name, mtype))
            if name == keep_name:
                self.combo_master.setCurrentIndex(self.combo_master.count() - 1)
        self.combo_master.blockSignals(False)
        self._fill_slot_topics(rematch=True)
        self._sync_load_btn()
        if self.cloud_topics:
            self.lbl.setText(
                "找到 %d 个点云 topic。选外参、对上主/从雷达,点「加载」翻帧验证对齐。"
                % len(self.cloud_topics))
        else:
            self.lbl.setText("此 bag 没有点云 topic,无法做雷达叠画验证")

    def clear_bag(self):
        self._req += 1
        self._stop()
        self.bag_path = ""
        self.bag_start = 0.0
        self.cloud_topics = []
        self.times = None
        self._cur = None
        self.combo_master.clear()
        self._fill_slot_topics()
        self.btn_load.setEnabled(False)
        self.btn_pcl.setEnabled(False)
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(False)
        self.btn_prev.setEnabled(False)
        self.btn_next.setEnabled(False)
        self.lbl_frame.setText("帧 -/-")
        self.canvas.clear()
        self.lbl.setText(
            "选 bag 和外参(页 6 标定得到的 refined_extrinsic.txt),点「加载」翻帧看多雷达是否对齐")

    def shutdown(self):
        self._req += 1
        self._stop()
        if self.canvas is not None:
            self.canvas.shutdown()
        if self._pcd_dir:
            shutil.rmtree(self._pcd_dir, ignore_errors=True)
            self._pcd_dir = None

    # ---------- 外参文件 ----------
    def _candidate_files(self):
        files, seen = [], set()

        def add(path, tag):
            if not path:
                return
            path = os.path.abspath(os.path.expanduser(path))
            if path in seen or not os.path.isfile(path):
                return
            seen.add(path)
            files.append((tag, path))

        out = self.st.value("last/l2l_out", "")
        if out:
            add(os.path.join(out, "refined_extrinsic.txt"), "上次标定")
            add(os.path.join(out, "initial_extrinsic.txt"), "上次初值")
        add(self.st.value("last/l2l_verify_file", ""), "上次验证")
        for path in self._extra_files:
            add(path, "浏览")
        return files

    def _reload_files(self, select_default=False):
        cur = self.combo_ex.currentData()
        files = self._candidate_files()
        self.combo_ex.blockSignals(True)
        self.combo_ex.clear()
        self.combo_ex.addItem("（未选择，点右边「浏览…」或从下拉框里挑）", None)
        for tag, path in files:
            self.combo_ex.addItem(
                "%s  —  %s" % (tag, path), path)
        idx = 0
        if cur:
            for i in range(self.combo_ex.count()):
                if self.combo_ex.itemData(i) == cur:
                    idx = i
                    break
        elif select_default and files:
            idx = 1
        self.combo_ex.setCurrentIndex(idx)
        self.combo_ex.blockSignals(False)
        self._on_file_changed()

    def _browse_file(self):
        start = self.combo_ex.currentData() or self.st.value("last/l2l_out", "")
        if start and os.path.isfile(start):
            start = os.path.dirname(start)
        if not start or not os.path.isdir(start):
            start = os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择雷达外参", start,
            "外参 (*.txt);;所有文件 (*)")
        if not path:
            return
        try:
            _m, slaves = parse_l2l_bundle(path)
        except Exception as e:
            QMessageBox.warning(self, "外参读不了", "%s\n\n%s" % (path, e))
            return
        if not slaves:
            QMessageBox.warning(
                self, "外参读不了",
                "%s\n里没有从雷达外参(需要 device_id≥1 的 Roll/Pitch/Yaw/xyz)。" % path)
            return
        if path not in self._extra_files:
            self._extra_files.append(path)
        self._reload_files(select_default=False)
        for i in range(self.combo_ex.count()):
            if self.combo_ex.itemData(i) == os.path.abspath(path):
                self.combo_ex.setCurrentIndex(i)
                break

    def _current_file(self):
        return self.combo_ex.currentData()

    def _on_file_changed(self):
        path = self._current_file()
        if not path:
            self._rebuild_slots([])
            self._sync_load_btn()
            return
        try:
            master_pcd, slaves = parse_l2l_bundle(path)
        except Exception as e:
            self._rebuild_slots([])
            self.lbl.setText("外参读失败: %s" % e)
            self._sync_load_btn()
            return
        self._master_pcd = master_pcd
        old_ids = [s.device_id for s in self._slots]
        new_ids = [it["id"] for it in slaves]
        if old_ids == new_ids and self._slots:
            for slot, it in zip(self._slots, slaves):
                slot.set_rpyxyz(it["rpyxyz"])
            if self._cur is not None:
                self._draw()
        else:
            self._stop()
            self._cur = None
            self._rebuild_slots(slaves)
            self._fill_slot_topics(prefer=slaves, rematch=True)
            self.canvas.clear()
        self._sync_load_btn()

    def _rebuild_slots(self, slaves):
        while self.slot_host.count():
            item = self.slot_host.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._slots = []
        for it in slaves:
            slot = SlaveSlot(it["id"], it["rpyxyz"])
            slot.changed.connect(self._on_slot_changed)
            slot.topic_changed.connect(self._sync_load_btn)
            self.slot_host.addWidget(slot)
            self._slots.append(slot)

    def _on_slot_changed(self):
        if self._cur is not None:
            self._draw()
        self._sync_load_btn()

    def _on_master_changed(self):
        self._fill_slot_topics(rematch=False)
        self._sync_load_btn()

    def _master_name(self):
        data = self.combo_master.currentData()
        return data[0] if data else ""

    def _fill_slot_topics(self, prefer=None, rematch=False):
        if not self._slots:
            return
        names = [t[0] for t in self.cloud_topics]
        path = self._current_file()
        if prefer is None and rematch and path:
            try:
                mp, prefer = parse_l2l_bundle(path)
                self._master_pcd = mp
            except Exception:
                prefer = []
        hints = []
        master = self._master_name()
        if rematch and prefer:
            _m, hints = match_topics(
                self._master_pcd, prefer, self.cloud_topics)
            if _m and _m in names:
                for i in range(self.combo_master.count()):
                    data = self.combo_master.itemData(i)
                    if data and data[0] == _m:
                        self.combo_master.blockSignals(True)
                        self.combo_master.setCurrentIndex(i)
                        self.combo_master.blockSignals(False)
                        master = _m
                        break
        exclude = (master,) if master else ()
        for i, slot in enumerate(self._slots):
            want = ""
            if rematch:
                want = hints[i] if i < len(hints) else ""
                if want == master:
                    want = ""
            slot.set_topics(
                self.cloud_topics, selected=want, exclude=exclude, force=rematch)

    def _sync_load_btn(self):
        ok = bool(self.bag_path and self._current_file()
                  and self.combo_master.currentData() and self._slots)
        if ok:
            topics = []
            for s in self._slots:
                d = s.topic_data()
                if not d:
                    ok = False
                    break
                topics.append(d[0])
            if ok and len(set(topics)) != len(topics):
                ok = False
        if len(self.cloud_topics) < 2:
            ok = False
        self.btn_load.setEnabled(ok)

    def _extr_by_id(self):
        return {s.device_id: s.rpyxyz for s in self._slots}

    def _visible_ids(self):
        ids = set([0])
        for s in self._slots:
            if s.visible():
                ids.add(s.device_id)
        return ids

    # ---------- 加载 / 取帧 ----------
    def load(self):
        if not self.bag_path:
            return QMessageBox.warning(self, "提示", "请先选择 bag")
        path = self._current_file()
        if not path:
            return QMessageBox.warning(self, "提示", "请先选外参文件")
        master = self.combo_master.currentData()
        if not master:
            return QMessageBox.warning(self, "提示", "请选择主雷达 topic")
        slaves = []
        seen = set([master[0]])
        for s in self._slots:
            d = s.topic_data()
            if not d:
                return QMessageBox.warning(
                    self, "提示", "从雷达 #%d 还没选 topic" % s.device_id)
            if d[0] in seen:
                return QMessageBox.warning(
                    self, "提示", "topic 重复了: %s" % d[0])
            seen.add(d[0])
            slaves.append((s.device_id, d[0], d[1]))
        if not slaves:
            return QMessageBox.warning(self, "提示", "至少要有一台从雷达")

        self._stop()
        self._req += 1
        req = self._req
        self._cur = None
        self.times = None
        self.btn_pcl.setEnabled(False)
        self.canvas.arm_reset()
        self.lbl.setText("正在建帧索引 %s …" % master[0])
        n = 1 + len(slaves)
        max_pts = max(20000, cloud_view.MAX_POINTS // n)
        self.th = L2LSeekThread(
            self.bag_path, self.bag_start, master, slaves, max_points=max_pts)
        self.th.indexed.connect(
            lambda times, err, r=req, tp=master[0]:
            self._on_indexed(times, err, r, tp))
        self.th.frame.connect(
            lambda i, payload, err, r=req: self._on_frame(i, payload, err, r))
        self.th.start()
        self.st.setValue("last/l2l_verify_file", path)

    def _on_indexed(self, times, err, req, topic):
        if req != self._req:
            return
        if times is None:
            self.lbl.setText("加载失败: " + err)
            QMessageBox.warning(self, "叠画加载失败", err)
            return
        self.times = times
        n = len(times)
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.btn_prev.setEnabled(True)
        self.btn_next.setEnabled(True)
        dur = float(times[-1] - times[0]) if n else 0.0
        rate = (n - 1) / dur if dur > 1e-6 else 0.0
        self.lbl.setText("%s  |  %d 帧 / %.1f s / %.1f Hz  |  从雷达按最近时刻配对"
                         % (topic, n, dur, rate))
        self.th.request(0)

    def _on_frame(self, idx, payload, err, req):
        if req != self._req:
            return
        if payload is None:
            self.lbl_frame.setText("帧 %d 读取失败" % idx)
            self.lbl.setText("取帧失败: " + err)
            return
        self._cur = payload
        self._cur["idx"] = idx
        self._draw()
        self.btn_pcl.setEnabled(True)

    def _draw(self, *_):
        if not self._cur:
            return
        xyz, fields = stitch(
            self._cur["parts"], self._extr_by_id(),
            apply_tf=self.ck_tf.isChecked(), visible=self._visible_ids())
        scalars, srange = cloud_view.pick_scalars(
            xyz, fields, self.combo_color.currentText())
        self.canvas.set_point_size(self.sp_size.value())
        self.canvas.set_axes_visible(self.ck_axes.isChecked())
        self.canvas.show_cloud(xyz, scalars, srange)

        idx = int(self._cur.get("idx", 0))
        n = len(self.times) if self.times is not None else 0
        t = float(self._cur.get("t_rel", 0.0))
        bits = []
        worst = 0.0
        for p in self._cur["parts"]:
            did = int(p["id"])
            if did != 0 and did not in self._visible_ids():
                continue
            tag = "主" if did == 0 else "从%d" % did
            dt = float(p.get("dt") or 0.0)
            worst = max(worst, abs(dt))
            if did == 0:
                bits.append("%s %s %d点" % (tag, p["topic"], len(p["xyz"])))
            else:
                bits.append("%s %s %d点 Δt=%+.0fms"
                            % (tag, p["topic"], len(p["xyz"]), dt * 1000.0))
        tf = "外参已应用" if self.ck_tf.isChecked() else "未变换(各雷达自己的坐标系)"
        extra = "  │  时间差偏大" if worst > DT_WARN else ""
        self.lbl_frame.setText("帧 %d/%d   t=%.2f s   %d 点"
                               % (idx + 1, n, t, len(xyz)))
        self.lbl.setText("%s  │  %s%s" % ("  ·  ".join(bits), tf, extra))

    def _on_slider(self, v):
        if self.th is not None and self.times is not None:
            self.th.request(v)

    def _step(self, d):
        if self.times is None:
            return
        self.slider.setValue(
            int(np.clip(self.slider.value() + d, 0, len(self.times) - 1)))

    def open_pcl(self):
        if not self._cur:
            return
        xyz, fields = stitch(
            self._cur["parts"], self._extr_by_id(),
            apply_tf=self.ck_tf.isChecked(), visible=self._visible_ids())
        if self._pcd_dir is None:
            self._pcd_dir = tempfile.mkdtemp(prefix="bag_tool_l2l_")
        idx = int(self._cur.get("idx", 0))
        path = os.path.join(self._pcd_dir, "l2l_%06d.pcd" % idx)
        try:
            cloud_view.write_pcd(path, xyz, fields.get("lidar_id"))
            subprocess.Popen(["pcl_viewer", path])
        except Exception as e:
            QMessageBox.warning(self, "pcl_viewer 打开失败", str(e))

    def _stop(self):
        if self.th is not None:
            self.th.stop()
            self.th.wait(3000)
            self.th = None

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect all sensor extrinsics from a calibration delivery YAML/JSON."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from PyQt5.QtCore import Qt, QSettings
from PyQt5.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib import rcParams
from matplotlib.figure import Figure

rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


SENSOR_LABELS = {
    "cam0": "右环视相机", "cam1": "后环视相机", "cam2": "左环视相机",
    "cam3": "前环视相机", "s36_left": "森云左目", "s36_right": "森云右目",
    "lidar_front_legacy": "前雷达 legacy", "lidar_front_native": "前雷达 native",
    "lidar_rear_native": "后雷达 native", "lidar_rear_legacy": "后雷达 legacy",
}

# The legacy/native names are coordinate-output variants of the same physical
# lidar. Keep only the package's current October profile visible on first load.
DEFAULT_VISIBLE = {
    "cam0", "cam1", "cam2", "cam3", "s36_left", "s36_right",
    "lidar_front_legacy", "lidar_rear_native",
}

FRAME_STATUS = {
    "cam0": "方向映射为推断；环视相对外参已验证；相对 base_link 的绝对链受雷视连接影响",
    "cam1": "方向映射为推断；环视相对外参已验证；相对 base_link 的绝对链受雷视连接影响",
    "cam2": "方向映射为推断；环视相对外参已验证；相对 base_link 的绝对链受雷视连接影响",
    "cam3": "方向映射为推断；环视相对外参已验证；相对 base_link 的绝对链受雷视连接影响",
    "s36_left": "厂家双目参数；与 base_link 的连接沿用历史外参",
    "s36_right": "厂家双目参数；与 base_link 的连接沿用历史外参",
    "lidar_front_legacy": "历史外参；legacy 坐标输出",
    "lidar_front_native": "条件坐标配置；先核对驱动是否关闭安装变换",
    "lidar_rear_native": "后雷达到环视连接为候选值",
    "lidar_rear_legacy": "历史录制使用的坐标输出；勿与 native 同时当成独立雷达",
}


def _matrix4(value, name):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError("%s must be a finite 4x4 matrix" % name)
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("%s has an invalid homogeneous last row" % name)
    if not np.allclose(arr[:3, :3].T @ arr[:3, :3], np.eye(3), atol=2e-2):
        raise ValueError("%s rotation is not orthonormal" % name)
    return arr


def load_sensor_calibration(path):
    """Read package `frames` and normalize to T_label_from_frame matrices."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("标定文件顶层必须是字典")
    label_meta = data.get("label_frame", {}) or {}
    label = str(label_meta.get("name", "label_flu"))
    source_label = label
    raw_frames = data.get("frames")
    if raw_frames is None and isinstance(data.get("sensors"), dict):
        label = source_label = str(data.get("base_frame", "base_link"))
        raw_frames = {source_label: {"T_label_from_frame": np.eye(4)}}
        for name, sensor in data["sensors"].items():
            frame = sensor.get("frame_id", name)
            if frame in raw_frames:
                raise ValueError("传感器frame_id重复: " + frame)
            raw_frames[frame] = {"T_label_from_frame": sensor["T_base_sensor"]}
            if "T_sensor_base" in sensor:
                raw_frames[frame]["T_frame_from_label"] = sensor["T_sensor_base"]
    if (isinstance(raw_frames, dict) and source_label == "label_flu"
            and "label_flu" not in raw_frames and "base_link" in raw_frames):
        source_label = "base_link"
    # The delivery package also publishes all_pairwise_extrinsics.json instead
    # of absolute frame poses. Recover each T_label_from_sensor from its direct
    # sensor__to__label entry; this preserves the package's directed convention.
    if isinstance(raw_frames, list) and isinstance(data.get("pairs"), dict):
        if source_label not in raw_frames:
            source_label = next((str(n) for n in raw_frames if str(n).lower() in
                                 ("label_flu", "base_link")), str(raw_frames[0]))
        pair_data = data["pairs"]
        recovered = {source_label: np.eye(4)}
        for name in map(str, raw_frames):
            if name == source_label:
                continue
            direct = pair_data.get("%s__to__%s" % (name, source_label))
            if direct is not None:
                mat = direct.get("T_target_from_source") if isinstance(direct, dict) else direct
                recovered[name] = _matrix4(mat, "%s__to__%s" % (name, source_label))
                continue
            inverse = pair_data.get("%s__to__%s" % (source_label, name))
            if inverse is not None:
                mat = inverse.get("T_target_from_source") if isinstance(inverse, dict) else inverse
                recovered[name] = np.linalg.inv(_matrix4(
                    mat, "%s__to__%s" % (source_label, name)))
        raw_frames = {name: {"T_label_from_frame": T}
                      for name, T in recovered.items()}
        label = source_label
    if not isinstance(raw_frames, dict):
        raise ValueError("文件中没有可识别的 frames/pairs 外参")
    frames = {}
    for name, entry in raw_frames.items():
        if not isinstance(entry, dict):
            continue
        forward = entry.get("T_label_from_frame")
        inverse = entry.get("T_frame_from_label")
        if forward is not None:
            t_label_frame = _matrix4(forward, "%s.T_label_from_frame" % name)
        elif inverse is not None:
            t_label_frame = np.linalg.inv(_matrix4(
                inverse, "%s.T_frame_from_label" % name))
        else:
            continue
        if inverse is not None and forward is not None:
            t_frame_label = _matrix4(inverse, "%s.T_frame_from_label" % name)
            if not np.allclose(t_frame_label @ t_label_frame, np.eye(4), atol=2e-3):
                raise ValueError("%s 的正反外参不互逆，请检查输入文件" % name)
        frames[str(name)] = t_label_frame
    if source_label not in frames:
        frames[source_label] = np.eye(4)
    frames[source_label] = np.eye(4)
    # The delivery YAML calls the vehicle body frame `label_flu`; show and use
    # the ROS frame name `base_link` throughout this viewer.
    if source_label == "label_flu":
        if "base_link" in frames:
            raise ValueError("文件同时包含 label_flu 和 base_link，无法确定参考坐标系")
        frames["base_link"] = frames.pop("label_flu")
        label = "base_link"
    else:
        label = source_label
    if len(frames) < 2:
        raise ValueError("文件中没有可显示的传感器外参")
    return dict(frames=frames, label=label, metadata=data)


def relative_transform(frames_in_label, target, source):
    """Return T_target_from_source from sensor poses T_label_from_sensor."""
    return np.linalg.inv(frames_in_label[target]) @ frames_in_label[source]


def _rpy_degrees(R):
    # ZYX yaw-pitch-roll decomposition.
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-8:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


class SensorTfPanel(QWidget):
    """3D frame layout and directed pairwise transforms for sensor rigs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings("wuba", "analysis_ui")
        self.calibration = None
        self.base_calibration = None
        self.frame_names = []
        self._fit_limits = None
        self._plot_dialog = None
        self._build_ui()
        candidate = self.settings.value("sensor_tf/path", "")
        self.ed_path.setText(candidate)
        self.ed_ring_path.setText(self.settings.value("sensor_tf/ring_path", ""))
        if Path(candidate).is_file():
            self.load_file(candidate, show_error=False)

    def _build_ui(self):
        root = QVBoxLayout(self)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("固定 TF YAML:"))
        self.ed_path = QLineEdit()
        file_row.addWidget(self.ed_path, 1)
        browse = QPushButton("选择 YAML/JSON…")
        browse.clicked.connect(self._browse)
        file_row.addWidget(browse)
        reload_btn = QPushButton("加载")
        reload_btn.clicked.connect(lambda: self.load_file(self.ed_path.text().strip()))
        file_row.addWidget(reload_btn)
        root.addLayout(file_row)

        ring_row = QHBoxLayout()
        ring_row.addWidget(QLabel("环视外参 YAML:"))
        self.ed_ring_path = QLineEdit()
        ring_row.addWidget(self.ed_ring_path, 1)
        browse_ring = QPushButton("选择 YAML…")
        browse_ring.clicked.connect(self._browse_ring)
        ring_row.addWidget(browse_ring)
        load_ring = QPushButton("叠加")
        load_ring.clicked.connect(lambda: self.load_ring_extrinsics(
            self.ed_ring_path.text().strip()))
        ring_row.addWidget(load_ring)
        root.addLayout(ring_row)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("参考坐标系:"))
        self.ref_combo = QComboBox()
        self.ref_combo.currentTextChanged.connect(self._refresh)
        controls.addWidget(self.ref_combo)
        controls.addWidget(QLabel("显示传感器（可多选）:"))
        controls.addStretch(1)
        self.lbl_status = QLabel("等待加载外参文件")
        controls.addWidget(self.lbl_status)
        root.addLayout(controls)

        split = QSplitter(Qt.Horizontal)
        self.sensor_list = QListWidget()
        self.sensor_list.setMinimumWidth(230)
        self.sensor_list.itemChanged.connect(self._refresh)
        split.addWidget(self.sensor_list)

        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection="3d")
        self.canvas.mpl_connect("scroll_event", self._scroll_zoom)
        self.plot_widget = QWidget()
        plot_layout = QVBoxLayout(self.plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_actions = QHBoxLayout()
        zoom_in = QPushButton("放大 +")
        zoom_in.clicked.connect(lambda: self._zoom_plot(0.8))
        plot_actions.addWidget(zoom_in)
        zoom_out = QPushButton("缩小 −")
        zoom_out.clicked.connect(lambda: self._zoom_plot(1.25))
        plot_actions.addWidget(zoom_out)
        fit = QPushButton("适应全部")
        fit.clicked.connect(self._fit_plot)
        plot_actions.addWidget(fit)
        plot_actions.addStretch(1)
        self.btn_expand_plot = QPushButton("放大查看")
        self.btn_expand_plot.clicked.connect(self._toggle_plot_window)
        plot_actions.addWidget(self.btn_expand_plot)
        plot_layout.addLayout(plot_actions)
        plot_layout.addWidget(self.canvas, 1)
        self.canvas.setToolTip("滚轮缩放，左键拖动旋转")
        split.addWidget(self.plot_widget)
        self.plot_splitter = split
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([270, 900])
        root.addWidget(split, 1)

        detail = QGroupBox("位姿表与有向相对变换")
        detail_layout = QVBoxLayout(detail)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["传感器 / frame", "x (m)", "y (m)", "z (m)", "roll (°)", "pitch (°)", "yaw (°)"])
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(205)
        self.table.setColumnWidth(0, 250)
        for col in range(1, 6):
            self.table.setColumnWidth(col, 100)
        detail_layout.addWidget(self.table)

        pair_row = QHBoxLayout()
        pair_row.addWidget(QLabel("T_target_from_source:"))
        self.source_combo = QComboBox()
        self.target_combo = QComboBox()
        pair_row.addWidget(QLabel("source")); pair_row.addWidget(self.source_combo)
        pair_row.addWidget(QLabel("target")); pair_row.addWidget(self.target_combo)
        self.pair_summary = QLabel("选择 source 和 target 查看相对位姿")
        pair_row.addWidget(self.pair_summary, 1)
        detail_layout.addLayout(pair_row)
        self.matrix_text = QTextEdit()
        self.matrix_text.setReadOnly(True)
        self.matrix_text.setMaximumHeight(104)
        self.matrix_text.setFontFamily("Monospace")
        detail_layout.addWidget(self.matrix_text)
        self.source_combo.currentTextChanged.connect(self._refresh_pair)
        self.target_combo.currentTextChanged.connect(self._refresh_pair)
        root.addWidget(detail)

    def _scroll_zoom(self, event):
        if event.inaxes is self.ax:
            step = getattr(event, "step", 0)
            if step:
                self._zoom_plot(0.8 ** max(-10, min(10, step)))

    def _zoom_plot(self, factor):
        limits = [self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d()]
        new_limits = []
        for lo, hi in limits:
            half = abs(hi - lo) * factor / 2.0
            if not 1e-6 <= half <= 1e6:
                return
            center = (lo + hi) / 2.0
            new_limits.append((center - half, center + half))
        for setter, bounds in zip((self.ax.set_xlim3d, self.ax.set_ylim3d, self.ax.set_zlim3d), new_limits):
            setter(bounds)
        self.canvas.draw_idle()

    def _fit_plot(self):
        if self._fit_limits is not None:
            for setter, bounds in zip((self.ax.set_xlim3d, self.ax.set_ylim3d, self.ax.set_zlim3d), self._fit_limits):
                setter(bounds)
            self.canvas.draw_idle()

    def _toggle_plot_window(self):
        if self._plot_dialog is not None:
            self._plot_dialog.close()
            return
        self._splitter_sizes = self.plot_splitter.sizes()
        dialog = QDialog(self)
        dialog.setWindowTitle("传感器坐标轴")
        dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowMinMaxButtonsHint)
        layout = QVBoxLayout(dialog)
        layout.addWidget(self.plot_widget)
        self._plot_dialog = dialog
        self.btn_expand_plot.setText("返回主界面")
        dialog.finished.connect(self._restore_plot_widget)
        dialog.showMaximized()

    def _restore_plot_widget(self, *_):
        dialog = self._plot_dialog
        if dialog is None:
            return
        dialog.layout().removeWidget(self.plot_widget)
        self.plot_splitter.insertWidget(1, self.plot_widget)
        self.plot_splitter.setSizes(self._splitter_sizes)
        self.plot_widget.show()
        self.btn_expand_plot.setText("放大查看")
        self._plot_dialog = None
        dialog.deleteLater()

    def _browse(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "选择传感器标定文件", str(Path(self.ed_path.text()).parent),
            "标定文件 (*.yaml *.yml *.json);;所有文件 (*)")
        if name:
            self.ed_path.setText(name)
            self.load_file(name)

    def _browse_ring(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "选择环视外参文件", self.ed_ring_path.text(),
            "YAML (*.yaml *.yml);;所有文件 (*)")
        if name:
            self.ed_ring_path.setText(name)
            self.load_ring_extrinsics(name)

    def load_file(self, path, show_error=True):
        try:
            parsed = load_sensor_calibration(path)
            self.base_calibration = parsed
            self.ed_path.setText(str(path))
            self.settings.setValue("sensor_tf/path", str(path))
            self._apply_calibration(parsed)
            ring_path = self.ed_ring_path.text().strip()
            if ring_path and Path(ring_path).is_file() and not parsed["metadata"].get("robot_id"):
                self.load_ring_extrinsics(ring_path, show_error=False)
        except Exception as exc:
            self.calibration = None
            self.base_calibration = None
            self.lbl_status.setText("加载失败")
            if show_error:
                QMessageBox.warning(self, "读取外参", "%s\n\n%s" % (path, exc))

    def _apply_calibration(self, parsed):
        self.calibration = parsed
        self.frame_names = list(parsed["frames"])
        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        self.ref_combo.addItems(self.frame_names)
        self.ref_combo.setCurrentText(parsed["label"])
        self.ref_combo.blockSignals(False)
        self.sensor_list.blockSignals(True)
        self.sensor_list.clear()
        for frame in self.frame_names:
            if frame == parsed["label"]:
                continue
            display = "%s  ·  %s" % (SENSOR_LABELS.get(frame, frame), frame)
            item = QListWidgetItem(display)
            item.setData(Qt.UserRole, frame)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            visible = bool(parsed["metadata"].get("robot_id")) or frame in DEFAULT_VISIBLE
            item.setCheckState(Qt.Checked if visible else Qt.Unchecked)
            item.setToolTip(FRAME_STATUS.get(frame, "来自所选标定文件"))
            self.sensor_list.addItem(item)
        self.sensor_list.blockSignals(False)
        self.source_combo.blockSignals(True)
        self.target_combo.blockSignals(True)
        self.source_combo.clear(); self.target_combo.clear()
        self.source_combo.addItems(self.frame_names)
        self.target_combo.addItems(self.frame_names)
        self.source_combo.setCurrentText(
            "lidar_rear_native" if "lidar_rear_native" in self.frame_names
            else self.frame_names[0])
        self.target_combo.setCurrentText(
            "cam1" if "cam1" in self.frame_names else parsed["label"])
        self.source_combo.blockSignals(False)
        self.target_combo.blockSignals(False)
        meta = parsed["metadata"]
        status = str(meta.get("status", "外参已加载")).replace("\n", " ")
        if "PARTIAL_ACCEPTANCE" in status:
            status_short = "部分验收：环视相对外参已验证；雷达到环视/完整链仍待确认"
        else:
            status_short = status
        self.lbl_status.setText("%d 个 frame · %s" % (len(self.frame_names), status_short))
        self.lbl_status.setToolTip(status)
        self._refresh()

    def load_ring_extrinsics(self, path, show_error=True):
        try:
            ring = load_sensor_calibration(path)
            if ring["label"] != "cam0":
                raise ValueError("环视外参必须以 cam0 为参考坐标系")
            if not all("cam%d" % camera in ring["frames"] for camera in range(4)):
                raise ValueError("环视外参必须包含 cam0–cam3 四个坐标系")
            if self.base_calibration is None:
                self.ed_ring_path.setText(str(path))
                self.settings.setValue("sensor_tf/ring_path", str(path))
                self.lbl_status.setText("已接收环视外参，等待固定 TF")
                return
            if "cam0" not in self.base_calibration["frames"]:
                raise ValueError("环视外参和固定 TF 文件都必须包含 cam0")
            frames = dict(self.base_calibration["frames"])
            label_from_cam0 = frames["cam0"]
            for camera in range(4):
                name = "cam%d" % camera
                if name in ring["frames"]:
                    frames[name] = label_from_cam0 @ ring["frames"][name]
            metadata = dict(self.base_calibration["metadata"])
            metadata["status"] = "固定 TF + 环视相对外参（cam0 锚定）"
            combined = dict(frames=frames,
                            label=self.base_calibration["label"],
                            metadata=metadata)
            self.ed_ring_path.setText(str(path))
            self.settings.setValue("sensor_tf/ring_path", str(path))
            self._apply_calibration(combined)
        except Exception as exc:
            if show_error:
                QMessageBox.warning(self, "叠加环视外参", "%s\n\n%s" % (path, exc))

    def _selected(self):
        if self.calibration is None:
            return []
        return [self.sensor_list.item(i).data(Qt.UserRole)
                for i in range(self.sensor_list.count())
                if self.sensor_list.item(i).checkState() == Qt.Checked]

    def _poses_in_reference(self):
        frames = self.calibration["frames"]
        ref = self.ref_combo.currentText()
        t_label_ref = frames[ref]
        t_ref_label = np.linalg.inv(t_label_ref)
        return {name: t_ref_label @ t_label_sensor
                for name, t_label_sensor in frames.items()}

    def _refresh(self, *_):
        if self.calibration is None:
            return
        frames_ref = self._poses_in_reference()
        selected = self._selected()
        self.table.setRowCount(len(selected))
        for row, name in enumerate(selected):
            T = frames_ref[name]
            values = ["%s (%s)" % (SENSOR_LABELS.get(name, name), name),
                      *("%.4f" % float(x) for x in T[:3, 3]),
                      *("%.2f" % float(x) for x in _rpy_degrees(T[:3, :3]))]
            for col, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if col == 0:
                    cell.setToolTip("%s\n%s" % (name, FRAME_STATUS.get(name, "")))
                self.table.setItem(row, col, cell)
        self._draw(frames_ref, selected)
        self._refresh_pair()

    def _draw(self, poses, selected):
        self.ax.clear()
        reference = self.ref_combo.currentText()
        self.ax.set_title("传感器坐标轴（相对 %s）" % reference)
        self.ax.set_xlabel("X / m"); self.ax.set_ylabel("Y / m"); self.ax.set_zlabel("Z / m")
        origins = np.array([poses[name][:3, 3] for name in selected], float)
        extent = float(np.max(np.linalg.norm(origins, axis=1))) if len(origins) else 0.0
        axis_len = max(0.12, min(0.35, extent * 0.12))
        colors = ("#e74c3c", "#2ecc71", "#3498db")
        # Draw the selected reference frame's axes at the origin as well as
        # the individual sensor axes below.
        self.ax.scatter([0], [0], [0], color="black", s=28, marker="o")
        self.ax.text(0, 0, 0, "  %s" % reference, fontsize=8)
        for axis, color, axis_name in zip(range(3), colors, ("X", "Y", "Z")):
            direction = np.eye(3)[:, axis]
            length = axis_len * 1.35
            self.ax.quiver(0, 0, 0, direction[0], direction[1], direction[2],
                           length=length, normalize=True, color=color,
                           linewidth=2.5, arrow_length_ratio=0.2)
            end = direction * length
            self.ax.text(end[0], end[1], end[2], axis_name,
                         color=color, fontsize=8, fontweight="bold")
        for name in selected:
            if name == reference:
                continue
            T = poses[name]
            p, R = T[:3, 3], T[:3, :3]
            self.ax.scatter([p[0]], [p[1]], [p[2]], color="#222222", s=14)
            self.ax.text(p[0], p[1], p[2], "  %s" % name, fontsize=8)
            for axis in range(3):
                d = R[:, axis]
                self.ax.quiver(p[0], p[1], p[2], d[0], d[1], d[2],
                               length=axis_len, normalize=True, color=colors[axis],
                               linewidth=1.5, arrow_length_ratio=0.18)
        all_pts = np.vstack((np.zeros((1, 3)), origins)) if len(origins) else np.zeros((1, 3))
        lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
        center = (lo + hi) / 2.0
        radius = max(0.45, float((hi - lo).max()) * 0.62 + axis_len)
        self.ax.set_xlim(center[0] - radius, center[0] + radius)
        self.ax.set_ylim(center[1] - radius, center[1] + radius)
        self.ax.set_zlim(center[2] - radius, center[2] + radius)
        self._fit_limits = (self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d())
        try:
            self.ax.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass
        self.canvas.draw_idle()

    def _refresh_pair(self, *_):
        if self.calibration is None:
            return
        source, target = self.source_combo.currentText(), self.target_combo.currentText()
        if not source or not target:
            return
        T = relative_transform(self.calibration["frames"], target, source)
        p = T[:3, 3]
        rpy = _rpy_degrees(T[:3, :3])
        self.pair_summary.setText(
            "平移 %.4f, %.4f, %.4f m · RPY %.2f°, %.2f°, %.2f°" %
            (*p, *rpy))
        self.matrix_text.setPlainText("T_%s_from_%s =\n%s" % (
            target, source, np.array2string(T, precision=8, suppress_small=True)))

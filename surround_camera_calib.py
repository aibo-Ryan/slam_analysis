#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-click four-camera extrinsic calibration; intrinsics belong to Tab7."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PyQt5.QtCore import QSettings, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QTextEdit, QVBoxLayout, QWidget,
)

from intrinsic_calib.camera_intrinsics import BoardSpec
from ring_calibration import CalibrationCancelled, PAIRS, RingCalibration, RingCalibrationConfig

CAMERAS = tuple((i, '/cam%d/image/compressed' % i) for i in range(4))
# Names are hints for importing the existing delivery dataset, never solver keys.
RIG_CAPTURE_PAIRS = (
    ('right-back-26-10-20', 0, 1), ('back-left-26-10-20', 1, 2),
    ('left-front-26-10-20', 2, 3), ('front-right', 3, 0),
)
PAIR_LABELS = ('右—后', '后—左', '左—前', '前—右')


class RingCalibrationWorker(QThread):
    sig_log = pyqtSignal(str)
    sig_progress = pyqtSignal(int, str)
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)
    sig_cancelled = pyqtSignal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            pipeline = RingCalibration(self.config, self.sig_log.emit,
                                       self.sig_progress.emit, self.cancel_event.is_set)
            self.sig_done.emit(pipeline.run())
        except CalibrationCancelled:
            self.sig_cancelled.emit()
        except Exception:
            self.sig_fail.emit(traceback.format_exc())


class SurroundCameraPanel(QWidget):
    sig_calibration_saved = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('wuba', 'analysis_ui')
        self.worker = None
        self.preview_entries = []
        self.topic_edits = {}
        self.bag_edits = []
        self._build_ui()
        self._restore()

    def _build_ui(self):
        root = QVBoxLayout(self)
        self.inputs = QGroupBox('环视相机外参标定')
        grid = QGridLayout(self.inputs)
        batch = QPushButton('选择数据集 bag…')
        batch.clicked.connect(self._pick_bags)
        grid.addWidget(batch, 0, 2)
        for index, ((a, b), label) in enumerate(zip(PAIRS, PAIR_LABELS)):
            row = index + 1
            grid.addWidget(QLabel('%s · cam%d → cam%d' % (label, a, b)), row, 0)
            edit = QLineEdit()
            self.bag_edits.append(edit)
            grid.addWidget(edit, row, 1)
            browse = QPushButton('选择 bag…')
            browse.clicked.connect(lambda checked=False, index=index: self._pick_pair(index))
            grid.addWidget(browse, row, 2)
        topics = QHBoxLayout()
        for i, topic in CAMERAS:
            topics.addWidget(QLabel('cam%d' % i))
            edit = QLineEdit(topic)
            self.topic_edits[i] = edit
            topics.addWidget(edit)
        grid.addLayout(topics, 5, 0, 1, 3)

        board_row = QHBoxLayout()
        board_row.addWidget(QLabel('棋盘内角点 列×行:'))
        self.spin_cols, self.spin_rows = QSpinBox(), QSpinBox()
        for spin, default in ((self.spin_cols, 11), (self.spin_rows, 8)):
            spin.setRange(2, 50)
            spin.setValue(default)
            board_row.addWidget(spin)
        board_row.addWidget(QLabel('格子尺寸:'))
        self.spin_square = QDoubleSpinBox()
        self.spin_square.setRange(.1, 1000)
        self.spin_square.setValue(40)
        self.spin_square.setSuffix(' mm')
        board_row.addWidget(self.spin_square)
        board_row.addStretch()
        grid.addLayout(board_row, 6, 0, 1, 3)

        sampling = QHBoxLayout()
        sampling.addWidget(QLabel('采样间隔:'))
        self.spin_interval = QDoubleSpinBox()
        self.spin_interval.setRange(.1, 60)
        self.spin_interval.setValue(2)
        self.spin_interval.setSuffix(' s')
        sampling.addWidget(self.spin_interval)
        sampling.addWidget(QLabel('最大同步时间差:'))
        self.spin_tolerance = QDoubleSpinBox()
        self.spin_tolerance.setRange(.01, 100)
        self.spin_tolerance.setDecimals(2)
        self.spin_tolerance.setValue(5)
        self.spin_tolerance.setSuffix(' ms')
        sampling.addWidget(self.spin_tolerance)
        self.force_cache = QCheckBox('重新处理图像')
        sampling.addWidget(self.force_cache)
        sampling.addStretch()
        grid.addLayout(sampling, 7, 0, 1, 3)

        self.ed_intrinsics_dir = QLineEdit()
        self.ed_output = QLineEdit()
        self.ed_result_path = QLineEdit()
        for row, label, edit, callback in (
                (8, 'Tab7 相机内参目录:', self.ed_intrinsics_dir, self._pick_intrinsics),
                (9, '图像缓存目录:', self.ed_output, self._pick_output),
                (10, '外参输出 YAML:', self.ed_result_path, self._pick_result_path)):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            button = QPushButton('选择…')
            button.clicked.connect(callback)
            grid.addWidget(button, row, 2)
        root.addWidget(self.inputs)

        actions = QHBoxLayout()
        self.btn_start = QPushButton('开始标定')
        self.btn_start.clicked.connect(self._start)
        actions.addWidget(self.btn_start)
        self.btn_cancel = QPushButton('取消')
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        actions.addWidget(self.btn_cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        actions.addWidget(self.progress, 1)
        root.addLayout(actions)
        self.status = QLabel('等待开始')
        root.addWidget(self.status)

        self.rig_table = QTableWidget(0, 8)
        self.rig_table.setHorizontalHeaderLabels([
            '相机组', '同步采样', '有效共视', '训练', '验证',
            '训练 RMS (px)', '验证 RMS (px)', '验证 P95 (px)'])
        self.rig_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.rig_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.rig_table.horizontalHeader().setStretchLastSection(True)
        self.rig_table.setMaximumHeight(165)
        root.addWidget(self.rig_table)
        preview_row = QHBoxLayout()
        self.preview_combo = QComboBox()
        preview_row.addWidget(self.preview_combo, 1)
        self.btn_preview = QPushButton('查看重投影图')
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self._show_preview)
        preview_row.addWidget(self.btn_preview)
        root.addLayout(preview_row)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        root.addWidget(self.console, 1)

    def _restore(self):
        self.ed_output.setText(self.settings.value('surround/output', str(Path.home() / 'surround_camera_images')))
        self.ed_intrinsics_dir.setText(self.settings.value('surround/intrinsics_dir', ''))
        self.ed_result_path.setText(self.settings.value('surround/result_path', ''))
        for name, spin, default in (
                ('interval', self.spin_interval, 2), ('tolerance_ms', self.spin_tolerance, 5),
                ('board_cols', self.spin_cols, 11), ('board_rows', self.spin_rows, 8),
                ('square_mm', self.spin_square, 40)):
            value = float(self.settings.value('surround/' + name, default))
            spin.setValue(int(value) if isinstance(spin, QSpinBox) else value)
        for i, _ in CAMERAS:
            self.topic_edits[i].setText(self.settings.value('surround/topic_cam%d' % i, CAMERAS[i][1]))
        self._set_bags(self.settings.value('surround/bags', [], type=list))
        for i, edit in enumerate(self.bag_edits):
            saved = self.settings.value('surround/pair%d_bag' % i, '')
            if saved:
                edit.setText(saved)

    def _set_bags(self, paths):
        selected = [Path(p) for p in paths if p]
        if len(selected) == 1 and selected[0].stem in {row[0] for row in RIG_CAPTURE_PAIRS}:
            siblings = [selected[0].parent / (stem + '.bag') for stem, _, _ in RIG_CAPTURE_PAIRS]
            selected = [p for p in siblings if p.is_file()]
        by_stem = {p.stem: str(p) for p in selected}
        for i, (stem, _, _) in enumerate(RIG_CAPTURE_PAIRS):
            self.bag_edits[i].setText(by_stem.get(stem, ''))

    def _remember_bags(self):
        paths = [edit.text().strip() for edit in self.bag_edits]
        self.settings.setValue('surround/bags', paths)
        for i, path in enumerate(paths):
            self.settings.setValue('surround/pair%d_bag' % i, path)

    def _pick_bags(self):
        start = next((e.text() for e in self.bag_edits if e.text()), str(Path.home()))
        paths, _ = QFileDialog.getOpenFileNames(self, '选择环视标定数据集', start, 'ROS bag (*.bag)')
        if paths:
            unknown = [p for p in paths if Path(p).stem not in {row[0] for row in RIG_CAPTURE_PAIRS}]
            if len(unknown) < len(paths):
                self._set_bags(paths)
                self._remember_bags()
            if unknown:
                QMessageBox.information(self, '绑定相机组', '其他文件名的 bag 请通过对应相机组右侧的“选择 bag”绑定。')

    def _pick_pair(self, index):
        edit = self.bag_edits[index]
        path, _ = QFileDialog.getOpenFileName(self, '选择 %s 共视 bag' % PAIR_LABELS[index], edit.text(), 'ROS bag (*.bag)')
        if path:
            edit.setText(path)
            self._remember_bags()

    def _pick_intrinsics(self):
        path = QFileDialog.getExistingDirectory(self, '选择 cam0–cam3 内参目录', self.ed_intrinsics_dir.text())
        if path:
            self.ed_intrinsics_dir.setText(path)

    def _pick_output(self):
        path = QFileDialog.getExistingDirectory(self, '选择缓存目录', self.ed_output.text())
        if path:
            self.ed_output.setText(path)

    def _pick_result_path(self):
        start = self.ed_result_path.text() or str(Path(self.ed_output.text()) / 'surround_extrinsics.yaml')
        path, _ = QFileDialog.getSaveFileName(self, '保存环视外参', start, 'YAML (*.yaml *.yml)')
        if path:
            self.ed_result_path.setText(path)

    def _make_config(self):
        if not self.ed_output.text().strip():
            raise ValueError('请选择图像缓存目录')
        if not self.ed_result_path.text().strip():
            self.ed_result_path.setText(str(Path(self.ed_output.text().strip()) / 'surround_extrinsics.yaml'))
        return RingCalibrationConfig(
            captures=[dict(source=a, target=b, bag=edit.text().strip())
                      for (a, b), edit in zip(PAIRS, self.bag_edits)],
            topics=tuple(self.topic_edits[i].text().strip() for i in range(4)),
            intrinsics_dir=self.ed_intrinsics_dir.text().strip(), cache_dir=self.ed_output.text().strip(),
            output_path=self.ed_result_path.text().strip(), interval=self.spin_interval.value(),
            tolerance_ms=self.spin_tolerance.value(), force=self.force_cache.isChecked(),
            board=BoardSpec(cols=self.spin_cols.value(), rows=self.spin_rows.value(), square_mm=self.spin_square.value()))

    def _start(self):
        if self.worker is not None:
            return
        try:
            config = self._make_config()
            for capture in config.captures:
                if not Path(capture['bag']).is_file():
                    raise ValueError('请选择 cam%d→cam%d 的 bag' % (capture['source'], capture['target']))
            if not Path(config.intrinsics_dir).is_dir():
                raise ValueError('请选择包含四路相机内参的目录')
        except ValueError as exc:
            QMessageBox.warning(self, '环视外参标定', str(exc))
            return
        self._remember_bags()
        for key, value in dict(output=config.cache_dir, intrinsics_dir=config.intrinsics_dir,
                               result_path=config.output_path, interval=config.interval,
                               tolerance_ms=config.tolerance_ms, board_cols=config.board.cols,
                               board_rows=config.board.rows, square_mm=config.board.square_mm).items():
            self.settings.setValue('surround/' + key, value)
        for i, topic in enumerate(config.topics):
            self.settings.setValue('surround/topic_cam%d' % i, topic)
        self.inputs.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)
        self.status.setText('开始标定')
        self.console.clear()
        self.rig_table.setRowCount(0)
        self.preview_entries = []
        self.preview_combo.clear()
        self.btn_preview.setEnabled(False)
        self.worker = RingCalibrationWorker(config, self)
        self.worker.sig_log.connect(self.console.append)
        self.worker.sig_progress.connect(self._progress)
        self.worker.sig_done.connect(self._done)
        self.worker.sig_fail.connect(self._failed)
        self.worker.sig_cancelled.connect(lambda: self.status.setText('已取消'))
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _progress(self, value, text):
        self.progress.setValue(max(value, self.progress.value()))
        self.status.setText(text)

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.status.setText('正在取消…')

    def _done(self, result):
        self.rig_table.setRowCount(4)
        for row, entry in enumerate(result['summaries']):
            validation = entry['validation']
            values = [PAIR_LABELS[row], str(entry['paired_images']), str(entry['detected_board_poses']),
                      str(entry['training_frames']), str(validation['frames']),
                      '%.3f' % entry['training_rmse_px'], '%.3f' % validation['rmse_px'], '%.3f' % validation['p95_px']]
            for col, value in enumerate(values):
                self.rig_table.setItem(row, col, QTableWidgetItem(value))
        self.preview_entries = result['previews']
        self.preview_combo.addItems(['cam%d→cam%d · 验证 %d · %.3f px' %
                                    (p['source'], p['target'], p['frame'], p['rmse_px']) for p in self.preview_entries])
        self.btn_preview.setEnabled(bool(self.preview_entries))
        self.status.setText('标定完成，已保存')
        self.console.append('外参输出：' + result['output_path'])
        self.sig_calibration_saved.emit(result['output_path'])

    def _failed(self, message):
        self.status.setText('标定失败')
        self.console.append(message)

    def _finished(self):
        self.inputs.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = None

    def _show_preview(self):
        index = self.preview_combo.currentIndex()
        if index < 0:
            return
        pixmap = QPixmap(self.preview_entries[index]['path'])
        if pixmap.isNull():
            QMessageBox.warning(self, '重投影图', '校验图不存在，请重新标定。')
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self.preview_combo.currentText())
        layout = QVBoxLayout(dialog)
        scroll = QScrollArea()
        label = QLabel()
        label.setPixmap(pixmap.scaledToWidth(min(1200, pixmap.width()), Qt.SmoothTransformation))
        scroll.setWidget(label)
        layout.addWidget(scroll)
        dialog.resize(min(1250, pixmap.width() + 40), 800)
        dialog.exec_()

    def shutdown(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()

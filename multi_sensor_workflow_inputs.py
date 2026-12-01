"""Input dialogs for the joint calibration workbench."""
import json
import math
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QProcess, Qt
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFormLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout)

from multi_sensor.workflow import schema


CAPTURE_BINDINGS = {'surround': ('camera', 'camera'), 'target': ('lidar', 'camera'), 'dynamic': ()}


def unique_name(text, used, fallback):
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_.-') or fallback
    value = stem
    index = 2
    while value in used:
        value = f'{stem}_{index}'
        index += 1
    return value


def numeric_list(text, label, size=None):
    text = text.strip()
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1].strip()
    try:
        parts = text.split(',') if ',' in text else text.split()
        values = [float(part) for part in parts]
    except ValueError:
        values = []
    if not values or (size is not None and len(values) != size) or not all(map(math.isfinite, values)):
        expected = f'{size} 个有限数字' if size is not None else '至少一个有限数字'
        raise ValueError(f'{label}需填写{expected}，用英文逗号或空格分隔。')
    return values


class BodyRoiDialog(QDialog):
    def __init__(self, parent, lidar):
        super().__init__(parent)
        self.setWindowTitle(f'机身初始 ROI · {lidar}' if lidar else '机身初始 ROI')
        layout = QVBoxLayout(self)
        note = QLabel('机身 X 向前，Y 向左，Z 向上。初始框左右各 2 米，高度 −1 到 2 米。请按该 bag 的实际点云坐标填写机身轴和原点。')
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        self.side = QComboBox()
        self.side.addItems(['机身前方', '机身后方'])
        form.addRow('靶标所在方向', self.side)
        self.distance = QDoubleSpinBox()
        self.distance.setRange(.01, 1000.)
        self.distance.setValue(3.)
        form.addRow('纵向距离 (m)', self.distance)
        self.forward = QComboBox()
        self.up = QComboBox()
        for label, control in [('机身前向在点云中', self.forward), ('机身上向在点云中', self.up)]:
            control.addItems(['请选择', '+X', '−X', '+Y', '−Y', '+Z', '−Z'])
            form.addRow(label, control)
        self.origin = QLineEdit()
        self.origin.setPlaceholderText('原点重合时填 0, 0, 0')
        form.addRow('机身原点的点云 XYZ (m)', self.origin)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet('color: #b42318;')
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('填入 ROI')
        buttons.button(QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        forward, up = self.forward.currentText(), self.up.currentText()
        if self.forward.currentIndex() == 0 or self.up.currentIndex() == 0 or forward[-1] == up[-1]:
            self.error.setText('请选择分属不同轴的机身前向和上向。')
            return
        try:
            origin = numeric_list(self.origin.text(), '机身原点 XYZ', 3)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        axes = dict(zip('XYZ', np.eye(3)))
        x = axes[forward[-1]] * (1 if forward[0] == '+' else -1)
        z = axes[up[-1]] * (1 if up[0] == '+' else -1)
        input_from_body = np.column_stack((x, np.cross(z, x), z))
        d = self.distance.value()
        length = (0, d) if self.side.currentIndex() == 0 else (-d, 0)
        corners = np.asarray(list(product(length, (-2, 2), (-1, 2))))
        corners = corners @ input_from_body.T + origin
        self.bounds = corners.min(axis=0), corners.max(axis=0)
        super().accept()


class TargetOptionsDialog(QDialog):
    def __init__(self, parent, record_id, values, lidar='', group_size=0, missing_count=0):
        super().__init__(parent)
        self.setObjectName('workflow_target_options')
        self.setWindowTitle(f'雷视靶标参数 · {record_id}')
        self.resize(690, 465)
        self.values = values
        self.lidar = lidar
        layout = QVBoxLayout(self)
        note = QLabel('数值可用英文逗号或空格分隔。取样比例按 bag 的记录时间计算，0 对应开头，1 对应结尾。请选择靶标静止时段。')
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        layout.addLayout(form)
        bounds = values.get('roi') or {}
        self.fractions = self._field(form, '取样比例', 'fractions', values.get('fractions', [.2, .5, .8]), '0.2, 0.5, 0.8')
        self.minimum = self._field(form, '点云 ROI 下界 XYZ (m)', 'roi_min',
                                   bounds.get('min') if isinstance(bounds, dict) else None, '例如 -1, -1, 2')
        self.maximum = self._field(form, '点云 ROI 上界 XYZ (m)', 'roi_max',
                                   bounds.get('max') if isinstance(bounds, dict) else None, '例如 1, 1, 4')
        preset = QPushButton('从机身范围生成初始 ROI…')
        preset.setObjectName('workflow_target_body_roi')
        preset.clicked.connect(self.fill_body_roi)
        form.addRow('', preset)
        geometry = QLabel('ROI 上下界均必填。使用 bag 里这路点云的实际 XYZ，单位米。下界要逐轴小于上界。')
        geometry.setWordWrap(True)
        layout.addWidget(geometry)
        self.apply_scope = QComboBox()
        self.apply_scope.setObjectName('workflow_target_apply_scope')
        self.apply_scope.addItem('仅当前记录', 'current')
        if group_size:
            if missing_count:
                self.apply_scope.addItem(f'当前记录和同组缺有效 ROI 的 {missing_count} 条记录', 'missing')
            self.apply_scope.addItem(f'同组全部 {group_size+1} 条记录（覆盖 ROI 和取样比例）', 'group')
            form.addRow('应用 ROI 和取样比例到', self.apply_scope)
        rotation_note = QLabel('工作台可从图像和点云的板面估计粗略朝向。同一雷视组合的各次录制应包含不同的靶板朝向。')
        rotation_note.setWordWrap(True)
        layout.addWidget(rotation_note)
        self.auto_orientation = QCheckBox('旧记录改用 ROI 和板面自动估计')
        self.auto_orientation.setVisible(values.get('rotation_hint_camera_lidar') is not None)
        layout.addWidget(self.auto_orientation)
        self.error = QLabel()
        self.error.setObjectName('workflow_target_error')
        self.error.setWordWrap(True)
        self.error.setStyleSheet('color: #b42318;')
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('应用')
        buttons.button(QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def fill_body_roi(self):
        dialog = BodyRoiDialog(self, self.lidar)
        if dialog.exec_():
            for edit, xyz in zip((self.minimum, self.maximum), dialog.bounds):
                edit.setText(', '.join(f'{value:.9g}' for value in xyz))
        dialog.deleteLater()

    @staticmethod
    def _field(form, label, name, value, example):
        edit = QLineEdit()
        edit.setObjectName('workflow_target_' + name)
        edit.setPlaceholderText(example)
        if value is not None:
            edit.setText(', '.join(map(str, value)) if isinstance(value, list) else str(value))
        form.addRow(label, edit)
        return edit

    def accept(self):
        try:
            fractions = numeric_list(self.fractions.text(), '取样比例')
            if any(value < 0 or value > 1 for value in fractions):
                raise ValueError('取样比例须在 0 到 1 之间。')
            roi = dict(min=numeric_list(self.minimum.text(), 'ROI 下界', 3),
                       max=numeric_list(self.maximum.text(), 'ROI 上界', 3))
            if not schema._roi(roi):
                raise ValueError('ROI 下界须在每个轴上都小于上界。')
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.values = dict(self.values, fractions=fractions, roi=roi)
        if self.auto_orientation.isChecked():
            self.values.pop('rotation_hint_camera_lidar', None)
            self.values.pop('camera_origin_hint_input_m', None)
        super().accept()


class BatchCaptureDialog(QDialog):
    def __init__(self, parent, count, sensor_names, role, bindings):
        super().__init__(parent)
        self.setObjectName('workflow_batch_capture')
        self.setWindowTitle(f'批量添加 {count} 个 bag')
        self.sensor_names = sensor_names
        layout = QVBoxLayout(self)
        hint = QLabel('可以给这批 bag 统一绑定传感器，也可以留空，稍后逐行选择。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = QFormLayout()
        layout.addLayout(form)
        self.role = QComboBox()
        self.role.addItems(list(CAPTURE_BINDINGS))
        self.role.setCurrentText(role)
        self.a = QComboBox()
        self.b = QComboBox()
        form.addRow('采集用途', self.role)
        form.addRow('传感器 A', self.a)
        form.addRow('传感器 B', self.b)
        self.role.currentTextChanged.connect(self._update_bindings)
        self._update_bindings(role)
        self.a.setCurrentText(bindings[0])
        self.b.setCurrentText(bindings[1])
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText('添加')
        buttons.button(QDialogButtonBox.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _update_bindings(self, role):
        kinds = CAPTURE_BINDINGS[role]
        for index, combo in enumerate((self.a, self.b)):
            current = combo.currentText()
            combo.clear()
            combo.addItem('')
            if kinds:
                combo.addItems(self.sensor_names(kinds[index]))
                combo.setCurrentIndex(max(0, combo.findText(current)))
            combo.setEnabled(bool(kinds))

    def selection(self):
        return self.role.currentText(), self.a.currentText(), self.b.currentText()


class BagTopicsDialog(QDialog):
    def __init__(self, parent, bag_path, working_dir, registered, has_current, *, single_topic=False):
        super().__init__(parent)
        self.setObjectName('workflow_bag_topics')
        self.setWindowTitle(f'从 bag 读取话题 · {Path(bag_path).name}')
        self.resize(960, 470)
        self.records = []
        self.action = None
        self.has_current = has_current
        self.single_topic = single_topic
        self.registered = registered
        self.closing = False
        layout = QVBoxLayout(self)
        self.status = QLabel('正在读取 bag 索引和各话题的前 3 条消息…')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setObjectName('workflow_bag_topic_table')
        self.table.setHorizontalHeaderLabels(['话题', '消息类型', '消息 frame_id', '消息数', '已登记为'])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection if single_topic else QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for column, width in [(1, 220), (2, 155), (3, 75), (4, 130)]:
            self.table.setColumnWidth(column, width)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText('取消')
        self.fill_button = buttons.addButton('填入当前行', QDialogButtonBox.ActionRole)
        self.add_button = buttons.addButton('添加所选', QDialogButtonBox.ActionRole)
        self.fill_button.clicked.connect(lambda: self._choose('fill'))
        self.add_button.clicked.connect(lambda: self._choose('add'))
        self.fill_button.setVisible(has_current)
        self.add_button.setVisible(not single_topic)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._update_buttons()

        self.reader = QProcess(self)
        self.reader.setWorkingDirectory(str(working_dir))
        self.reader.finished.connect(self._loaded)
        self.reader.errorOccurred.connect(self._reader_error)
        self.reader.start(sys.executable, ['-B', '-m', 'multi_sensor.bag_audit', str(bag_path)])

    def selected_records(self):
        return [self.records[index.row()] for index in self.table.selectionModel().selectedRows()]

    def _update_buttons(self):
        count = len(self.table.selectionModel().selectedRows())
        self.fill_button.setEnabled(self.has_current and count == 1)
        self.add_button.setEnabled(count > 0)

    def _choose(self, action):
        self.action = action
        self.accept()

    def _reader_error(self, error):
        if error == QProcess.FailedToStart and not self.closing:
            self.status.setText('无法启动 bag 读取程序。' + self.reader.errorString())

    def _loaded(self, code, exit_status):
        if self.closing:
            return
        if code != 0 or exit_status != QProcess.NormalExit:
            error = bytes(self.reader.readAllStandardError()).decode('utf-8', errors='replace').strip()
            self.status.setText('读取 bag 失败。' + (error or self.reader.errorString()))
            return
        try:
            self.records = json.loads(bytes(self.reader.readAllStandardOutput()))
        except (ValueError, UnicodeError) as exc:
            self.status.setText('无法读取话题列表。' + str(exc))
            return
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            frames = ', '.join(frame or '（空）' for frame in record['frame_ids'])
            cells = [record['topic'], record['message_type'], frames or '（空）',
                     record['message_count'], self.registered.get(record['topic'], '')]
            for column, value in enumerate(cells):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                self.table.setItem(row, column, item)
        if self.records and self.single_topic:
            self.status.setText('选择当前安装位的话题。表中显示该话题前 3 条消息的 frame_id。')
        elif self.records:
            self.status.setText('可多选。消息 frame_id 来自各话题的前 3 条消息。输出 frame 重名或为空时按话题生成。雷达输入坐标按驱动实际输出填写。')
        else:
            self.status.setText('此 bag 没有可用于标定的图像、PointCloud2 或 IMU 话题。')

    def done(self, result):
        self.closing = True
        if self.reader.state() != QProcess.NotRunning:
            self.reader.kill()
            self.reader.waitForFinished(1000)
        super().done(result)

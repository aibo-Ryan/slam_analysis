#!/usr/bin/env python3
"""One input page and an asynchronous CLI boundary for calibration workflows."""
import codecs
import copy
import json
import os
import signal
import sys
from collections import Counter
from pathlib import Path

import yaml
from PyQt5.QtCore import QProcess, QSettings, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QFont
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox,
    QDialog, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QInputDialog, QMessageBox, QLabel, QLineEdit, QListWidget, QPlainTextEdit, QPushButton,
    QScrollArea, QSpinBox, QSplitter, QStackedWidget, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
    QWidget)

from multi_sensor.workflow import schema
from multi_sensor_workflow_inputs import (BagTopicsDialog, BatchCaptureDialog, CAPTURE_BINDINGS,
    TargetOptionsDialog, unique_name)

HERE = Path(__file__).resolve().parent
SENSOR_FIELDS = ('enabled', 'kind', 'topic', 'frame_id', 'input_coordinates', 'intrinsics_path')
DATA_FIELDS = ('id', 'bag', 'cameras', 'lidar', 'camera')
STAGE_LABELS = dict(inputs='输入检查', spatial='空间标定', dynamic='动态时间验证', imu='IMU外参', verify='一致性验证', export='交付导出')
STATUS_LABELS = dict(pending='等待', running='运行中', completed='完成', cached='已核验缓存', failed='失败', cancelled='已取消', skipped='跳过')
BAG_FILTER = 'ROS1 bag (*.bag)'
CHECK_SCOPE = '输入检查核对项目配置、文件、话题和消息类型。靶板识别、地面拟合和运动数据质量在运行标定时验证。'


def dump(value):
    return yaml.safe_dump(value, allow_unicode=True, sort_keys=False)


def inline_yaml(value):
    text = yaml.safe_dump(value, allow_unicode=True, default_flow_style=True).strip()
    return text[:-4].strip() if text.endswith('\n...') else text


def new_workbench_project(robot_id='new_rig'):
    project = schema.new_project(robot_id=robot_id)
    project['base']['origin']['mode'] = 'lidar_x_midpoint'
    project['base']['ground']['auto'] = True
    return project


class ChoiceDelegate(QStyledItemDelegate):
    def __init__(self, values, parent=None):
        super().__init__(parent)
        self.values = values

    def createEditor(self, parent, option, index):
        editor = QComboBox(parent)
        values = self.values(index) if callable(self.values) else self.values
        editor.addItems(values)
        editor.activated.connect(lambda _: self._commit(editor))
        return editor

    def _commit(self, editor):
        self.commitData.emit(editor)
        self.closeEditor.emit(editor)

    def setEditorData(self, editor, index):
        value = str(index.data(Qt.EditRole) or '')
        if editor.findText(value) < 0:
            editor.addItem(value)
        editor.setCurrentText(value)

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText(), Qt.EditRole)


class WorkflowPanel(QWidget):
    sig_tool = pyqtSignal(int)
    sig_bundle = pyqtSignal(str)

    def __init__(self, parent=None, autoload=True):
        super().__init__(parent)
        self.setObjectName('workflow_panel')
        self.process = None
        self.project_path = None
        self.run_dir = None
        self.last_exit_code = None
        self.last_task_status = 'idle'
        self._result_status = None
        self._result_stages = {}
        self._inputs_dirty = False
        self._model = new_workbench_project()
        self._loading = False
        self._sensor_detail_row = -1
        self._data_detail_row = -1
        self._cancelled = False
        self._command = None
        self._check_report = None
        self._task_error = ''
        self._failed_stage = ''
        self._previous_run = None
        self._pending_output = ''
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.settings = QSettings('wuba', 'analysis_ui')
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(600)
        self.timer.timeout.connect(self.refresh_state)
        self._show_project(self._model)
        default = HERE / 'projects/current_rig/project.yaml'
        previous = Path(str(self.settings.value('workflow/project', '')))
        if autoload:
            if default.is_file():
                self.load_project_file(default)
            elif previous.is_file():
                self.load_project_file(previous)

    @staticmethod
    def _button(text, name, callback, layout):
        button = QPushButton(text)
        button.setObjectName(name)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    @staticmethod
    def _editor(name, height=140):
        edit = QPlainTextEdit()
        edit.setObjectName(name)
        edit.setFont(QFont('monospace', 10))
        edit.setMinimumHeight(height)
        edit.setTabChangesFocus(True)
        return edit

    def _build(self):
        root = QVBoxLayout(self)
        top = QHBoxLayout()
        self.project_edit = QLineEdit()
        self.project_edit.setObjectName('workflow_project_path')
        self.project_edit.setReadOnly(True)
        self.project_edit.setPlaceholderText('先新建或打开一份联合标定项目')
        top.addWidget(self.project_edit, 1)
        self.factory_button = self._button('工厂标定向导…', 'workflow_factory', self.start_factory, top)
        self.open_button = self._button('打开…', 'workflow_open', self.open_project, top)
        self.new_button = self._button('新建…', 'workflow_new', self.create_project, top)
        self.save_button = self._button('保存', 'workflow_save', self.save_project_file, top)
        self.check_button = self._button('保存并检查', 'workflow_check', self.start_check, top)
        self.check_button.setToolTip('先保存项目，再核对配置、文件和话题。「保存并运行全部」也会先做这项检查。')
        self.run_button = self._button('保存并运行全部', 'workflow_run_all', self.start_all, top)
        self.cancel_button = self._button('取消', 'workflow_cancel', self.cancel, top)
        self.cancel_button.setEnabled(False)
        root.addLayout(top)
        self.status = QLabel('在集中输入页定义设备、数据、坐标与机械依据。')
        self.status.setObjectName('workflow_status')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.tabs = QTabWidget()
        self.tabs.setObjectName('workflow_tabs')
        root.addWidget(self.tabs, 1)

        self.input_page = QWidget()
        input_layout = QHBoxLayout(self.input_page)
        split = QSplitter()
        self.navigation = QListWidget()
        self.navigation.setObjectName('workflow_input_navigation')
        self.navigation.addItems(['设备与输出', '传感器', '采集数据', '标定板', 'IMU与机械中心'])
        self.navigation.setMaximumWidth(200)
        self.pages = QStackedWidget()
        split.addWidget(self.navigation)
        split.addWidget(self.pages)
        split.setStretchFactor(1, 1)
        input_layout.addWidget(split)
        self.tabs.addTab(self.input_page, '集中输入')
        self.form_widgets = {}
        self._general_page()
        self._sensor_page()
        self._data_page()
        self._board_page()
        self._imu_page()
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)

        progress = QWidget()
        layout = QVBoxLayout(progress)
        self.progress_note = QLabel(CHECK_SCOPE)
        self.progress_note.setWordWrap(True)
        layout.addWidget(self.progress_note)
        self.stage_tree = QTreeWidget()
        self.stage_tree.setObjectName('workflow_stages')
        self.stage_tree.setHeaderLabels(['阶段', '状态', '开始', '结束', '说明'])
        self.stage_tree.setMaximumHeight(220)
        layout.addWidget(self.stage_tree)
        self.log = self._editor('workflow_log')
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)
        self.tabs.addTab(progress, '执行进度')

        result = QWidget()
        layout = QVBoxLayout(result)
        self.result_note = QLabel('工程候选：求解成功和内部一致性不等同于独立精度验收。')
        self.result_note.setObjectName('workflow_result_note')
        self.result_note.setWordWrap(True)
        layout.addWidget(self.result_note)
        self.base_note = QLabel('')
        self.base_note.setWordWrap(True)
        self.base_note.setObjectName('workflow_base_summary')
        layout.addWidget(self.base_note)
        self.result_path = QLabel('尚无运行结果')
        self.result_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.result_path.setWordWrap(True)
        layout.addWidget(self.result_path)
        self.result_table = QTableWidget(0, 5)
        self.result_table.setObjectName('workflow_results')
        self.result_table.setHorizontalHeaderLabels(['传感器', '输入坐标原点 XYZ (m)', 'RPY XYZ (°)', '方法与来源', '状态'])
        self.result_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.result_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.result_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.result_table, 1)
        row = QHBoxLayout()
        self.report_button = self._button('打开完整报告', 'workflow_open_report', self.open_report, row)
        self.directory_button = self._button('打开运行目录', 'workflow_open_directory', self.open_run_directory, row)
        self.tf_button = self._button('将当前结果载入TF页', 'workflow_load_tf', self.publish_bundle, row)
        self.refresh_button = self._button('刷新结果', 'workflow_refresh_results', self.refresh_state, row)
        for button in [self.report_button,self.directory_button,self.tf_button]:
            button.setEnabled(False)
        row.addStretch()
        layout.addLayout(row)
        self.tabs.addTab(result, '结果与验证')

    def _page(self, title, note=''):
        content = QWidget()
        layout = QVBoxLayout(content)
        label = QLabel('<b>' + title + '</b>')
        layout.addWidget(label)
        if note:
            label = QLabel(note)
            label.setWordWrap(True)
            layout.addWidget(label)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self.pages.addWidget(scroll)
        return layout

    def _field(self, form, label, path, kind='text', choices=None):
        if kind == 'bool':
            widget = QCheckBox()
            widget.toggled.connect(self._form_changed)
        elif kind == 'int':
            widget = QSpinBox()
            widget.setRange(0, 1000)
            widget.valueChanged.connect(self._form_changed)
        elif kind == 'float':
            widget = QDoubleSpinBox()
            widget.setDecimals(8)
            widget.setRange(-1e6, 1e6)
            widget.setSingleStep(.001)
            widget.valueChanged.connect(self._form_changed)
        elif choices:
            widget = QComboBox()
            widget.addItems(choices)
            widget.currentTextChanged.connect(self._form_changed)
        else:
            widget = QLineEdit()
            widget.textChanged.connect(self._form_changed)
        widget.setObjectName('workflow_' + path.replace('.', '_'))
        self.form_widgets[path] = (widget, kind)
        form.addRow(label, widget)
        return widget

    def _general_page(self):
        layout = self._page('设备与输出', '一份项目集中保存全部输入；相对路径以项目文件所在目录为基准。新项目不包含旧安装数据或外参。')
        form = QFormLayout()
        self.robot_id = self._field(form, '设备 ID', 'robot_id')
        self.output_dir = self._field(form, '输出目录', 'output_dir')
        self._field(form, '静态、动态录制之间安装保持一致（已确认）', 'installation_continuity.user_confirmed', 'bool')
        layout.addLayout(form)
        row = QHBoxLayout()
        self._button('选择输出目录…', 'workflow_choose_output', self.choose_output, row)
        row.addStretch()
        layout.addLayout(row)
        layout.addStretch()

    def _sensor_page(self):
        layout = self._page('传感器库存与消息坐标', '激光雷达的输入坐标填写 native / driver_transformed。相机需要填写内参文件。')
        self.sensor_table = QTableWidget(0, 7)
        self.sensor_table.setObjectName('workflow_sensor_table')
        self.sensor_table.setHorizontalHeaderLabels(['启用', '名称', '类型', '话题', '输出 frame', '输入坐标', '内参文件'])
        self.sensor_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.sensor_table.setMinimumHeight(230)
        self.sensor_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for col,width in enumerate([48,125,80,215,175,135,260]):
            self.sensor_table.setColumnWidth(col,width)
        self.sensor_table.horizontalHeader().setStretchLastSection(True)
        self.sensor_table.setItemDelegateForColumn(2,ChoiceDelegate(['camera','lidar','imu'],self.sensor_table))
        self.sensor_table.setItemDelegateForColumn(5,ChoiceDelegate(['','native','driver_transformed'],self.sensor_table))
        self.sensor_table.itemChanged.connect(self._form_changed)
        self.sensor_table.currentCellChanged.connect(self._sensor_selected)
        layout.addWidget(self.sensor_table)
        row = QHBoxLayout()
        self._button('添加传感器', 'workflow_add_sensor', self.add_sensor, row)
        self._button('从 bag 读取话题…', 'workflow_sensor_from_bag', self.pick_sensor_bag, row)
        self._button('删除选中', 'workflow_remove_sensor', self.remove_sensor, row)
        self._button('导入选中相机内参…', 'workflow_sensor_intrinsics', self.pick_intrinsics, row)
        row.addStretch()
        layout.addLayout(row)
        self.rig_form = QFormLayout()
        self._field(self.rig_form, '前雷达（留空自动识别）', 'base.ground.lidar', choices=[''])
        self._field(self.rig_form, '后雷达（留空自动识别）', 'base.origin.rear_lidar', choices=[''])
        self._field(self.rig_form, '前相机（留空自动识别）', 'base.ground.front_camera', choices=[''])
        layout.addLayout(self.rig_form)
        ground_note = QLabel('标定时从前雷达的雷视联合包自动提取地面。留空时按名称、话题或 frame 中的 front／前 识别。')
        ground_note.setWordWrap(True)
        layout.addWidget(ground_note)
        layout.addWidget(QLabel('选中传感器详情 YAML：K、D、image_size、camera_model、native_origin_in_input_m 及其他字段。表格中的字段在表格编辑。'))
        self.sensor_details = self._editor('workflow_sensor_details', 220)
        self.sensor_details.setPlaceholderText('K: [[...], [...], [0, 0, 1]]\nD: [...]\nimage_size: [宽, 高]\ncamera_model: rational_polynomial\nnative_origin_in_input_m: [0, 0, 0]')
        self.sensor_details.textChanged.connect(self._form_changed)
        layout.addWidget(self.sensor_details)

    def _data_page(self):
        layout = self._page('原始采集数据',
                            'surround 绑定两台共视相机，target 的 A 为雷达、B 为相机，dynamic 登记动态录制。双击 A 或 B 可从已启用的传感器里选择。生产标定请点击上方「工厂标定向导」。')
        self.data_table = QTableWidget(0, 5)
        self.data_table.setObjectName('workflow_data_table')
        self.data_table.setHorizontalHeaderLabels(['用途', '记录 ID', 'bag 路径', '传感器 A', '传感器 B'])
        self.data_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.data_table.setMinimumHeight(260)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for col,width in enumerate([90,145,360,145,145]):
            self.data_table.setColumnWidth(col,width)
        self.data_table.horizontalHeader().setStretchLastSection(True)
        self.data_table.setItemDelegateForColumn(0, ChoiceDelegate(list(CAPTURE_BINDINGS), self.data_table))
        for column in (3, 4):
            delegate = ChoiceDelegate(self._binding_choices, self.data_table)
            self.data_table.setItemDelegateForColumn(column, delegate)
        self.data_table.itemChanged.connect(self._data_cell_changed)
        self.data_table.currentCellChanged.connect(self._data_selected)
        layout.addWidget(self.data_table)
        row = QHBoxLayout()
        self._button('添加录制', 'workflow_add_data', self.add_data, row)
        self._button('批量添加 bag…', 'workflow_add_bags', self.add_data_bags, row)
        self._button('删除选中', 'workflow_remove_data', self.remove_data, row)
        self._button('选择选中项 bag…', 'workflow_data_bag', self.pick_data_bag, row)
        self.target_options_button = self._button('手动靶板参数…', 'workflow_edit_target_options',
                                                   self.edit_target_options, row)
        row.addStretch()
        layout.addLayout(row)
        hint = QLabel('工厂向导自动识别四孔靶板。已有项目可在这里更换选中行的 bag。')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.data_details = self._editor('workflow_data_details', 220)
        self.data_details.setPlaceholderText('fractions: [0.2, 0.5, 0.8]\nroi: {min: [...], max: [...]}')
        self.data_details.textChanged.connect(self._form_changed)
        layout.addWidget(self.data_details)

    def _board_page(self):
        layout = self._page('标定板尺寸', '所有长度单位米；棋盘使用内角点数量。尺寸来自项目，不会从旧输出推断。')
        form = QFormLayout()
        self._field(form, '棋盘列内角点', 'boards.checkerboard.cols', 'int')
        self._field(form, '棋盘行内角点', 'boards.checkerboard.rows', 'int')
        self._field(form, '棋盘格边长 (m)', 'boards.checkerboard.square_size_m', 'float')
        for key, label in [('marker_size', '二维码边长'), ('delta_width_qr_center', '二维码中心横向半间距（到板心）'),
                           ('delta_height_qr_center', '二维码中心纵向半间距（到板心）'), ('delta_width_circles', '圆孔中心横距'),
                           ('delta_height_circles', '圆孔中心纵距'), ('circle_radius', '圆孔半径')]:
            self._field(form, label+' (m)', 'boards.target.'+key, 'float')
        self._field(form, '二维码 ID 列表', 'boards.target.marker_ids', 'yaml')
        self._field(form, 'ArUco 字典', 'boards.target.aruco_dictionary')
        layout.addLayout(form)
        layout.addStretch()

    def _imu_page(self):
        layout = self._page('IMU标定与机械测量中心', '旋转由消息坐标轴与独立运动估计。机械平移必须指明测量中心；自由动态平移的判别能力需单独验证。机械位置在参考机械坐标中填写，沿用项目基座的名义板轴假设。')
        form = QFormLayout()
        self._field(form, '求IMU空间外参', 'imu.enabled', 'bool')
        self._field(form, '平移来源', 'imu.translation_mode', choices=['mechanical', 'dynamic'])
        self._field(form, '测量中心参考位置 XYZ (m)', 'imu.measurement_center_reference_m', 'yaml')
        self._field(form, '尺寸指向该IMU测量中心（已确认）', 'imu.measurement_center_confirmed', 'bool')
        layout.addLayout(form)
        layout.addStretch()

    def _message(self, text, error=False):
        self.status.setText(str(text))
        self.status.setStyleSheet('color:#a33322' if error else '')

    @staticmethod
    def _get(data, path, default=None):
        for key in path.split('.'):
            if not isinstance(data, dict) or key not in data:
                return default
            data = data[key]
        return data

    @staticmethod
    def _put(data, path, value):
        keys = path.split('.')
        for key in keys[:-1]:
            data = data.setdefault(key, {})
        data[keys[-1]] = value

    @staticmethod
    def _mapping(edit, title):
        value = yaml.safe_load(edit.toPlainText())
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError(title+'必须为YAML字典')
        return value

    def _item(self, table, row, col, text):
        item = QTableWidgetItem(str(text if text is not None else ''))
        item.setToolTip(item.text())
        table.setItem(row, col, item)
        return item

    def _sensor_row(self, name, record):
        row = self.sensor_table.rowCount()
        self.sensor_table.insertRow(row)
        enabled = self._item(self.sensor_table, row, 0, '')
        enabled.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        enabled.setCheckState(Qt.Checked if record.get('enabled', True) else Qt.Unchecked)
        item = self._item(self.sensor_table, row, 1, name)
        item.setData(Qt.UserRole, copy.deepcopy(record))
        for col, key in enumerate(SENSOR_FIELDS[1:], 2):
            self._item(self.sensor_table, row, col, record.get(key, ''))

    def _data_row(self, role, record):
        row = self.data_table.rowCount()
        self.data_table.insertRow(row)
        first = self._item(self.data_table, row, 0, role)
        first.setData(Qt.UserRole, copy.deepcopy(record))
        nodes = record.get('cameras', []) if role == 'surround' else [record.get('lidar', ''), record.get('camera', '')] if role == 'target' else []
        for col, value in enumerate([record.get('id', ''), record.get('bag', ''), *(nodes+['',''])[:2]], 1):
            self._item(self.data_table, row, col, value)

    def _show_project(self, project):
        self._loading = True
        try:
            self._model = copy.deepcopy(project)
            self._configure_base(self._model)
            self._sensor_detail_row = self._data_detail_row = -1
            for path, (widget, kind) in self.form_widgets.items():
                value = self._get(self._model, path)
                if kind == 'bool':
                    widget.setChecked(bool(value))
                elif kind in ['float', 'int']:
                    widget.setValue(value or 0)
                elif isinstance(widget, QComboBox):
                    if value is not None and widget.findText(str(value)) < 0:
                        widget.addItem(str(value))
                    widget.setCurrentText(str(value or ''))
                else:
                    widget.setText(inline_yaml(value) if kind == 'yaml' else str(value or ''))
            self.sensor_table.setRowCount(0)
            for name, record in project.get('sensors', {}).items():
                self._sensor_row(name, record)
            self.data_table.setRowCount(0)
            for role, key in [('surround','surround'), ('target','targets'), ('dynamic','dynamic')]:
                for record in project.get('data', {}).get(key, []):
                    self._data_row(role, record)
            self._refresh_rig_choices()
            self.sensor_details.setPlainText('{}\n')
            self.data_details.setPlainText('{}\n')
            if self.sensor_table.rowCount():
                self.sensor_table.setCurrentCell(0, 1)
                self._load_sensor_details(0)
            if self.data_table.rowCount():
                self.data_table.setCurrentCell(0, 0)
                self._load_data_details(0)
            self._update_target_options()
        finally:
            self._loading = False

    def _commit_details(self):
        for table, row, edit, col, excluded, title in [
                (self.sensor_table, self._sensor_detail_row, self.sensor_details, 1, SENSOR_FIELDS, '传感器详情'),
                (self.data_table, self._data_detail_row, self.data_details, 0, DATA_FIELDS, '数据详情')]:
            if 0 <= row < table.rowCount():
                values = self._mapping(edit, title)
                overlap = set(values) & set(excluded)
                if overlap:
                    raise ValueError(title+'中的 '+', '.join(sorted(overlap))+' 请在上方表格编辑')
                record = copy.deepcopy(table.item(row, col).data(Qt.UserRole) or {})
                record = {key:value for key,value in record.items() if key in excluded}
                record.update(values)
                table.item(row, col).setData(Qt.UserRole, record)

    def _collect_forms(self):
        self._commit_details()
        result = copy.deepcopy(self._model)
        for path, (widget, kind) in self.form_widgets.items():
            value = widget.isChecked() if kind == 'bool' else widget.value() if kind in ['float','int'] else widget.currentText() if isinstance(widget, QComboBox) else widget.text().strip()
            if kind == 'yaml':
                try:
                    value = yaml.safe_load(value)
                except yaml.YAMLError as ex:
                    raise ValueError(path+'：'+str(ex))
            if path in ('base.origin.rear_lidar', 'base.ground.front_camera') and not value and self._get(result, path) is None:
                continue
            self._put(result, path, value)
        sensors = {}
        for row in range(self.sensor_table.rowCount()):
            values = [self.sensor_table.item(row,col).text().strip() for col in range(1,7)]
            name = values[0]
            if not name or name in sensors:
                raise ValueError('传感器名称不能为空或重复')
            record = copy.deepcopy(self.sensor_table.item(row,1).data(Qt.UserRole) or {})
            for key, value in zip(SENSOR_FIELDS[1:], values[1:]):
                if value or key in record:
                    record[key] = value
            record['enabled'] = self.sensor_table.item(row,0).checkState() == Qt.Checked
            sensors[name] = record
        result['sensors'] = sensors
        data = dict(surround=[], targets=[], dynamic=[])
        for row in range(self.data_table.rowCount()):
            role, tag, bag, a, b = [self.data_table.item(row,col).text().strip() for col in range(5)]
            if role not in ['surround','target','dynamic']:
                raise ValueError('采集用途应为surround、target或dynamic')
            record = copy.deepcopy(self.data_table.item(row,0).data(Qt.UserRole) or {})
            for key in ['cameras','lidar','camera']:
                record.pop(key, None)
            record.update(id=tag, bag=bag)
            if role == 'surround':
                record['cameras'] = [a,b]
            elif role == 'target':
                record.update(lidar=a, camera=b)
            data['targets' if role == 'target' else role].append(record)
        result['data'] = data
        ground = result['base']['ground']
        if ground.get('lidar') != self._model['base']['ground'].get('lidar'):
            ground.pop('axis', None)
        origin = result['base']['origin']
        if not origin.get('rear_lidar') and self._model['base']['origin'].get('rear_lidar'):
            origin['midpoint_lidars'] = []
        self._configure_base(result)
        return result

    def _form_changed(self, *args):
        if self._loading:
            return
        self._loading = True
        try:
            self._model = self._collect_forms()
            self._refresh_rig_choices()
            self._inputs_dirty = True
            self.tf_button.setEnabled(False)
            self._message('输入已修改，运行前请保存并检查。')
        except (ValueError, TypeError, yaml.YAMLError) as ex:
            self._message('输入尚未完整：'+str(ex), True)
        finally:
            self._loading = False

    def _load_sensor_details(self, row):
        self._sensor_detail_row = row
        record = self.sensor_table.item(row,1).data(Qt.UserRole) or {}
        self.sensor_details.setPlainText(dump({k:v for k,v in record.items() if k not in SENSOR_FIELDS}))

    def _load_data_details(self, row):
        self._data_detail_row = row
        record = self.data_table.item(row,0).data(Qt.UserRole) or {}
        self.data_details.setPlainText(dump({k:v for k,v in record.items() if k not in DATA_FIELDS}))

    def _sensor_selected(self, row, col, previous_row, previous_col):
        self._selection_changed(self.sensor_table, row, self._load_sensor_details)

    def _data_selected(self, row, col, previous_row, previous_col):
        self._selection_changed(self.data_table, row, self._load_data_details)
        self._update_target_options()

    def _data_cell_changed(self, item):
        if self._loading:
            return
        if item.column() == 0:
            self._update_target_options()
        self._form_changed()

    def _update_target_options(self):
        item = self.data_table.item(self.data_table.currentRow(), 0)
        self.target_options_button.setEnabled(item is not None and item.text() == 'target')

    def _sensor_names(self, kind):
        return list(dict.fromkeys(
            self.sensor_table.item(row, 1).text().strip()
            for row in range(self.sensor_table.rowCount())
            if self.sensor_table.item(row, 0).checkState() == Qt.Checked
            and self.sensor_table.item(row, 2).text() == kind
            and self.sensor_table.item(row, 1).text().strip()
        ))

    def _refresh_rig_choices(self):
        base = self._model['base']
        lidars = self._sensor_names('lidar')
        rear_choices = [name for name in lidars if name != base['reference_sensor']]
        cameras = schema.front_lidar_cameras(self._model)
        settings = [
            ('base.ground.lidar', lidars, True),
            ('base.origin.rear_lidar', rear_choices, len(lidars) > 2),
            ('base.ground.front_camera', list(cameras), not base['ground'].get('axis') and
             (len(cameras) > 1 or bool(base['ground'].get('front_camera')))),
        ]
        for path, names, visible in settings:
            combo = self.form_widgets[path][0]
            current = combo.currentText()
            choices = ['', *names]
            unavailable = current not in choices
            if unavailable:
                choices.append(current)
            if [combo.itemText(i) for i in range(combo.count())] != choices:
                combo.clear()
                combo.addItems(choices)
                combo.setCurrentText(current)
            combo.model().item(combo.currentIndex()).setEnabled(not unavailable)
            combo.setToolTip('当前选项不可用，请重新选择。' if unavailable else '')
            combo.setVisible(visible)
            self.rig_form.labelForField(combo).setVisible(visible)

    def _configure_base(self, project):
        base = project['base']
        base.pop('align_to_imu', None)
        ground = base['ground']
        lidars = {name: sensor for name, sensor in project['sensors'].items()
                  if sensor.get('kind') == 'lidar' and sensor.get('enabled', True)}
        if not ground.get('auto') and (len(lidars) >= 2 or project['data']['targets']):
            previous = ground.get('lidar')
            front = schema.named_front_sensor(lidars)
            ground['auto'] = True
            ground['lidar'] = front or (previous if previous in lidars else '')
            if ground['lidar'] != previous or base['reference_sensor'] != previous:
                ground.pop('axis', None)
        if ground.get('auto'):
            for key in ['bag', 'fraction', 'roi']:
                ground.pop(key, None)
            base['reference_sensor'] = schema.automatic_ground_lidar(project)
        origin = base['origin']
        if len(lidars) >= 2:
            origin['mode'] = 'lidar_x_midpoint'
        if len(lidars) == 2 and set(origin['midpoint_lidars']) != set(lidars):
            origin['midpoint_lidars'] = list(lidars)
        elif len(lidars) > 2:
            front = base['reference_sensor']
            rear_choices = {name: sensor for name, sensor in lidars.items() if name != front}
            rear = origin.get('rear_lidar')
            saved = origin['midpoint_lidars']
            if not rear and len(saved) == 2 and front in saved and set(saved) <= lidars.keys() and len(set(saved)) == 2:
                return
            rear = rear or schema.named_rear_sensor(rear_choices)
            origin['midpoint_lidars'] = [front, rear] if front in lidars and rear in rear_choices else []

    def _binding_choices(self, index):
        role = self.data_table.item(index.row(), 0).text()
        kinds = CAPTURE_BINDINGS.get(role, ())
        return [''] + (self._sensor_names(kinds[index.column()-3]) if kinds else [])

    def edit_target_options(self):
        table = self.data_table
        row = table.currentRow()
        if row < 0 or table.item(row, 0).text() != 'target':
            return
        try:
            values = self._mapping(self.data_details, '数据详情')
        except (ValueError, yaml.YAMLError) as exc:
            self._message('请先修正记录详情。' + str(exc), True)
            return
        lidar, camera = (table.item(row, col).text().strip() for col in (3, 4))
        other_targets = []
        if lidar and camera:
            for index in range(table.rowCount()):
                item = table.item(index, 0)
                if index != row and item.text() == 'target' and (
                        table.item(index, 3).text().strip(), table.item(index, 4).text().strip()) == (lidar, camera):
                    other_targets.append(item)
        missing = [item for item in other_targets if not schema._roi((item.data(Qt.UserRole) or {}).get('roi'))]
        dialog = TargetOptionsDialog(self, table.item(row, 1).text(), values, lidar,
                                     group_size=len(other_targets), missing_count=len(missing))
        if dialog.exec_():
            scope = dialog.apply_scope.currentData()
            destinations = {'group': other_targets, 'missing': missing}.get(scope, [])
            self._loading = True
            try:
                for item in destinations:
                    record = dict(item.data(Qt.UserRole) or {})
                    record.update(copy.deepcopy({key: dialog.values[key] for key in ('roi', 'fractions')}))
                    item.setData(Qt.UserRole, record)
                self.data_details.setPlainText(dump(dialog.values))
            finally:
                self._loading = False
            self._form_changed()
            if destinations:
                self._message(f'已更新 {len(destinations)+1} 条雷视记录的 ROI 和取样比例。')
        dialog.deleteLater()

    def _selection_changed(self, table, row, loader):
        if self._loading or row < 0:
            return
        self._loading = True
        try:
            self._model = self._collect_forms()
            loader(row)
        except (ValueError, TypeError, yaml.YAMLError) as ex:
            old = self._sensor_detail_row if table is self.sensor_table else self._data_detail_row
            table.setCurrentCell(old, 1 if table is self.sensor_table else 0)
            self._message('先修正选中项详情：'+str(ex), True)
        finally:
            self._loading = False

    def add_sensor(self):
        if self.process is not None:
            return
        self._loading = True
        row = self.sensor_table.rowCount()
        names = {self.sensor_table.item(i,1).text() for i in range(row)}
        n = row+1
        while 'sensor_'+str(n) in names:
            n += 1
        self._sensor_row('sensor_'+str(n), dict(enabled=True, kind='camera', topic='', frame_id='', input_coordinates='', intrinsics_path=''))
        self._loading = False
        self.sensor_table.setCurrentCell(row, 1)
        self._form_changed()

    def remove_sensor(self):
        self._remove_row(self.sensor_table)

    def add_data(self):
        if self.process is not None:
            return
        self._loading = True
        row = self.data_table.rowCount()
        ids = {self.data_table.item(i,1).text() for i in range(row)}
        n = row+1
        while 'capture_'+str(n) in ids:
            n += 1
        self._data_row('target', dict(id='capture_'+str(n), bag='', fractions=[.2,.5,.8]))
        self._loading = False
        self.data_table.setCurrentCell(row,0)
        self._form_changed()

    def remove_data(self):
        self._remove_row(self.data_table)

    def _remove_row(self, table):
        row = table.currentRow()
        if self.process is not None or row < 0:
            return
        self._loading = True
        if table is self.sensor_table:
            self._sensor_detail_row = -1
            self.sensor_details.setPlainText('{}\n')
        else:
            self._data_detail_row = -1
            self.data_details.setPlainText('{}\n')
        table.removeRow(row)
        if table.rowCount():
            row = min(row, table.rowCount()-1)
            table.setCurrentCell(row,1 if table is self.sensor_table else 0)
            (self._load_sensor_details if table is self.sensor_table else self._load_data_details)(row)
        self._loading = False
        if table is self.data_table:
            self._update_target_options()
        self._form_changed()

    def pick_intrinsics(self):
        directory = self.settings.value('workflow/intrinsics_dir', '')
        start = directory if directory and Path(directory).is_dir() else str(HERE)
        name, _ = QFileDialog.getOpenFileName(self, '选择相机内参', start, '相机内参 (*.yaml *.yml *.json *.txt)')
        if name:
            self.import_intrinsics_for_selected(name)

    def import_intrinsics_for_selected(self, path):
        row = self.sensor_table.currentRow()
        if row < 0 or self.process is not None:
            return False
        try:
            values = schema.load_intrinsics_file(path)
            self._loading = True
            extras = self._mapping(self.sensor_details, '传感器详情')
            extras.update(values)
            self.sensor_details.setPlainText(dump(extras))
            self.sensor_table.item(row,6).setText(str(Path(path).resolve()))
            self._loading = False
            self._form_changed()
            self.settings.setValue('workflow/intrinsics_dir', str(Path(path).expanduser().absolute().parent))
            return True
        except (ValueError, OSError, TypeError, yaml.YAMLError) as ex:
            self._loading = False
            self._message('导入内参失败：'+str(ex), True)
            return False

    def _resolve_project_path(self, value):
        directory = self.project_path.parent if self.project_path else HERE
        path = directory / os.path.expanduser(value)
        try:
            return path.resolve()
        except (OSError, RuntimeError):
            return path.absolute()

    def _registered_bags(self):
        choices, seen = {}, set()
        for row in range(self.data_table.rowCount()):
            value = self.data_table.item(row, 2).text().strip()
            if not value:
                continue
            path = self._resolve_project_path(value)
            try:
                exists = path.is_file()
            except OSError:
                exists = False
            if path in seen or not exists:
                continue
            seen.add(path)
            label = f'{path.name}  ·  {self.data_table.item(row, 1).text()}'
            if label in choices:
                label += f'  ·  {path.parent}'
            choices[label] = value
        return choices

    def _bag_directory(self, current=''):
        remembered = self.settings.value('workflow/bag_dir', '')
        if remembered and Path(remembered).is_dir():
            return str(remembered)
        if current:
            directory = self._resolve_project_path(current).parent
            if directory.is_dir():
                return str(directory)
        registered = next(iter(self._registered_bags().values()), None)
        if registered:
            return str(self._resolve_project_path(registered).parent)
        if self.project_path and self.project_path.parent.is_dir():
            return str(self.project_path.parent)
        return str(HERE)

    def _remember_bag(self, bag):
        self.settings.setValue('workflow/bag_dir', str(self._resolve_project_path(bag).parent))

    def _browse_bag(self, title, current=''):
        name, _ = QFileDialog.getOpenFileName(self, title, self._bag_directory(current), BAG_FILTER)
        if name:
            self._remember_bag(name)
        return name

    def _pick_registered_bag(self, title):
        choices = self._registered_bags()
        if not choices:
            return self._browse_bag(title)
        browse = '浏览其他 bag…'
        items = [*choices, browse]
        label, ok = QInputDialog.getItem(self, title, '选择采集数据中的 bag', items, 0, False)
        if not ok:
            return ''
        if label == browse:
            return self._browse_bag(title)
        name = choices[label]
        self._remember_bag(name)
        return name

    def pick_data_bag(self):
        row = self.data_table.currentRow()
        if row >= 0:
            item = self.data_table.item(row, 2)
            name = self._browse_bag('选择原始 bag', item.text())
            if name:
                item.setText(name)

    def add_data_bags(self):
        table = self.data_table
        row = table.currentRow()
        current = [table.item(row, column).text() for column in range(5)] if row >= 0 else []
        paths, _ = QFileDialog.getOpenFileNames(self, '批量添加原始 bag',
                                                self._bag_directory(current[2] if current else ''), BAG_FILTER)
        if not paths:
            return
        self._remember_bag(paths[0])
        role = current[0] if current and current[0] in CAPTURE_BINDINGS else 'target'
        dialog = BatchCaptureDialog(self, len(paths), self._sensor_names, role, current[3:] or ('', ''))
        accepted = dialog.exec_()
        selection = dialog.selection()
        dialog.deleteLater()
        if accepted:
            self._add_capture_paths(paths, *selection)

    def _finish_new_rows(self, table, first, column, load_details):
        table.setCurrentCell(first, column)
        load_details(first)
        self._loading = False
        self._form_changed()

    def _add_capture_paths(self, paths, role, a, b):
        table = self.data_table
        ids, existing = set(), set()
        for row in range(table.rowCount()):
            kind, tag, path, first, second = [table.item(row, c).text().strip() for c in range(5)]
            ids.add(tag)
            if path:
                if kind == 'dynamic':
                    first = second = ''
                existing.add((kind, self._resolve_project_path(path), first, second))
        if role == 'surround' and a and a == b:
            self._message('棋盘共视请绑定两台不同的相机。', True)
            return
        if role == 'dynamic':
            a = b = ''
        if not self._prepare_new_rows():
            return
        start = table.rowCount()
        self._loading = True
        try:
            for path in paths:
                key = (role, self._resolve_project_path(path), a, b)
                if key in existing:
                    continue
                tag = unique_name(Path(path).stem, ids, 'capture')
                record = dict(id=tag, bag=path)
                if role == 'surround':
                    record['cameras'] = [a, b]
                elif role == 'target':
                    record.update(lidar=a, camera=b, fractions=[.2, .5, .8])
                self._data_row(role, record)
                ids.add(tag)
                existing.add(key)
            added = table.rowCount() - start
            if added:
                self._finish_new_rows(table, start, 0, self._load_data_details)
        finally:
            self._loading = False
        self._update_target_options()
        if added:
            self._message(f'已添加 {added} 条录制。可逐行核对用途和绑定。')
        else:
            self._message('所选 bag 已有相同用途和传感器绑定。')

    def _prepare_new_rows(self):
        self._loading = True
        try:
            self._model = self._collect_forms()
            return True
        except (TypeError, ValueError, yaml.YAMLError) as exc:
            self._message('请先修正选中项详情。' + str(exc), True)
            return False
        finally:
            self._loading = False

    def pick_sensor_bag(self):
        name = self._pick_registered_bag('选择用于读取话题的 bag')
        if not name:
            return
        table = self.sensor_table
        registered = {table.item(row, 3).text().strip(): table.item(row, 1).text()
                      for row in range(table.rowCount()) if table.item(row, 3).text().strip()}
        current = table.currentRow()
        dialog = BagTopicsDialog(self, self._resolve_project_path(name), HERE, registered, current >= 0)
        accepted = dialog.exec_()
        records = dialog.selected_records() if accepted else []
        frames = Counter(frame for item in dialog.records
                         for frame in {value.strip('/') for value in item['frame_ids']} if frame)
        action = dialog.action
        dialog.deleteLater()
        if records:
            self._apply_bag_topics(records, frames, current if action == 'fill' else None)

    @staticmethod
    def _bag_output_frame(record, frame_counts, used, name):
        raw = record['frame_ids']
        if len(raw) == 1:
            frame = raw[0].strip('/')
            if frame and not any(char.isspace() for char in frame) and frame_counts[frame] == 1 and frame not in used:
                return frame
        return unique_name(name + '_frame', used, record['kind'] + '_frame')

    def _apply_bag_topics(self, records, frame_counts, current=None):
        if not self._prepare_new_rows():
            return
        table = self.sensor_table
        names = {table.item(row, 1).text().strip() for row in range(table.rowCount())}
        topics = {table.item(row, 3).text().strip() for row in range(table.rowCount()) if row != current}
        used_frames = {table.item(row, 4).text().strip() for row in range(table.rowCount()) if row != current}
        used_frames.add(self._model['base']['frame_id'])
        start = table.rowCount()
        self._loading = True
        try:
            if current is not None:
                record = records[0]
                if record['topic'] in topics:
                    self._message('这个话题已登记到另一行。请选择该行。', True)
                    return
                kind = table.item(current, 2)
                frame = table.item(current, 4)
                configured = any(table.item(current, column).text().strip() for column in (3, 4, 5, 6))
                detail = table.item(current, 1).data(Qt.UserRole) or {}
                configured = configured or bool(set(detail) - set(SENSOR_FIELDS))
                if configured and kind.text() != record['kind']:
                    self._message('所选话题的类型与当前行不同。可用「添加所选」登记该话题。', True)
                    return
                kind.setText(record['kind'])
                table.item(current, 3).setText(record['topic'])
                if not frame.text().strip():
                    frame.setText(self._bag_output_frame(record, frame_counts, used_frames,
                                                        table.item(current, 1).text().strip()))
                self._finish_new_rows(table, current, 1, self._load_sensor_details)
                self._message('已填入当前行。')
                return
            for record in records:
                if record['topic'] in topics:
                    continue
                name = unique_name(record['topic'], names, record['kind'])
                frame = self._bag_output_frame(record, frame_counts, used_frames, name)
                self._sensor_row(name, dict(enabled=True, kind=record['kind'], topic=record['topic'], frame_id=frame))
                names.add(name)
                topics.add(record['topic'])
                used_frames.add(frame)
            added = table.rowCount()-start
            if added:
                self._finish_new_rows(table, start, 1, self._load_sensor_details)
                self._message(f'已添加 {added} 个话题。请核对输出 frame、相机内参及雷达输入坐标。')
            else:
                self._message('所选话题已登记。')
        finally:
            self._loading = False

    def choose_output(self):
        name = QFileDialog.getExistingDirectory(self, '选择输出目录', self.output_dir.text() or str(HERE))
        if name:
            self.output_dir.setText(name)

    def start_factory(self):
        if self.process is not None:
            return
        from factory_station import Station
        dialog = QDialog(self)
        dialog.setWindowTitle('工厂标定')
        dialog.resize(1000, 650)
        layout = QVBoxLayout(dialog)
        station = Station(dialog)
        station.sig_bundle.connect(self.sig_bundle)
        layout.addWidget(station)
        try:
            dialog.exec_()
        finally:
            station.shutdown()
        dialog.deleteLater()

    def open_project(self):
        name, _ = QFileDialog.getOpenFileName(self, '打开联合标定项目', str(HERE/'projects'), '项目 (*.yaml *.yml *.json)')
        if name:
            self.load_project_file(name)

    def load_project_file(self, path):
        if self.process is not None:
            return False
        try:
            value = schema.load_project(path, resolve=False)
            self.project_path = Path(path).expanduser().resolve()
            self.project_edit.setText(str(self.project_path))
            self._show_project(value)
            self.run_dir = None
            self._command = None
            self._previous_run = None
            self.last_task_status = 'idle'
            self._result_status = None
            self._result_stages = {}
            self.stage_tree.clear()
            self.log.clear()
            self.progress_note.setText(CHECK_SCOPE)
            self._inputs_dirty = (bool(value['base'].get('align_to_imu'))
                                  or value['base']['origin'] != self._model['base']['origin']
                                  or value['base']['ground'] != self._model['base']['ground'])
            self.settings.setValue('workflow/project', str(self.project_path))
            self._message('已加载历史项目。标定配置已更新，请重新运行后载入 TF。' if self._inputs_dirty
                          else '已加载项目；所有输入可在集中输入页修改。')
            self.refresh_state()
            return True
        except (ValueError, OSError, TypeError, yaml.YAMLError) as ex:
            self._message('打开项目失败：'+str(ex), True)
            return False

    def create_project(self):
        name, _ = QFileDialog.getSaveFileName(self, '新建独立标定项目', str(HERE/'projects/new_rig/project.yaml'), '项目 (*.yaml)')
        if name:
            self.new_project_file(name)

    def new_project_file(self, path, robot_id='new_rig'):
        if self.process is not None:
            return False
        self.project_path = Path(path).expanduser().resolve()
        self.project_edit.setText(str(self.project_path))
        self.run_dir = None
        self._command = None
        self._previous_run = None
        self.last_task_status = 'idle'
        self._inputs_dirty = True
        self._show_project(new_workbench_project(robot_id))
        self.stage_tree.clear()
        self.log.clear()
        self.progress_note.setText(CHECK_SCOPE)
        self.result_table.setRowCount(0)
        self.result_path.setText('尚无运行结果')
        self._result_status = None
        self._result_stages = {}
        self.report_button.setEnabled(False)
        self.directory_button.setEnabled(False)
        self.tf_button.setEnabled(False)
        self._message('新项目为空白库存；填写后保存。没有复制任何旧安装外参。')
        return True

    def save_project_file(self, path=None):
        if self.process is not None:
            return False
        if isinstance(path, bool):
            path = None
        try:
            self._loading = True
            self._model = self._collect_forms()
            self._loading = False
            destination = Path(path).expanduser().resolve() if path else self.project_path
            if destination is None:
                name, _ = QFileDialog.getSaveFileName(self, '保存项目', str(HERE/'projects/new_rig/project.yaml'), '项目 (*.yaml)')
                if not name:
                    return False
                destination = Path(name).resolve()
            schema.save_project(destination, self._model)
            self.project_path = destination
            self.project_edit.setText(str(destination))
            self.settings.setValue('workflow/project', str(destination))
            self._message('已保存输入：'+str(destination))
            return True
        except (ValueError, OSError, TypeError, yaml.YAMLError) as ex:
            self._loading = False
            self._message('保存失败：'+str(ex), True)
            return False

    def start_check(self):
        return self.start_task('check')

    def start_all(self):
        return self.start_task('run', 'all')

    def _set_busy(self, busy):
        self.input_page.setEnabled(not busy)
        for button in [self.factory_button,self.open_button,self.new_button,self.save_button,self.check_button,self.run_button]:
            button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.refresh_button.setEnabled(not busy)
        for button in [self.report_button,self.directory_button,self.tf_button,self.refresh_button]:
            if busy:
                button.setEnabled(False)

    def start_task(self, command='run', stage='all'):
        if self.process is not None or not self.save_project_file():
            return False
        if command not in ['check','run'] or stage not in ['all','spatial','dynamic','imu','verify','export']:
            self._message('不支持的工作流命令', True)
            return False
        self._cancelled = False
        self._command = command
        self._check_report = None
        self._task_error = ''
        self._failed_stage = ''
        self.last_exit_code = None
        self.last_task_status = 'running'
        self._pending_output = ''
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._previous_run = self.run_dir
        if self._previous_run is None:
            pointer = self._output_directory()/'latest_run.json'
            try:
                previous = json.loads(pointer.read_text()).get('run_dir')
                if previous:
                    previous = Path(previous)
                    self._previous_run = previous if previous.is_absolute() else pointer.parent/previous
            except (OSError,ValueError,TypeError):
                pass
        self.run_dir = None
        self._result_status = None
        self._result_stages = {}
        self.log.clear()
        self.stage_tree.clear()
        args = ['-B','-m','multi_sensor.workflow',command,'--project',str(self.project_path)]
        if command == 'run':
            args += ['--stage',stage]
        proc = QProcess(self)
        self.process = proc
        proc.setWorkingDirectory(str(HERE))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._read_output)
        proc.errorOccurred.connect(self._process_error)
        proc.finished.connect(self._finished)
        self._set_busy(True)
        self.tabs.setCurrentIndex(1)
        if command == 'check':
            self._message('正在检查输入…')
            self.progress_note.setText('正在检查输入。'+CHECK_SCOPE)
            QTreeWidgetItem(self.stage_tree, ['输入检查', '运行中'])
        else:
            self._message('正在从原始数据执行联合标定…')
            self.progress_note.setText(CHECK_SCOPE)
            self._append_output(sys.executable+' '+json.dumps(args,ensure_ascii=False)+'\n')
        self.timer.start()
        proc.start(sys.executable,args)
        return True

    def _read_output(self):
        if self.process is None:
            return
        text = self._decoder.decode(bytes(self.process.readAllStandardOutput()))
        self._append_output(text)

    def _append_output(self, text):
        if not text:
            return
        self._pending_output += text
        lines = self._pending_output.split('\n')
        self._pending_output = lines.pop()
        display = []
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if isinstance(event, dict):
                kind = event.get('event')
                if kind == 'cancelled':
                    self._cancelled = True
                if self._command == 'check' and kind == 'input_check':
                    self._check_report = event
                    continue
                if kind == 'failed':
                    self._failed_stage = event.get('stage', '')
                if kind == 'error':
                    self._task_error = event.get('message', '')
                    if self._command == 'check':
                        continue
                if event.get('run_dir'):
                    self.run_dir = Path(event['run_dir'])
                if event.get('stage'):
                    self.progress_note.setText('%s：%s'%(STAGE_LABELS.get(event['stage'],event['stage']),STATUS_LABELS.get(event.get('status'),event.get('status',''))))
            display.append(line+'\n')
        if display:
            cursor = self.log.textCursor()
            cursor.movePosition(cursor.End)
            cursor.insertText(''.join(display))
            self.log.setTextCursor(cursor)

    def _process_error(self, error):
        if error == QProcess.FailedToStart:
            self._finish(-1,QProcess.CrashExit,'无法启动后端：'+self.process.errorString())

    def _finished(self, code, status):
        self._finish(code,status)

    def _finish(self, code, status, message=None):
        if self.process is None:
            return
        self._read_output()
        self._append_output(self._decoder.decode(b'',final=True))
        if self._pending_output:
            self._append_output('\n')
        proc, self.process = self.process, None
        proc.deleteLater()
        self.timer.stop()
        self._set_busy(False)
        self.last_exit_code = int(code)
        success = not self._cancelled and code == 0 and status == QProcess.NormalExit
        if self._command == 'check':
            success = success and bool(self._check_report and self._check_report.get('valid'))
        if success and self._command == 'run':
            self._inputs_dirty = False
        self.last_task_status = 'cancelled' if self._cancelled else 'completed' if success else 'failed'
        self.refresh_state()
        if self._command == 'check':
            self._show_input_check_result(success, message)
            return
        if self._cancelled:
            self._message('任务已取消；未把中间产物认定为成功结果。')
        elif success:
            self._message('计算完成；结果为工程候选，请查看验证与限制。')
            if self._can_publish_result():
                self.sig_bundle.emit(str(self._calibration_path()))
                self.tabs.setCurrentIndex(2)
            else:
                self._message('所选步骤已完成；完整交付所需阶段尚未全部完成，暂不载入TF。')
        else:
            detail = message or self._task_error or '请查看执行日志。'
            self._message(detail, True)
            if any(row.get('station_pose') for row in self._model['data']['targets']):
                self._factory_failure(detail)

    def _factory_failure(self, detail):
        advice = ''
        for row in self._model['data']['surround']:
            if detail.startswith(row['id']+': fewer than') or (
                    'paired images' in detail and row['bag'] in detail):
                advice = (Path(row['bag']).name+'：两台相机共同看清棋盘的画面不足。'
                          '请将整块棋盘放入共同视野，在几个位置停稳，录下两路图像。')
                break
        if not advice and self._failed_stage in ('imu', 'dynamic'):
            recordings = '、'.join(Path(row['bag']).name for row in self._model['data']['dynamic'])
            advice = '请核对动态包 '+recordings+'。确认 IMU 和工位要求的传感器均有数据，录制中包含多方向转动。'
        popup = QMessageBox(QMessageBox.Warning, '本次标定需要调整', advice or detail, QMessageBox.Close, self)
        if advice:
            popup.setDetailedText(detail)
        popup.setAttribute(Qt.WA_DeleteOnClose)
        popup.setTextFormat(Qt.PlainText)
        matches = [i for i in range(self.data_table.rowCount())
                   if self.data_table.item(i, 2).text() and Path(self.data_table.item(i, 2).text()).name in (advice or detail)]
        if len(matches) == 1:
            replace = popup.addButton('更换这份录制…', QMessageBox.ActionRole)
            def replace_bag(button):
                if button is replace:
                    self.tabs.setCurrentIndex(0)
                    self.navigation.setCurrentRow(2)
                    self.data_table.setCurrentCell(matches[0], 2)
                    self.pick_data_bag()
            popup.buttonClicked.connect(replace_bag)
        popup.setInformativeText('更换录制后点击「保存并运行全部」。设备配置或求解异常请交给工位负责人核对。')
        popup.open()

    def _show_input_check_result(self, success, message):
        report = self._check_report or {}
        if self._cancelled:
            summary, action, state = '输入检查已取消', '可重新检查或继续修改输入。', '已取消'
        elif success:
            bags = report['bags']
            sensors = {topic['sensor'] for bag in bags.values() for topic in bag['topics'].values()}
            summary = f'输入检查通过（{len(bags)} 个 bag，{len(sensors)} 个传感器，0 项错误）'
            action, state = '可以点击「保存并运行全部」开始标定。', '通过'
        else:
            errors = report.get('errors') or [message or self._task_error or '后端没有返回有效的检查结果。']
            summary = f'输入检查未通过（{len(errors)} 项错误）'
            action, state = '请按下方问题修正相应输入后重试。', '未通过'
            self._append_output('\n'+'\n'.join('错误：'+error for error in errors)+'\n')
        self.stage_tree.clear()
        QTreeWidgetItem(self.stage_tree, ['输入检查', state, '', '', summary])
        self._message(summary+'。'+action, state == '未通过')
        self.progress_note.setText(CHECK_SCOPE)
        notes = ['提示：'+warning for warning in report.get('warnings', [])] if not self._cancelled else []
        self._append_output('\n'+'\n'.join([summary+'。', *notes])+'\n')

    def _signal_process(self, proc, sig):
        pid = int(proc.processId())
        if not pid:
            return
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid,sig)
            elif sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError,PermissionError):
            pass

    def cancel(self):
        if self.process is None:
            return
        self._cancelled = True
        self.last_task_status = 'cancelling'
        self.cancel_button.setEnabled(False)
        self._message('正在取消整个任务进程组…')
        proc = self.process
        self._signal_process(proc,signal.SIGTERM)
        QTimer.singleShot(1800,lambda:self._force_cancel(proc))

    def _force_cancel(self, proc):
        if self.process is proc and proc.state() != QProcess.NotRunning:
            self._signal_process(proc,signal.SIGKILL)

    def _output_directory(self):
        path = Path(str(self._model.get('output_dir') or 'runs')).expanduser()
        return path if path.is_absolute() else (self.project_path.parent if self.project_path else HERE)/path

    def _calibration_path(self):
        return self.run_dir/'config/calibration.yaml' if self.run_dir else Path('/__no_workflow_result__/calibration.yaml')

    def refresh_state(self):
        try:
            pointer = self._output_directory()/'latest_run.json'
            if self.run_dir is None and pointer.is_file():
                pointer_data = json.loads(pointer.read_text())
                target = pointer_data.get('run_dir')
                if pointer_data.get('project') and self.project_path and Path(pointer_data['project']).resolve() != self.project_path:
                    target = None
                if target:
                    candidate = Path(target)
                    if not candidate.is_absolute():
                        candidate = pointer.parent/candidate
                    if not (self._command == 'run' and candidate == self._previous_run):
                        self.run_dir = candidate
            if self.run_dir is not None:
                self.result_path.setText(str(self.run_dir))
                state_path = self.run_dir/'workflow_state.json'
                if state_path.is_file():
                    state = json.loads(state_path.read_text())
                    self._result_status = state.get('status')
                    self._result_stages = state.get('stages',{})
                    if self._command != 'check':
                        self.stage_tree.clear()
                        for name, item in self._result_stages.items():
                            status = item.get('status','')
                            QTreeWidgetItem(self.stage_tree,[STAGE_LABELS.get(name,name),STATUS_LABELS.get(status,status),str(item.get('started_at','')),str(item.get('finished_at','')),str(item.get('message',''))])
                config = self._calibration_path()
                if config.is_file():
                    result = yaml.safe_load(config.read_text()) or {}
                    published_mode = result.get('base_origin_mode')
                    active_origin = self._model['base']['origin']
                    published_origin = result.get('base_definition', {}).get('origin', {})
                    pair_changed = published_mode == 'lidar_x_midpoint' and published_origin and (
                        set(published_origin.get('midpoint_lidars', [])) != set(active_origin['midpoint_lidars']))
                    ground_ref = result.get('ground_reference', {})
                    expected_ground = self._model['base']['ground'].get('auto') and self._model['base']['reference_sensor']
                    ground_changed = bool(expected_ground) and ground_ref.get('sensor') != expected_ground
                    if (published_mode and published_mode != active_origin['mode']) or pair_changed or ground_changed:
                        self._inputs_dirty = True
                    self.result_table.setRowCount(0)
                    for name, item in result.get('sensors',{}).items():
                        row = self.result_table.rowCount()
                        self.result_table.insertRow(row)
                        t = item.get('translation_m')
                        if t is None and 'T_base_sensor' in item:
                            t = [x[3] for x in item['T_base_sensor'][:3]]
                        vector = lambda value: ', '.join('%.6f'%float(x) for x in value) if isinstance(value,(list,tuple)) else str(value or '')
                        raw_method = str(item.get('source',item.get('method','')))
                        methods = {'fixed-intrinsic chessboard/target reprojection optimization':'固定内参 · 棋盘/靶标联合求解',
                                   'multi-frame lidar hole observations and camera target corners':'多帧雷达圆孔 + 相机靶标角点',
                                   'joint dynamic rotation; mechanical translation':'动态联合旋转 + 机械测量中心平移',
                                   'joint dynamic rotation; dynamic translation':'动态联合旋转 + 动态平移'}
                        raw_status = str(item.get('calibration_status',result.get('status','工程候选')))
                        fields = [name,vector(t),vector(item.get('rpy_xyz_deg','')),methods.get(raw_method,raw_method),
                                  '工程候选' if raw_status.startswith(('engineering candidate','engineering_candidate')) else raw_status]
                        for col,value in enumerate(fields):
                            self._item(self.result_table,row,col,value).setToolTip(value)
                    prefix = '输入已修改，以下为此前运行结果，需重算后载入TF。' if self._inputs_dirty else ''
                    self.result_note.setText(prefix+'工程候选：机械平移、动态旋转、时间偏移证据与精度限制见完整报告。')
                    centers=result.get('nominal_lidar_origins',{})
                    midpoint=result.get('base_definition',{}).get('origin',{}).get('midpoint_lidars',[])
                    if result.get('base_origin_mode')=='lidar_x_midpoint' and all(n in centers for n in midpoint):
                        positions='；'.join('%s X=%+.6f m'%(n,centers[n][0]) for n in midpoint)
                        anchor = '机械锚点' if published_origin.get('anchor_sensors') else '前雷达硬件原点'
                        self.base_note.setText('基座 X 取两雷达纵向中点，Y/Z 由'+anchor+'确定。硬件中心 '+positions+'。下表雷达行表示输入XYZ坐标系原点。')
                    elif result.get('base_origin_mode')=='imu':
                        self.base_note.setText('base_link与IMU测量中心、三个坐标轴完全重合；雷达和相机保留各自到IMU的真实外参。')
                    else:
                        self.base_note.setText('统一输出到 '+str(result.get('base_frame','base_link'))+'；下表显示各传感器输入坐标系原点。')
                    if ground_ref.get('selection') == 'automatic_front_lidar':
                        self.base_note.setText(self.base_note.text()+' 参考地面由 '+ground_ref['sensor']+
                                               ' 自动提取，取自 '+ground_ref['bag']+'。')
            else:
                self.result_path.setText('尚无运行结果')
                self.result_table.setRowCount(0)
                self.base_note.clear()
            self.report_button.setEnabled(bool(self.process is None and self.run_dir and (self.run_dir/'reports/index.html').is_file()))
            self.directory_button.setEnabled(bool(self.process is None and self.run_dir and self.run_dir.is_dir()))
            self.tf_button.setEnabled(self._can_publish_result())
            self.refresh_button.setEnabled(self.process is None)
        except (OSError,ValueError,TypeError,KeyError,yaml.YAMLError) as ex:
            self.progress_note.setText('等待完整状态文件：'+str(ex))

    def open_report(self):
        if self.run_dir:
            path = self.run_dir/'reports/index.html'
            if path.is_file():
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_run_directory(self):
        if self.run_dir and self.run_dir.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))

    def publish_bundle(self):
        path = self._calibration_path()
        if self._can_publish_result():
            self.sig_bundle.emit(str(path))

    def _can_publish_result(self):
        required = ['inputs','spatial','verify','export']
        if self._model.get('data',{}).get('dynamic'):
            required.append('dynamic')
        if self._model.get('imu',{}).get('enabled'):
            required.append('imu')
        return bool(self._calibration_path().is_file() and self.process is None
                    and self.last_task_status not in ['cancelled','failed']
                    and self._result_status == 'completed' and not self._inputs_dirty
                    and all(self._result_stages.get(name,{}).get('status') == 'completed' for name in required))

    def shutdown(self):
        self.timer.stop()
        proc = self.process
        if proc is not None:
            self._cancelled = True
            self._signal_process(proc,signal.SIGTERM)
            if not proc.waitForFinished(1200):
                self._signal_process(proc,signal.SIGKILL)
                proc.waitForFinished(1200)

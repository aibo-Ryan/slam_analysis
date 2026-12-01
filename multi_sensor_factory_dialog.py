"""Operator intake for a new unit using a configured calibration station."""
import copy
import re
from pathlib import Path

from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QWizard, QWizardPage)
from multi_sensor.workflow import schema
from multi_sensor_workflow_inputs import unique_name


class FactoryWizard(QWizard):
    def __init__(self, parent, project, directory):
        super().__init__(parent)
        self.project = project
        self.directory = Path(directory)
        self.slots = []
        self.bindings = {}
        self.destination = None
        self.setWindowTitle('工厂标定')
        self.setButtonText(QWizard.NextButton, '下一步')
        self.setButtonText(QWizard.BackButton, '上一步')
        self.setButtonText(QWizard.FinishButton, '保存并开始标定')
        self.setButtonText(QWizard.CancelButton, '取消')
        self.resize(720, 420)
        page, form = self.page_form('核对本机', '使用已配置的工位项目。输入本机编号，本次录制和标定结果将单独保存。')
        self.unit = QLineEdit()
        form.addRow('设备编号', self.unit)
        self.confirm = QCheckBox('已核对本机相机内参、安装尺寸和标定板，全部录制期间安装固定')
        form.addRow(self.confirm)
        front = schema.automatic_ground_lidar(project)
        pair = project['base']['origin']['midpoint_lidars']
        rear = next((name for name in pair if name != front), '')
        cameras = list(schema.enabled_sensors(project, 'camera'))
        for side, label, lidar in [('front', '前方', front), ('rear', '后方', rear)]:
            page, form = self.page_form('机器人'+label+' · 四孔靶板',
                '将板竖直放在机器人'+label+'约 2 米处，四个二维码面向对应相机。每个姿态停稳后单独录一个包，同时录雷达和相机。')
            known = {r['camera'] for r in project['data']['targets'] if r.get('lidar') == lidar}
            selected = next(iter(known)) if len(known)==1 else ''
            combo = QComboBox()
            combo.addItems(['', *cameras])
            combo.setCurrentText(selected)
            form.addRow('对应相机', combo)
            self.bindings[side] = (lidar, combo)
            for pose, instruction in [('center','正对'), ('left','原地向左转约 30°'), ('right','原地向右转约 30°')]:
                self.add_slot(page, form, label+' · '+instruction, 'targets',
                              dict(id=side+'_'+pose, station_pose=pose, station_label=label+' · '+instruction), side)
        page, form = self.page_form('棋盘与动态录制',
            '棋盘要在每对相机的共同视野内完整可见，变换几个位置。动态包按本工位要求录制，包含转向和俯仰等多方向运动。')
        for group, records in project['data'].items():
            if group == 'targets':
                continue
            for row in records:
                label = '棋盘 · '+' / '.join(row['cameras']) if group == 'surround' else '动态 · '+row['id']
                self.add_slot(page, form, label, group, dict(row), '')
        self.last_page = page

    def page_form(self, title, note):
        page = QWizardPage()
        page.setTitle(title)
        form = QFormLayout(page)
        help_text = QLabel(note)
        help_text.setWordWrap(True)
        form.addRow(help_text)
        self.addPage(page)
        return page, form

    def add_slot(self, page, form, label, group, record, side):
        field = QLineEdit()
        field.setReadOnly(True)
        field.setPlaceholderText('选择本次录制的 bag')
        button = QPushButton('选包…')
        def browse():
            name, _ = QFileDialog.getOpenFileName(self, label, str(self.directory), 'ROS bag (*.bag)')
            if name:
                self.directory = Path(name).parent
                field.setText(name)
                field.setToolTip(name)
        button.clicked.connect(browse)
        row = QHBoxLayout()
        row.addWidget(field)
        row.addWidget(button)
        form.addRow(label, row)
        self.slots.append((page, label, group, record, side, field))

    def validateCurrentPage(self):
        page = self.currentPage()
        if self.currentId() == self.startId():
            if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', self.unit.text().strip()) or self.unit.text().strip() in ('.','..'):
                QMessageBox.warning(self, '填写设备编号', '请输入 1 至 80 位字母、数字、下划线、点或短横线。')
                return False
            if not self.confirm.isChecked():
                QMessageBox.warning(self, '核对本机配置', '请由工位负责人核对本机内参和安装尺寸后勾选确认。')
                return False
        for owner, label, group, record, side, field in self.slots:
            if owner is not page:
                continue
            if side and not self.bindings[side][1].currentText():
                QMessageBox.warning(self, '选择相机', '请选择能看到这块板的相机。')
                return False
            path = Path(field.text())
            if not path.is_file():
                QMessageBox.warning(self, '缺少录制', label+'：请选择这一项的 bag。')
                return False
            if side:
                others = [s[1] for s in self.slots if s[4] and s[5] is not field and s[5].text()
                          and Path(s[5].text()).resolve() == path.resolve()]
                if others:
                    QMessageBox.warning(self, '重复录制', label+' 与 '+others[0]+' 选中了同一文件。请分别选择。')
                    return False
        if page is self.last_page:
            name, _ = QFileDialog.getSaveFileName(self, '保存本机项目', str(self.directory/(self.unit.text().strip()+'.yaml')), '标定项目 (*.yaml)')
            if not name:
                return False
            self.destination = Path(name).resolve()
            if self.destination.exists():
                QMessageBox.warning(self, '项目名已使用', '请给本次标定使用新的文件名，以保留已有项目。')
                return False
        return True

    def result_project(self):
        project = copy.deepcopy(self.project)
        project['robot_id'] = self.unit.text().strip()
        project['output_dir'] = str(self.destination.parent/(self.destination.stem+'_runs'))
        project['installation_continuity']['user_confirmed'] = self.confirm.isChecked()
        project['base']['ground']['front_camera'] = self.bindings['front'][1].currentText()
        project['data'] = dict(surround=[], targets=[], dynamic=[])
        used_ids = {s[3]['id'] for s in self.slots if not s[4]}
        for _, _, group, record, side, field in self.slots:
            row = dict(record, bag=field.text())
            if side:
                lidar, camera = self.bindings[side]
                row.update(id=unique_name('board_'+row['id'], used_ids, 'board'), lidar=lidar, camera=camera.currentText())
                used_ids.add(row['id'])
            project['data'][group].append(row)
        return project

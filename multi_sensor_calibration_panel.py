#!/usr/bin/env python3
"""Tab 12: per-robot workflow, provenance, graph audit and offline delivery."""
import codecs
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml
from PyQt5.QtCore import QProcess, QSettings, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

from multi_sensor.core import load_project, read, write

HERE = Path(__file__).resolve().parent
GUIDE = HERE/'docs/四足机器人多传感器标定手册.md'


class MultiSensorPanel(QWidget):
    sig_tool = pyqtSignal(int)
    sig_bundle = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('wuba', 'analysis_ui')
        self.process = None
        self.last_export = None
        self._after = None
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        root = QVBoxLayout(self)
        note = QLabel('每只机器狗单独建档。复用既有标定页求解，在这里汇总结果、核对链路并导出候选。'
                      '新项目没有旧机外参；导出不会安装配置或启动机器人TF。')
        note.setWordWrap(True)
        root.addWidget(note)
        line = QHBoxLayout()
        self.project = QLineEdit(str(self.settings.value('multi_sensor/project', '')))
        line.addWidget(QLabel('项目'))
        line.addWidget(self.project, 1)
        self._button(line, '打开项目…', self.open_project)
        self._button(line, '新建机器狗…', self.create_project)
        self._button(line, '编辑清单', self.edit_project)
        root.addLayout(line)
        self.summary = QLabel('先新建或打开项目；编辑清单填写序列号、基座定义、话题与IMU方法。')
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        tabs = QTabWidget()
        flow = QWidget(); layout = QVBoxLayout(flow)
        tools = QGroupBox('1. 复用标定与验证工具'); row = QHBoxLayout(tools)
        for label, index in [('相机内参', 6), ('雷视标定', 7), ('双雷达', 5), ('环视标定', 8), ('独立验证', 10), ('TF查看', 9)]:
            b = QPushButton(label); b.clicked.connect(lambda checked=False, i=index: self.sig_tool.emit(i)); row.addWidget(b)
        layout.addWidget(tools)
        inputs = QGroupBox('2. 导入本机结果 / 登记数据'); grid = QGridLayout(inputs)
        self.result = QLineEdit()
        self.kind = QComboBox(); self.kind.addItems(['完整标定结果', 'Tab9环视相对外参', '相机内参'])
        self.camera = QComboBox(); self.camera.addItems(['left', 'right', 'cam0', 'cam1', 'cam2', 'cam3'])
        self.base_equivalent = QCheckBox('源结果基座与本项目的原点、轴完全相同（允许名称不同）')
        grid.addWidget(self.kind, 0, 0); grid.addWidget(self.result, 0, 1)
        b = QPushButton('选择结果…'); b.clicked.connect(lambda: self.pick_file(self.result)); grid.addWidget(b, 0, 2)
        grid.addWidget(self.camera, 1, 0); grid.addWidget(self.base_equivalent, 1, 1)
        b = QPushButton('导入到项目'); b.clicked.connect(self.import_result); grid.addWidget(b, 1, 2)
        self.data = QLineEdit()
        self.role = QComboBox(); self.role.addItems(['calibration', 'validation', 'diagnostic'])
        grid.addWidget(self.role, 2, 0); grid.addWidget(self.data, 2, 1)
        b = QPushButton('选择数据…'); b.clicked.connect(lambda: self.pick_file(self.data)); grid.addWidget(b, 2, 2)
        b = QPushButton('登记数据及SHA256'); b.clicked.connect(self.add_data); grid.addWidget(b, 3, 1)
        b = QPushButton('审计bag时间/字段'); b.clicked.connect(self.audit_bag); grid.addWidget(b, 3, 2)
        layout.addWidget(inputs)
        edges = QGroupBox('3. 添加单条外参（用于雷视、双雷达、IMU和基座连接）'); eg = QGridLayout(edges)
        self.target = QComboBox(); self.source = QComboBox()
        self.edge_id = QLineEdit(); self.edge_id.setPlaceholderText('唯一名称，例如 front_to_base')
        self.method = QLineEdit(); self.method.setPlaceholderText('来源方法，例如 FAST-Calib / mechanical / LI-Init')
        eg.addWidget(QLabel('目标 ← 源'), 0, 0); eg.addWidget(self.target, 0, 1); eg.addWidget(self.source, 0, 2)
        eg.addWidget(self.edge_id, 1, 0); eg.addWidget(self.method, 1, 1)
        self.matrix_text = QTextEdit()
        self.matrix_text.setPlaceholderText('粘贴4×4矩阵，例如 [[1,0,0,0.1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]\n方向 p_target=T_target_source@p_source；平移单位米。')
        self.matrix_text.setMaximumHeight(95)
        eg.addWidget(self.matrix_text, 2, 0, 1, 3)
        b = QPushButton('读取矩阵文件…'); b.clicked.connect(self.pick_matrix); eg.addWidget(b, 1, 2)
        b = QPushButton('保存外参边'); b.clicked.connect(self.save_edge); eg.addWidget(b, 3, 2)
        layout.addWidget(edges)
        actions = QHBoxLayout()
        self.verify = QCheckBox('核对数据和原始结果哈希'); self.verify.setChecked(True); actions.addWidget(self.verify)
        self._button(actions, '审计项目', self.audit_project)
        self.cloud_mode = QComboBox(); self.cloud_mode.addItems(['fused_base', 'front_lidar', 'rear_lidar']); actions.addWidget(self.cloud_mode)
        self._button(actions, '导出交付目录', self.export)
        self._button(actions, '打开导出目录', self.open_export)
        self.cancel = QPushButton('取消任务'); self.cancel.clicked.connect(self.stop); actions.addWidget(self.cancel)
        layout.addLayout(actions)
        self.log = QTextEdit(); self.log.setReadOnly(True); layout.addWidget(self.log, 1)
        tabs.addTab(flow, '项目与链路')
        guide = QTextBrowser(); guide.setOpenExternalLinks(True)
        if GUIDE.exists():
            text = GUIDE.read_text(encoding='utf-8')
            if hasattr(guide, 'setMarkdown'):
                guide.setMarkdown(text)
            else:
                guide.setPlainText(text)
        tabs.addTab(guide, '采集、标定与验收手册')
        root.addWidget(tabs, 1)
        self.refresh()

    @staticmethod
    def _button(layout, text, callback):
        b = QPushButton(text); b.clicked.connect(callback); layout.addWidget(b); return b

    def warn(self, ex):
        QMessageBox.warning(self, '多传感器项目', str(ex))

    def path(self):
        p = Path(self.project.text().strip())
        load_project(p)
        return p.resolve()

    def refresh(self):
        try:
            p = load_project(self.project.text().strip())
            self.summary.setText('设备：%s　基座：%s　传感器：%d　外参边：%d　验证：%s' %
                (p['robot_id'], p['base']['frame_id'], len(p['sensors']), len(p['edges']), p['validation']['status']))
            for box, default in [(self.target, 'base'), (self.source, 'front_lidar')]:
                old = box.currentText(); box.clear(); box.addItems(['base']+list(p['sensors']))
                box.setCurrentText(old if old in ['base']+list(p['sensors']) else default)
            self.settings.setValue('multi_sensor/project', self.project.text().strip())
        except (ValueError, OSError, TypeError):
            pass

    def open_project(self):
        name, _ = QFileDialog.getOpenFileName(self, '打开机器狗项目', str(HERE/'outputs'), '项目 (*.yaml *.yml)')
        if name:
            self.project.setText(name); self.refresh()

    def create_project(self):
        from PyQt5.QtWidgets import QInputDialog
        robot, ok = QInputDialog.getText(self, '设备身份', '机器狗唯一ID，例如 dog_02（不复制旧机外参）')
        if not ok or not robot.strip():
            return
        directory = QFileDialog.getExistingDirectory(self, '选择保存新项目的目录', str(HERE/'outputs'))
        if directory:
            after = lambda: (self.project.setText(str(Path(directory)/'project.yaml')), self.refresh())
            self.run(['init', '--directory', directory, '--robot-id', robot.strip()], after=after)

    def edit_project(self):
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path())))
        except Exception as ex:
            self.warn(ex)

    def pick_file(self, edit):
        name, _ = QFileDialog.getOpenFileName(self, '选择文件', str(Path.home()))
        if name:
            edit.setText(name)

    def import_result(self):
        try:
            path = self.path(); p = load_project(path)
            command = ['import-results', 'import-ring', 'import-intrinsics'][self.kind.currentIndex()]
            args = [command, '--project', str(path), '--source', self.result.text().strip()]
            if command == 'import-intrinsics':
                args += ['--sensor', self.camera.currentText()]
            else:
                args += ['--source-robot-id', p['robot_id']]
            if command == 'import-results' and self.base_equivalent.isChecked():
                args += ['--base-equivalent']
            self.run(args)
        except Exception as ex:
            self.warn(ex)

    def add_data(self):
        try:
            self.run(['add-data', '--project', str(self.path()), '--file', self.data.text().strip(), '--role', self.role.currentText()])
        except Exception as ex:
            self.warn(ex)

    def audit_bag(self):
        try:
            path = self.path()
            out = path.parent/'runs'/('bag_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
            self.run(['audit-bag', '--project', str(path), '--bag', self.data.text().strip(), '--output', str(out)])
        except Exception as ex:
            self.warn(ex)

    def pick_matrix(self):
        name, _ = QFileDialog.getOpenFileName(self, '选择含T_target_source的YAML/JSON')
        if name:
            try:
                self.matrix_text.setPlainText(json.dumps(read(name)['T_target_source']))
            except Exception as ex:
                self.warn(ex)

    def save_edge(self):
        try:
            path = self.path()
            edge_id, method = self.edge_id.text().strip(), self.method.text().strip()
            if not edge_id or not method:
                raise ValueError('请填写外参边名称和来源方法')
            T = yaml.safe_load(self.matrix_text.toPlainText())
            evidence = path.parent/'results'/('edge_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.yaml')
            write(evidence, {'T_target_source': T, 'target': self.target.currentText(), 'source': self.source.currentText(), 'method': method})
            self.run(['add-edge', '--project', str(path), '--id', edge_id, '--target', self.target.currentText(),
                      '--source', self.source.currentText(), '--matrix-file', str(evidence), '--method', method])
        except Exception as ex:
            self.warn(ex)

    def audit_project(self):
        try:
            path = self.path(); out = path.parent/'runs'/('audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
            args = ['audit', '--project', str(path), '--output', str(out)]
            if self.verify.isChecked():
                args.append('--verify-files')
            self.run(args)
        except Exception as ex:
            self.warn(ex)

    def export(self):
        try:
            path = self.path()
            out = path.parent/'exports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            def after():
                self.last_export = out
                self.sig_bundle.emit(str(out/'calibration.yaml'))
            self.run(['export', '--project', str(path), '--output', str(out), '--cloud-mode', self.cloud_mode.currentText()], after=after)
        except Exception as ex:
            self.warn(ex)

    def open_export(self):
        if self.last_export and self.last_export.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_export)))

    def run(self, args, after=None):
        if self.process is not None:
            self.warn('已有任务运行，请等待完成或取消')
            return
        self._after = after
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        proc = QProcess(self)
        self.process = proc
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.setWorkingDirectory(str(HERE))
        proc.readyReadStandardOutput.connect(self.read_output)
        proc.finished.connect(self.finished)
        proc.errorOccurred.connect(self.process_error)
        self.log.append('运行：'+json.dumps(args, ensure_ascii=False))
        proc.start(sys.executable, [str(HERE/'multi_sensor_calibration.py')]+args)

    def read_output(self):
        if self.process:
            text = self._decoder.decode(bytes(self.process.readAllStandardOutput()))
            self.log.moveCursor(self.log.textCursor().End)
            self.log.insertPlainText(text)

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.log.append('启动失败：'+self.process.errorString())
            self.process.deleteLater(); self.process = None; self._after = None

    def finished(self, code, status):
        self.read_output()
        self.log.insertPlainText(self._decoder.decode(b'', final=True))
        callback, self._after = self._after, None
        if self.process:
            self.process.deleteLater()
        self.process = None
        self.log.append('完成，退出码：%d'%code)
        if code == 0 and status == QProcess.NormalExit and callback:
            callback()
        self.refresh()

    def stop(self):
        self._after = None
        if self.process:
            self.process.terminate()

    def shutdown(self):
        self._after = None
        if self.process:
            proc = self.process
            proc.terminate()
            if not proc.waitForFinished(1500):
                proc.kill(); proc.waitForFinished(1000)

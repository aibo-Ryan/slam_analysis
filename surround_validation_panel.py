#!/usr/bin/env python3
"""Tab 11: fixed-calibration, static ground/target validation."""
import codecs
import json
import sys
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QProcess, QSettings, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

HERE = Path(__file__).resolve().parent
PROJECT = Path.home()/'ros_workspace/SurroundCameraCalib'
DEFAULT_CALIBRATION = PROJECT/'deliverables/fusion_percept_calibration_20261020_v0.9.2/config/calibration.yaml'
DEFAULT_BAG = Path.home()/'slam_dataset_home/fusion_percept/融合感知平台环视相机标定验证/2026-10-21-09-20-26.bag'


class SurroundValidationPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('wuba', 'analysis_ui')
        self.process = None
        self.output = None
        self.cancelled = False
        self._log_buffer = ''
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._build()
        self._restore()

    def _build(self):
        root = QVBoxLayout(self)
        note = QLabel('固定已有标定，以地面棋盘检查四环视平面一致性，以圆孔板检查雷视投影。请使用平台与标定板静止的数据。')
        note.setWordWrap(True)
        root.addWidget(note)
        self.inputs = QGroupBox('验证输入')
        grid = QGridLayout(self.inputs)
        self.paths = {}
        for row, (key, label) in enumerate([('bag', '验证 bag'), ('calibration', '完整标定 / Tab9 外参 YAML'), ('output', '结果保存目录')]):
            edit = QLineEdit()
            self.paths[key] = edit
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(edit, row, 1)
            button = QPushButton('浏览…')
            button.clicked.connect(lambda checked=False, key=key: self._pick(key))
            grid.addWidget(button, row, 2)
        topics = QHBoxLayout()
        self.topics = []
        for i in range(4):
            topics.addWidget(QLabel('cam%d' % i))
            edit = QLineEdit('/cam%d/image/compressed' % i)
            self.topics.append(edit)
            topics.addWidget(edit)
        grid.addLayout(topics, 3, 0, 1, 3)
        options = QHBoxLayout()
        self.square = self._spin(1, 1000, 100, ' mm')
        options.addWidget(QLabel('地面格长'))
        options.addWidget(self.square)
        self.patterns = QLineEdit('4x6,5x6,4x5,5x5')
        self.patterns.setToolTip('依次尝试的局部内角点 列×行，以逗号分隔；至少 12 点')
        options.addWidget(QLabel('局部内角点'))
        options.addWidget(self.patterns)
        self.samples = QSpinBox()
        self.samples.setRange(1, 100)
        self.samples.setValue(10)
        options.addWidget(QLabel('雷视采样数'))
        options.addWidget(self.samples)
        self.cam_tol = self._spin(.01, 1000, 5, ' ms')
        options.addWidget(QLabel('相机同步容差'))
        options.addWidget(self.cam_tol)
        grid.addLayout(options, 4, 0, 1, 3)
        lidar = QHBoxLayout()
        self.lidar_enabled = QCheckBox('验证前雷视板')
        self.lidar_enabled.setChecked(True)
        lidar.addWidget(self.lidar_enabled)
        self.lidar_topic = QLineEdit('/front_up/rslidar_points')
        lidar.addWidget(self.lidar_topic)
        self.lidar_frame = QComboBox()
        self.lidar_frame.setEditable(True)
        self.lidar_frame.addItems(['lidar_front_legacy', 'lidar_front_native', 'label_flu', 'lidar_front', 'lidar_rear'])
        self.lidar_frame.setToolTip('必须对应点云实际发布坐标；不能再重复套用安装变换')
        lidar.addWidget(QLabel('点云坐标配置'))
        lidar.addWidget(self.lidar_frame)
        self.board_camera = QComboBox()
        self.board_camera.addItems(['cam3', 'cam0', 'cam1', 'cam2'])
        lidar.addWidget(QLabel('看板相机'))
        lidar.addWidget(self.board_camera)
        grid.addLayout(lidar, 5, 0, 1, 3)
        dimensions = QHBoxLayout()
        self.dimensions = {}
        for key, label, default in [('marker_size', '码边长', 160), ('marker_span_x', '码中心横距', 1100),
                                    ('marker_span_y', '码中心纵距', 700), ('hole_span_x', '孔中心横距', 489), ('hole_span_y', '孔中心纵距', 385)]:
            dimensions.addWidget(QLabel(label))
            spin = self._spin(1, 5000, default, ' mm')
            self.dimensions[key] = spin
            dimensions.addWidget(spin)
        grid.addLayout(dimensions, 6, 0, 1, 3)
        timing = QHBoxLayout()
        self.board_confirmed = QCheckBox('已确认本次圆孔板尺寸')
        timing.addWidget(self.board_confirmed)
        self.accumulation = self._spin(0, 1, .2, ' s', 3)
        timing.addWidget(QLabel('静态累计 ±'))
        timing.addWidget(self.accumulation)
        self.lidar_tol = self._spin(1, 2000, 100, ' ms')
        timing.addWidget(QLabel('雷视 header 容差'))
        timing.addWidget(self.lidar_tol)
        timing.addStretch()
        grid.addLayout(timing, 7, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        root.addWidget(self.inputs)
        actions = QHBoxLayout()
        self.start_button = QPushButton('开始验证')
        self.start_button.clicked.connect(self.start)
        actions.addWidget(self.start_button)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        actions.addWidget(self.cancel_button)
        load = QPushButton('加载已有结果…')
        load.clicked.connect(self.load_existing)
        actions.addWidget(load)
        self.open_report_button = QPushButton('打开完整报告')
        self.open_report_button.setEnabled(False)
        self.open_report_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output/'验证报告.html'))))
        actions.addWidget(self.open_report_button)
        self.open_folder_button = QPushButton('打开结果目录')
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))))
        actions.addWidget(self.open_folder_button)
        root.addLayout(actions)
        self.status = QLabel('等待验证；地面格长默认 100 mm。计算结束不代表标定通过。')
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        split = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        split.addWidget(self.console)
        self.results = QTabWidget()
        self.summary = QTextBrowser()
        self.summary.setOpenExternalLinks(True)
        self.results.addTab(self.summary, '指标与说明')
        split.addWidget(self.results)
        split.setSizes([400, 1000])
        root.addWidget(split, 1)

    @staticmethod
    def _spin(low, high, value, suffix, decimals=2):
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(low, high)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _restore(self):
        defaults = dict(bag=str(DEFAULT_BAG) if DEFAULT_BAG.is_file() else '',
                        calibration=str(DEFAULT_CALIBRATION) if DEFAULT_CALIBRATION.is_file() else '',
                        output=str(HERE/'outputs/surround_validation'))
        for key, edit in self.paths.items():
            edit.setText(self.settings.value('validation/'+key, defaults[key]))
        for key, widget in self._values().items():
            saved = self.settings.value('validation/'+key, None)
            if saved is None:
                continue
            if isinstance(widget, QCheckBox):
                widget.setChecked(str(saved).lower() in ('true', '1'))
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(float(saved) if isinstance(widget, QDoubleSpinBox) else int(saved))
            elif isinstance(widget, QComboBox):
                widget.setCurrentText(str(saved))
            else:
                widget.setText(str(saved))

    def _values(self):
        values = dict(square_mm=self.square, patterns=self.patterns, samples=self.samples,
                      camera_tolerance_ms=self.cam_tol, lidar_enabled=self.lidar_enabled,
                      lidar_topic=self.lidar_topic, lidar_frame=self.lidar_frame,
                      board_camera=self.board_camera, board_confirmed=self.board_confirmed,
                      accumulation_s=self.accumulation, lidar_tolerance_ms=self.lidar_tol)
        values.update(self.dimensions)
        values.update({'topic%d' % i: edit for i, edit in enumerate(self.topics)})
        return values

    def _remember(self):
        for key, edit in self.paths.items():
            self.settings.setValue('validation/'+key, edit.text())
        for key, widget in self._values().items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                value = widget.value()
            elif isinstance(widget, QComboBox):
                value = widget.currentText()
            else:
                value = widget.text()
            self.settings.setValue('validation/'+key, value)

    def _pick(self, key):
        if key == 'output':
            path = QFileDialog.getExistingDirectory(self, '选择结果保存目录', self.paths[key].text())
        else:
            path, _ = QFileDialog.getOpenFileName(self, '选择验证输入', self.paths[key].text(),
                'ROS bag (*.bag)' if key == 'bag' else '标定文件 (*.yaml *.yml *.json)')
        if path:
            self.paths[key].setText(path)

    def make_config(self, output):
        from surround_validation import Calibration
        for key in ('bag', 'calibration'):
            if not Path(self.paths[key].text().strip()).is_file():
                raise ValueError('请选择有效的 ' + key + ' 文件')
        calib = Calibration(self.paths['calibration'].text().strip())
        patterns = []
        try:
            for item in self.patterns.text().replace('×', 'x').split(','):
                cols, rows = map(int, item.lower().strip().split('x'))
                if min(cols, rows) < 2 or cols*rows < 12 or max(cols, rows) > 30:
                    raise ValueError()
                patterns.append([cols, rows])
        except ValueError:
            raise ValueError('局部内角点请填写如 4x6,5x6；每组至少 12 点，行列 2–30')
        source = self.lidar_frame.currentText().strip()
        if self.lidar_enabled.isChecked() and source not in calib.frames:
            raise ValueError('标定文件缺少雷达坐标配置 ' + source + '；仅验证 Tab9 环视结果时请取消雷视板验证')
        topics = [edit.text().strip() for edit in self.topics]
        if len(set(topics)) != 4 or any(not t for t in topics):
            raise ValueError('需要四个不同的环视图像话题')
        if not self.lidar_topic.text().strip():
            raise ValueError('请填写雷达话题')
        return dict(bag=self.paths['bag'].text().strip(), calibration=self.paths['calibration'].text().strip(),
            output=str(output), camera_topics=topics, square_m=self.square.value()/1000,
            patterns=patterns, samples=self.samples.value(), camera_tolerance_ms=self.cam_tol.value(),
            lidar_enabled=self.lidar_enabled.isChecked(), lidar_topic=self.lidar_topic.text().strip(),
            lidar_frame=source, board_camera=self.board_camera.currentText(),
            board_confirmed=self.board_confirmed.isChecked(), accumulation_s=self.accumulation.value(),
            lidar_tolerance_ms=self.lidar_tol.value(), **{key: spin.value()/1000 for key, spin in self.dimensions.items()})

    def start(self):
        if self.process is not None:
            return
        try:
            base = self.paths['output'].text().strip()
            if not base:
                raise ValueError('请选择结果保存目录')
            output = Path(base)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            config = self.make_config(output)
            output.mkdir(parents=True, exist_ok=False)
            path = output/'run_config.json'
            path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, '环视/雷视验证', str(exc))
            return
        self._remember()
        self.output = output
        self.cancelled = False
        self.console.clear()
        self._log_buffer = ''
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.inputs.setEnabled(False)
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.open_report_button.setEnabled(False)
        self.open_folder_button.setEnabled(True)
        self.status.setText('正在后台验证…')
        process = QProcess(self)
        self.process = process
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._read_log)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._error)
        process.start(sys.executable, ['-u', str(HERE/'surround_validation.py'), '--config', str(path)])

    def _read_log(self):
        if self.process is not None:
            chunk = self._decoder.decode(bytes(self.process.readAllStandardOutput()))
            with (self.output/'validation.log').open('a', encoding='utf-8') as stream:
                stream.write(chunk)
            self._log_buffer += chunk
            while '\n' in self._log_buffer:
                line, self._log_buffer = self._log_buffer.split('\n', 1)
                self.console.append(line)

    def cancel(self):
        if self.process is not None:
            self.cancelled = True
            self.status.setText('正在取消…')
            self.cancel_button.setEnabled(False)
            self.process.kill()

    def _error(self, error):
        if error == QProcess.FailedToStart:
            self.console.append(self.process.errorString())
            self._finished(-1, QProcess.CrashExit)

    def _finished(self, code, exit_status):
        if self.process is None:
            return
        self._read_log()
        self._log_buffer += self._decoder.decode(b'', final=True)
        if self._log_buffer:
            self.console.append(self._log_buffer)
            self._log_buffer = ''
        self.process.deleteLater()
        self.process = None
        self.inputs.setEnabled(True)
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self.cancelled:
            self.status.setText('已取消；未完成的运行目录保留日志及部分图像')
        elif code != 0:
            self.status.setText('验证失败，详情见日志；输入标定未修改')
        else:
            try:
                self.show_result(self.output)
            except (ValueError, OSError, KeyError) as exc:
                self.status.setText('结果读取失败：' + str(exc))

    def load_existing(self):
        if self.process is not None:
            return
        path = QFileDialog.getExistingDirectory(self, '选择含 result.json 的验证结果目录', str(self.output or HERE/'outputs'))
        if path:
            try:
                self.show_result(Path(path))
            except (ValueError, OSError, KeyError) as exc:
                QMessageBox.warning(self, '验证结果', str(exc))

    def show_result(self, directory):
        data = json.loads((directory/'result.json').read_text(encoding='utf-8'))
        self.output = directory
        while self.results.count() > 1:
            widget = self.results.widget(1)
            self.results.removeTab(1)
            widget.deleteLater()
        report_text = (directory/'验证报告.md').read_text(encoding='utf-8')
        try:
            import markdown
            self.summary.setHtml(markdown.markdown(report_text, extensions=['tables']))
        except ImportError:
            self.summary.setPlainText(report_text)
        for name in data['previews']:
            path = (directory/name).resolve()
            if path.parent != directory.resolve():
                continue
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                continue
            label = QLabel()
            label.setPixmap(pixmap.scaledToWidth(min(1100, pixmap.width()), Qt.SmoothTransformation))
            scroll = QScrollArea()
            scroll.setWidget(label)
            self.results.addTab(scroll, {'surround_bev.jpg': '环视俯视图', 'surround_bev_individual.jpg': '分相机俯视图', 'front_board_overlay.jpg': '雷视投影图'}.get(name, name))
        self.status.setText('验证计算结束（%s），地面 %d/4 相机，雷视 %d 个有效窗口；请查看指标判断一致性。' %
                            (data['status'], len(data['ground']), len(data['board'])))
        self.open_report_button.setEnabled((directory/'验证报告.html').is_file())
        self.open_folder_button.setEnabled(True)

    def shutdown(self):
        if self.process is not None:
            self.cancelled = True
            self.process.kill()
            self.process.waitForFinished(3000)

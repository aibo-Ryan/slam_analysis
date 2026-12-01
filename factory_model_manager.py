#!/usr/bin/python3
"""Standalone editor for factory calibration models and assembly records."""
import sys
from collections import Counter
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QBrush, QPalette, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from multi_sensor import factory as f
from multi_sensor_workflow_inputs import BagTopicsDialog, unique_name


def numbers(s):
    return [float(x) for x in s.replace('，',',').split(',')] if s.strip() else None


def display(v):
    return ', '.join('%g'%x for x in v) if v is not None else ''


class Manager(QMainWindow):
    def __init__(self,root=f.ROOT):
        super().__init__()
        self.root=root
        self.directory=str(root.parent)
        self.setWindowTitle('工厂标定 · 型号管理')
        self.resize(1100,700)
        body=QWidget()
        layout=QVBoxLayout(body)
        self.setCentralWidget(body)
        bar=QHBoxLayout()
        layout.addLayout(bar)
        self.catalog=QComboBox()
        bar.addWidget(self.catalog,1)
        self.button(bar,'载入型号',self.load)
        self.button(bar,'复制为新型号',self.duplicate)
        self.button(bar,'新建型号',lambda:self.show_model(f.new_model()))
        self.button(bar,'检查并发布版本',self.publish)
        self.tabs=QTabWidget()
        layout.addWidget(self.tabs)
        form=QFormLayout(self.page('型号信息'))
        self.code=QLineEdit()
        self.name=QLineEdit()
        form.addRow('型号编码',self.code)
        form.addRow('铭牌名称',self.name)
        self.photo=self.path_row(form,'型号识别图（可选）',False)
        self.library=self.path_row(form,'品牌与序列号内参库',True)
        form.addRow(QLabel('内参命名示例：品牌A__SN00123.txt。支持 TXT、YAML、JSON。'))
        mounts=QVBoxLayout(self.page('机械安装与话题'))
        mounts.addWidget(QLabel('安装位置统一从同一个图纸基准点量取，单位为毫米。X 向狗头为正，Y 向狗左为正，Z 向上为正。'))
        self.table=QTableWidget(len(f.LABELS),8)
        self.table.setHorizontalHeaderLabels(['安装位','ROS 话题','输出 frame（自动）','X 前后','Y 左右','Z 上下',
                                              '雷达输入坐标','雷达原点在输入系 XYZ (mm)'])
        self.table.horizontalHeaderItem(2).setToolTip(
            '优先使用样例 bag 消息里的 frame_id。缺少可用的唯一名称时，按话题生成。')
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        mounts.addWidget(self.table)
        self.button(mounts,'从样例 bag 选择当前安装位的话题',self.bind_topic)
        self.anchor_boxes={}
        anchorbar=QHBoxLayout()
        mounts.addLayout(anchorbar)
        anchorbar.addWidget(QLabel('图纸定位用相机光心'))
        for slot in f.CAMERAS:
            self.anchor_boxes[slot]=QCheckBox(f.LABELS[slot])
            anchorbar.addWidget(self.anchor_boxes[slot])
            self.anchor_boxes[slot].toggled.connect(self.update_position_fields)
        self.use_mean=QCheckBox('直接填写所选光心的平均坐标')
        self.use_mean.toggled.connect(self.update_position_fields)
        mounts.addWidget(self.use_mean)
        self.mean=QLineEdit()
        self.mean.setPlaceholderText('图纸给出的光心平均坐标 X, Y, Z (mm)')
        mounts.addWidget(self.mean)
        board=QFormLayout(self.page('采集组合与标定板'))
        self.pairs=[]
        for a,b in f.PAIRS:
            check=QCheckBox(f.LABELS[a]+' + '+f.LABELS[b])
            self.pairs.append(check)
            board.addRow('棋盘组合',check)
        board.addRow(QLabel('前、后雷视摆板分别绑定至“前雷达 + 前相机”和“后雷达 + 后相机”。'))
        labels=dict(cols='棋盘内角点列数',rows='棋盘内角点行数',square_size_m='棋盘格边长 (mm)',
                    marker_size='二维码边长 (mm)',delta_width_qr_center='二维码中心横距 (mm)',
                    delta_height_qr_center='二维码中心纵距 (mm)',delta_width_circles='圆孔中心横距 (mm)',
                    delta_height_circles='圆孔中心纵距 (mm)',circle_radius='圆孔半径 (mm)',
                    marker_ids='二维码 ID（左上、右上、左下、右下）',aruco_dictionary='二维码字典')
        self.sources={}
        bar=QHBoxLayout()
        for slot in list(f.LABELS)[:-1]:
            self.sources[slot]=QCheckBox(f.LABELS[slot])
            bar.addWidget(self.sources[slot])
        board.addRow('IMU 朝向的运动来源',bar)
        self.board_fields={}
        for group,vals in f.new_model()['boards'].items():
            for key in vals:
                edit=QLineEdit()
                self.board_fields[group,key]=edit
                board.addRow(labels[key],edit)
        assembly=QVBoxLayout(self.page('装配清单'))
        machine=QHBoxLayout()
        assembly.addLayout(machine)
        machine.addWidget(QLabel('型号'))
        self.assembly_model=QComboBox()
        machine.addWidget(self.assembly_model,1)
        self.assembly_unit=QLineEdit()
        self.assembly_unit.setPlaceholderText('机身编号')
        machine.addWidget(self.assembly_unit)
        add_unit=self.button(machine,'添加本机',self.add_assembly_unit)
        self.assembly_unit.returnPressed.connect(add_unit.click)
        self.assembly_table=QTableWidget(0,len(f.HEADERS))
        self.assembly_table.setHorizontalHeaderLabels(f.HEADERS)
        self.assembly_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        assembly.addWidget(self.assembly_table,1)
        actions=QHBoxLayout()
        assembly.addLayout(actions)
        self.button(actions,'打开 CSV…',self.open_assembly_csv)
        self.button(actions,'删除所选行',self.delete_assembly_rows)
        actions.addStretch()
        self.button(actions,'保存 CSV…',self.save_assembly_csv)
        self.button(actions,'登记到工位',self.register_assembly)
        self.assembly_path=None
        self.saved_assembly_rows=[]
        self.status=QLabel()
        layout.addWidget(self.status)
        self.refresh()
        self.show_model(f.new_model())
        self.table.itemChanged.connect(self.topic_changed)
        self.catalog.currentIndexChanged.connect(self.select_assembly_model)

    def page(self,title):
        page=QWidget()
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        self.tabs.addTab(scroll,title)
        return page

    def button(self,layout,label,func):
        button=QPushButton(label)
        def invoke():
            try:
                func()
            except Exception as exc:
                QMessageBox.warning(self,'请检查配置',str(exc))
        button.clicked.connect(invoke)
        layout.addWidget(button)
        return button

    def path_row(self,form,title,directory):
        bar=QHBoxLayout()
        edit=QLineEdit()
        bar.addWidget(edit)
        def browse():
            path=(QFileDialog.getExistingDirectory(self,title,self.directory) if directory else
                  QFileDialog.getOpenFileName(self,title,self.directory,'图片 (*.jpg *.jpeg *.png)')[0])
            if path:
                edit.setText(path)
                self.directory=str(Path(path) if directory else Path(path).parent)
        self.button(bar,'选择…',browse)
        form.addRow(title,bar)
        return edit

    def refresh(self):
        selected=self.catalog.currentData()
        self.published_models=f.models(self.root)
        with QSignalBlocker(self.catalog):
            self.catalog.clear()
            for code,model in self.published_models.items():
                self.catalog.addItem('%s  ·  %s  ·  v%d'%(code,model['name'],model['version']),code)
            self.catalog.setCurrentIndex(max(0,self.catalog.findData(selected)))
        self.fill_assembly_models(self.assembly_model,self.catalog.currentData())
        for row in range(self.assembly_table.rowCount()):
            combo=self.assembly_table.cellWidget(row,1)
            self.fill_assembly_models(combo,combo.currentData())

    def fill_assembly_models(self,combo,selected):
        combo.clear()
        combo.addItem('选择已发布型号','')
        for code,model in self.published_models.items():
            combo.addItem('%s  ·  %s'%(code,model['name']),code)
        if selected and selected not in self.published_models:
            combo.addItem(selected+'（未发布）',selected)
        combo.setCurrentIndex(max(0,combo.findData(selected)))

    def select_assembly_model(self):
        self.assembly_model.setCurrentIndex(max(0,self.assembly_model.findData(self.catalog.currentData())))

    def load(self):
        if self.catalog.currentData():
            self.show_model(f.models(self.root)[self.catalog.currentData()])

    def duplicate(self):
        self.load()
        self.code.clear()
        self.code.setFocus()
        self.status.setText('输入新型号编码和名称后发布。')

    def set_cell_enabled(self,cell,enabled):
        flags=cell.flags()
        edit_flags=Qt.ItemIsEnabled | Qt.ItemIsEditable | Qt.ItemIsSelectable
        cell.setFlags(flags | edit_flags if enabled else flags & ~edit_flags)
        background=QBrush() if enabled else self.table.palette().brush(QPalette.Disabled,QPalette.Window)
        cell.setBackground(background)

    def update_position_fields(self):
        anchors=[slot for slot,box in self.anchor_boxes.items() if box.isChecked()]
        self.use_mean.setEnabled(bool(anchors))
        use_mean=bool(anchors) and self.use_mean.isChecked()
        self.mean.setEnabled(use_mean)
        for i,slot in enumerate(f.LABELS):
            editable=slot=='imu' or (slot in anchors and not use_mean)
            for col in (3,4,5):
                self.set_cell_enabled(self.table.item(i,col),editable)

    def update_lidar_origin(self,row):
        cell=self.table.item(row,7)
        transformed=self.table.cellWidget(row,6).currentData()=='driver_transformed'
        if transformed:
            cell.setText(cell.data(Qt.UserRole) or '')
        else:
            if cell.flags() & Qt.ItemIsEditable:
                cell.setData(Qt.UserRole,cell.text())
            cell.setText('0, 0, 0')
        self.set_cell_enabled(cell,transformed)

    def show_model(self,m):
        self.loaded_mounts=m['mounts']
        for key,edit in [('code',self.code),('name',self.name),('photo',self.photo),('library',self.library)]:
            edit.setText(m[key])
        with QSignalBlocker(self.table):
            for i,(slot,label) in enumerate(f.LABELS.items()):
                mount=m['mounts'][slot]
                kind=slot.split('_')[-1]
                xyz=mount.get('xyz_mm') or ['']*3
                for j,val in enumerate([label+(' 测量中心' if kind=='imu' else ' 光心' if kind=='camera' else ' 原点'),
                                         mount['topic'],'',*xyz,'',display(mount['native_origin_mm']) if kind=='lidar' else '']):
                    cell=QTableWidgetItem(str(val))
                    if j in (0,2):
                        cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                    if j==2:
                        cell.setBackground(self.table.palette().brush(QPalette.Disabled,QPalette.Window))
                    if j==1 and 'message_frame_ids' in mount:
                        cell.setData(Qt.UserRole, dict(topic=mount['topic'], frame_ids=mount['message_frame_ids'],
                                                       shared=mount.get('message_frame_shared',False)))
                    if j>=6 and kind!='lidar':
                        self.set_cell_enabled(cell,False)
                    self.table.setItem(i,j,cell)
                if kind=='lidar':
                    box=QComboBox()
                    box.addItem('原生点云','native')
                    box.addItem('驱动已变换','driver_transformed')
                    box.setCurrentIndex(box.findData(mount['input_coordinates']))
                    self.table.setCellWidget(i,6,box)
                    origin=self.table.item(i,7)
                    if mount['input_coordinates']=='driver_transformed':
                        origin.setData(Qt.UserRole,origin.text())
                    self.set_cell_enabled(origin,False)
                    self.update_lidar_origin(i)
                    box.currentIndexChanged.connect(lambda _,row=i:self.update_lidar_origin(row))
        self.update_output_frames()
        for slot,box in self.anchor_boxes.items():
            box.setChecked(slot in m['anchors'])
        self.mean.setText(display(m.get('anchor_mean_mm')))
        self.use_mean.setChecked(m.get('anchor_mean_mm') is not None)
        self.update_position_fields()
        for slot,box in self.sources.items():
            box.setChecked(slot in m.get('motion_sources',f.CAMERAS))
        for pair,box in zip(f.PAIRS,self.pairs):
            box.setChecked(list(pair) in [list(p) for p in m['pairs']])
        for (group,key),edit in self.board_fields.items():
            v=m['boards'][group][key]
            edit.setText(display(v) if isinstance(v,list) else str(v if not isinstance(v,float) else round(v*1000,6)))
        self.status.setText('填写 IMU 测量中心与定位相机的图纸尺寸，再发布型号。')

    def topic_changed(self, item):
        if item.column()==1:
            self.update_output_frames()

    def topic_bindings(self):
        bindings = {}
        message_names = {}
        message_counts = Counter()
        for row, slot in enumerate(f.LABELS):
            topic_cell = self.table.item(row,1)
            topic = topic_cell.text().strip()
            binding = bindings[slot] = dict(topic=topic, frame='')
            if not topic:
                continue
            sample = topic_cell.data(Qt.UserRole)
            previous = self.loaded_mounts[slot]
            if sample and sample['topic']==topic:
                binding['message_frame_ids'] = sample['frame_ids']
                names = {frame.strip('/') for frame in sample['frame_ids']}
                message_counts.update(name for name in names if name and not any(c.isspace() for c in name))
                if sample['shared']:
                    binding['message_frame_shared'] = True
                elif len(names)==1:
                    message_names[slot] = next(iter(names))
            elif 'message_frame_ids' not in previous and previous['topic']==topic and previous['frame']:
                binding['frame'] = previous['frame']
            else:
                binding['message_frame_ids'] = []

        used = {f.schema.new_project()['base']['frame_id']}
        used.update(binding['frame'] for binding in bindings.values() if binding['frame'])
        for slot, name in message_names.items():
            if message_counts[name]==1 and name not in used:
                bindings[slot]['frame'] = name
                used.add(name)

        # Reserve all observed names so an alias cannot impersonate a shared frame.
        used.update(message_counts)
        for slot, binding in bindings.items():
            if binding['topic'] and not binding['frame']:
                binding['frame'] = unique_name(binding['topic']+'_frame', used, slot+'_frame')
                used.add(binding['frame'])
        return bindings

    def update_output_frames(self):
        for row, binding in enumerate(self.topic_bindings().values()):
            cell = self.table.item(row,2)
            cell.setText(binding['frame'])
            observed = binding.get('message_frame_ids')
            if not binding['topic']:
                note = '选择话题后自动填写。'
            elif observed is None:
                note = '沿用已发布型号的输出 frame。可从样例 bag 重新绑定话题。'
            elif not observed:
                note = '按话题生成。可从样例 bag 读取消息 frame_id。'
            else:
                names = '、'.join(frame or '（空）' for frame in observed)
                note = '消息里的 header.frame_id 为 '+names+'。'
                if binding.get('message_frame_shared'):
                    note += '样例 bag 中有重名，已按话题生成唯一输出 frame。'
                elif {frame.strip('/') for frame in observed}!={binding['frame']}:
                    note += '已按话题生成唯一输出 frame。'
            cell.setToolTip(note)

    def bind_topic(self):
        i=self.table.currentRow()
        if i<0:
            raise ValueError('请先选择安装位。')
        path,_=QFileDialog.getOpenFileName(self,'选择样例 bag',self.directory,'ROS bag (*.bag)')
        if not path:return
        self.directory=str(Path(path).parent)
        dialog=BagTopicsDialog(self,path,Path(__file__).parent,{},True,single_topic=True)
        records=dialog.selected_records() if dialog.exec_() else []
        bag_records=dialog.records
        dialog.deleteLater()
        if not records:
            return
        rec=records[0]
        kind=list(f.LABELS)[i].split('_')[-1]
        if rec['kind']!=kind:
            raise ValueError('所选话题类型与安装位不符。')
        names={frame.strip('/') for frame in rec['frame_ids']} - {''}
        shared=any(names.intersection(frame.strip('/') for frame in other['frame_ids'])
                   for other in bag_records if other['topic']!=rec['topic'])
        topic_cell=self.table.item(i,1)
        with QSignalBlocker(self.table):
            topic_cell.setData(Qt.UserRole, dict(topic=rec['topic'], frame_ids=rec['frame_ids'], shared=shared))
            topic_cell.setText(rec['topic'])
        self.update_output_frames()

    def publish(self):
        m=f.new_model()
        for key in ['code','name','photo','library']:
            m[key]=getattr(self,key).text().strip()
        if m['photo'] and QPixmap(m['photo']).isNull():
            raise ValueError('型号图片无法打开。')
        bindings=self.topic_bindings()
        for i,slot in enumerate(f.LABELS):
            mount=m['mounts'][slot]
            mount.update(bindings[slot])
            if self.table.item(i,3).flags() & Qt.ItemIsEditable:
                try:
                    mount['xyz_mm']=[float(self.table.item(i,col).text()) for col in (3,4,5)]
                except ValueError:
                    raise ValueError('请填写'+f.LABELS[slot]+'的 X、Y、Z 三个毫米数。')
            else:
                mount['xyz_mm']=self.loaded_mounts[slot].get('xyz_mm')
            if slot.endswith('lidar'):
                mount['input_coordinates']=self.table.cellWidget(i,6).currentData()
                if mount['input_coordinates']=='driver_transformed':
                    mount['native_origin_mm']=numbers(self.table.item(i,7).text())
        m['motion_sources']=[slot for slot,box in self.sources.items() if box.isChecked()]
        m.update(anchors=[s for s,b in self.anchor_boxes.items() if b.isChecked()],anchor_mean_mm=None,
                 pairs=[p for p,b in zip(f.PAIRS,self.pairs) if b.isChecked()])
        if self.mean.isEnabled():
            m['anchor_mean_mm']=numbers(self.mean.text())
            if len(m['anchor_mean_mm'] or [])!=3:
                raise ValueError('请填写所选光心的平均坐标 X、Y、Z。')
        for (g,k),edit in self.board_fields.items():
            text=edit.text().strip()
            if k=='marker_ids':v=[int(i) for i in text.replace('，',',').split(',')]
            elif k=='aruco_dictionary':v=text
            elif k in ('rows','cols'):v=int(text)
            else:v=float(text)/1000
            m['boards'][g][k]=v
        model=f.publish(self.root,m)
        self.refresh()
        self.show_model(model)
        self.catalog.setCurrentIndex(self.catalog.findData(model['code']))
        self.status.setText('已发布 %s · v%d。新任务会读取此版本。'%(m['code'],model['version']))

    def append_assembly_row(self,unit,code,position,brand='',serial=''):
        table=self.assembly_table
        row=table.rowCount()
        table.insertRow(row)
        for column,value in ((0,unit),(3,brand),(4,serial)):
            table.setItem(row,column,QTableWidgetItem(value))
        model=QComboBox()
        self.fill_assembly_models(model,code)
        table.setCellWidget(row,1,model)
        slot=QComboBox()
        slot.addItem('选择安装位','')
        for camera in f.CAMERAS:
            slot.addItem(f.LABELS[camera],f.LABELS[camera])
        position=f.LABELS[position] if position in f.CAMERAS else position
        if slot.findData(position)<0:
            slot.addItem(position+'（未知安装位）',position)
        slot.setCurrentIndex(slot.findData(position))
        table.setCellWidget(row,2,slot)

    def add_assembly_unit(self):
        code=self.assembly_model.currentData()
        if not code:
            raise ValueError('先发布并选择本机型号。')
        unit=f.identifier(self.assembly_unit.text().strip(),'机身编号')
        if any(row[0]==unit for row in self.assembly_rows()):
            raise ValueError('表格中已有机身编号「'+unit+'」，请直接编辑对应行。')
        first=self.assembly_table.rowCount()
        for slot in f.CAMERAS:
            self.append_assembly_row(unit,code,f.LABELS[slot])
        self.assembly_unit.clear()
        self.assembly_table.setCurrentCell(first,3)
        self.assembly_table.editItem(self.assembly_table.item(first,3))
        self.status.setText('已添加前、后、左、右相机四行。请填写相机品牌和序列号。')

    def delete_assembly_rows(self):
        rows={index.row() for index in self.assembly_table.selectedIndexes()}
        for row in sorted(rows,reverse=True):
            self.assembly_table.removeRow(row)

    def assembly_rows(self):
        table=self.assembly_table
        return [
            (table.item(row,0).text().strip(),
             table.cellWidget(row,1).currentData(),
             table.cellWidget(row,2).currentData(),
             table.item(row,3).text().strip(),
             table.item(row,4).text().strip())
            for row in range(table.rowCount())
        ]

    def open_assembly_csv(self):
        path,_=QFileDialog.getOpenFileName(self,'打开装配清单',self.directory,'CSV (*.csv)')
        if not path:
            return
        rows=f.read_assembly_csv(path)
        if self.assembly_rows()!=self.saved_assembly_rows:
            choice=QMessageBox.question(self,'打开装配清单','当前表格有未保存修改。用所选 CSV 替换表格吗？')
            if choice!=QMessageBox.Yes:
                return
        self.assembly_table.setRowCount(0)
        for row in rows:
            self.append_assembly_row(*(value.strip() for value in row))
        self.assembly_path=Path(path)
        self.directory=str(self.assembly_path.parent)
        self.saved_assembly_rows=self.assembly_rows()
        self.status.setText('已打开 %d 行装配记录。'%len(rows))

    def save_assembly_csv(self):
        rows=self.assembly_rows()
        if not rows:
            raise ValueError('请先在表格中添加装配记录。')
        default=self.assembly_path or Path(self.directory)/'装配清单.csv'
        path,_=QFileDialog.getSaveFileName(self,'保存装配清单',str(default),'CSV (*.csv)')
        if path:
            f.save_assembly_csv(path,rows)
            self.assembly_path=Path(path)
            self.directory=str(self.assembly_path.parent)
            self.saved_assembly_rows=rows
            self.status.setText('已保存 '+str(self.assembly_path))

    def register_assembly(self):
        count=f.register_assembly(self.root,self.assembly_rows())
        self.status.setText('已核对内参并更新 %d 台机器的装配记录。'%count)


if __name__=='__main__':
    app=QApplication(sys.argv)
    window=Manager()
    window.show()
    sys.exit(app.exec_())

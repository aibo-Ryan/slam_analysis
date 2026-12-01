"""Operator-facing Qt station; model editing is a separate application."""
import base64
import copy
import json
import os
import signal
import sys
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from multi_sensor import factory as f
from multi_sensor.workflow.common import read

HERE=Path(__file__).resolve().parent
STAGES=dict(inputs='正在核对本机数据',spatial='正在标定相机和雷达，提取前雷达地面',
            dynamic='正在分析机身运动',imu='正在计算 IMU 安装朝向',verify='正在验证标定结果',export='正在保存 calibration.yaml')


def delivered_calibration(delivery):
    if not delivery:
        return None
    folder = Path(delivery)
    paths = (folder/'calibration.yaml', folder/'config/calibration.yaml')
    return next((path for path in paths if path.is_file()), None)


def button(layout,title,callback):
    b=QPushButton(title)
    b.clicked.connect(lambda:callback())
    layout.addWidget(b)
    return b


class BoardDiagram(QWidget):
    def __init__(self,row):
        super().__init__()
        self.row=row
        self.setFixedHeight(104)

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(),QColor('#eff5f4'))
        p.translate(self.width()/2,52)
        rear=self.row['lidar']=='rear_lidar'
        sign=-1 if rear else 1
        p.setPen(QColor('#244344'))
        p.drawRoundedRect(-32,-16,64,32,8,8)
        p.drawText(-32,-16,64,32,Qt.AlignCenter,'机身')
        p.drawText(34,-12,38,24,Qt.AlignCenter,'狗头')
        p.drawText(-74,-12,38,24,Qt.AlignCenter,'狗尾')
        x=sign*155
        p.drawText(min(x,-35) if rear else 68,16,95,21,Qt.AlignCenter,'约 2 米')
        p.translate(x,0)
        p.rotate(dict(center=0,left=-30,right=30)[self.row['station_pose']])
        p.setPen(QPen(QColor('#157667'),5))
        p.drawLine(0,-30,0,30)
        p.end()


class Station(QWidget):
    sig_bundle=pyqtSignal(str)

    def __init__(self,parent=None,root=f.ROOT):
        super().__init__(parent)
        self.root=Path(root)
        self.job=None
        self.proc=None
        self.recorder=None
        self.monitor=None
        self.directory=str(self.root.parent)
        self.body=None
        self.layout_=QVBoxLayout(self)
        self.layout_.setContentsMargins(24,16,24,16)
        self.setStyleSheet('QPushButton { padding: 6px 14px; } QListWidget::item {padding: 5px;}')
        self.home()

    def page(self,title):
        if self.body:
            self.layout_.removeWidget(self.body)
            self.body.hide()
            self.body.deleteLater()
        self.body=QWidget()
        self.layout_.addWidget(self.body)
        layout=QVBoxLayout(self.body)
        layout.setSpacing(12)
        heading=QLabel(title)
        heading.setFont(QFont('Noto Sans CJK SC',18,QFont.DemiBold))
        layout.addWidget(heading)
        return layout

    def home(self):
        self.stop_monitor()
        if self.job:
            self.job.close()
            self.job=None
        layout=self.page('选择机器狗型号')
        self.catalog=f.models(self.root)
        self.choice=QComboBox()
        for model in self.catalog.values():
            self.choice.addItem('%s    ·    %s'%(model['name'],model['code']),model['code'])
        layout.addWidget(self.choice)
        photo=QLabel()
        photo.setAlignment(Qt.AlignCenter)
        layout.addWidget(photo)
        def image():
            m=self.catalog.get(self.choice.currentData(),{})
            pix=QPixmap(m['photo']) if m.get('photo') else QPixmap()
            photo.setPixmap(pix.scaled(480,200,Qt.KeepAspectRatio,Qt.SmoothTransformation) if not pix.isNull() else pix)
            photo.setVisible(not pix.isNull())
        self.choice.currentIndexChanged.connect(image)
        image()
        self.unit=QLineEdit()
        self.unit.setPlaceholderText('核对型号后，扫描或输入机身编号')
        layout.addWidget(self.unit)
        bar=QHBoxLayout()
        layout.addLayout(bar)
        self.begin_button=button(bar,'进入本机标定',self.enter)
        button(bar,'刷新型号',self.home)
        button(bar,'新建本机任务',lambda:self.enter(True))
        bar.addStretch()
        self.unit.returnPressed.connect(self.enter)
        self.begin_button.setEnabled(bool(self.catalog))
        if not self.catalog:
            layout.addWidget(QLabel('还没有已发布型号。请工位负责人在独立的“型号管理”中发布型号。'))
        layout.addStretch()

    def warn(self,text,title='本次操作需要调整'):
        QMessageBox.warning(self,title,str(text))

    def enter(self,fresh=False):
        try:
            model=self.catalog.get(self.choice.currentData())
            if not model:raise ValueError('请先选择已发布型号。')
            unit=self.unit.text().strip()
            if fresh and (self.root/'任务'/f.identifier(unit,'机身编号')/'当前.json').exists():
                if QMessageBox.question(self,'新建本机任务','原任务将保留。使用当前型号版本为这台狗重新采集？')!=QMessageBox.Yes:
                    return
            self.job=f.Job(self.root,model,unit,fresh)
        except Exception as exc:
            self.warn(exc)
            return
        self.rows=f.steps(self.job.model)
        self.index=0
        self.live_ok=False
        self.alive=set()
        self.last_issue=''
        self.show_job()

    def show_job(self):
        j=self.job
        layout=self.page('%s   /   %s'%(j.model['name'],j.project['robot_id']))
        top=QHBoxLayout()
        layout.addLayout(top)
        top.addWidget(QLabel('型号 %s  ·  版本 %d'%(j.model['code'],j.model['version'])))
        top.addStretch()
        self.import_btn=button(top,'导入本机数据目录…',self.import_directory)
        self.home_btn=button(top,'返回型号选择',self.home)
        main=QHBoxLayout()
        layout.addLayout(main,1)
        self.list=QListWidget()
        self.list.setMinimumWidth(220)
        self.list.setMaximumWidth(310)
        main.addWidget(self.list)
        self.content=QWidget()
        main.addWidget(self.content,1)
        self.column=QVBoxLayout(self.content)
        self.panel=None
        self.refresh_list()
        self.list.currentRowChanged.connect(self.select)
        if delivered_calibration(j.state.get('delivery')):
            self.list.setCurrentRow(len(self.rows)+1)
        else:
            self.list.setCurrentRow(0)

    def refresh_list(self):
        idx=self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addItem('设备连接')
        for row in self.rows:
            captured=row['id'] in self.job.state['captures']
            mark='✓  ' if captured else '○  '
            if captured and row.get('lidar') in self.job.state.get('姿态待核对',{}):mark='△  '
            self.list.addItem(mark+row['label'])
        self.list.addItem('自动标定与结果')
        self.list.setCurrentRow(idx)
        self.list.blockSignals(False)

    def clear_panel(self):
        if self.panel:
            self.column.removeWidget(self.panel)
            self.panel.hide()
            self.panel.deleteLater()
        self.panel=QWidget()
        self.column.addWidget(self.panel)
        self.detail=QVBoxLayout(self.panel)
        self.detail.setAlignment(Qt.AlignTop)
        self.images={}

    def note(self,text):
        label=QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setWordWrap(True)
        self.detail.addWidget(label)
        return label

    def select(self,idx):
        if idx<0:return
        self.stop_monitor()
        self.index=idx
        self.clear_panel()
        if idx==0:
            self.note('接通机器狗和工位网络，然后检查各安装位是否收到数据。')
            self.status=self.note('已根据装配清单加载本机相机内参。')
            self.check_btn=button(self.detail,'检查设备连接',lambda:self.start_monitor([]))
            self.next_btn=button(self.detail,'开始前方摆板',lambda:self.list.setCurrentRow(1))
            self.next_btn.setEnabled(self.live_ok)
            return
        if idx==len(self.rows)+1:
            self.note('自动标定与结果').setFont(QFont('',16))
            missing=[r['label'] for r in self.rows if r['id'] not in self.job.state['captures']]
            self.confirm=QCheckBox('这些数据来自本机同一次安装，录制期间传感器固定。')
            self.confirm.setChecked(self.job.state['confirmed'])
            self.detail.addWidget(self.confirm)
            self.status=self.note('待录制：'+'、'.join(missing) if missing else '已齐备，可开始标定。')
            self.solve_btn=button(self.detail,'开始标定',self.solve)
            conflicts=self.job.state.get('姿态待核对',{})
            if conflicts:self.status.setText('待核对摆板：'+'、'.join(conflicts.values()))
            self.solve_btn.setEnabled(not missing and not conflicts)
            calibration=delivered_calibration(self.job.state.get('delivery'))
            if calibration:
                self.status.setText('标定完成并通过数值校验。\n'+str(calibration))
                self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
                button(self.detail,'打开 calibration.yaml',lambda:self.open_path(calibration))
            return
        row=self.rows[idx-1]
        self.note(row['label']).setFont(QFont('',16))
        if row['group']=='targets':
            self.detail.addWidget(BoardDiagram(row))
            side='前方' if row['lidar']=='front_lidar' else '后方'
            self.note('俯视示意。将板竖在狗的'+side+'约 2 米处，四个二维码朝向相机。'+f.POSES[row['station_pose']]+'，保持狗和板静止。')
        elif row['group']=='surround':
            self.note('把完整棋盘放入下方两台相机的共同视野，变换几个位置和角度，每次停稳。')
        else:
            self.note('开始录制后，操控机身向左右转向，再做抬头、低头动作。保持周围景物可见，完成后点结束录制。')
        imgbar=QHBoxLayout()
        self.detail.addLayout(imgbar)
        cams=['front_camera'] if row['group']=='dynamic' else [k for k in f.sensors_for(row) if k in f.CAMERAS]
        for cam in cams:
            box=QVBoxLayout()
            imgbar.addLayout(box)
            box.addWidget(QLabel(f.LABELS[cam]))
            self.images[cam]=QLabel('等待相机画面')
            self.images[cam].setAlignment(Qt.AlignCenter)
            self.images[cam].setMinimumSize(120,100)
            box.addWidget(self.images[cam])
        self.status=self.note('')
        path=self.job.state['captures'].get(row['id'])
        if path:
            self.status.setText('已保存录制：'+Path(path).name)
            self.show_saved(row)
        bar=QHBoxLayout()
        self.detail.addLayout(bar)
        self.record_btn=button(bar,'重录这一步' if path else '开始录制',self.record)
        self.stop_btn=button(bar,'结束录制',self.stop_record)
        self.stop_btn.setEnabled(False)
        self.pick_btn=button(bar,'导入这一步…',self.pick)
        self.next_btn=button(bar,'下一步',lambda:self.list.setCurrentRow(idx+1))
        self.next_btn.setEnabled(bool(path))
        if self.live_ok:
            self.start_monitor(cams)
        else:
            button(self.detail,'检查在线设备',lambda:self.list.setCurrentRow(0))

    def diagnostic(self,operation,detail):
        if self.job:
            with (self.job.folder/'工位诊断.txt').open('a',encoding='utf-8') as log:
                log.write(operation+' '+detail+'\n')

    def open_path(self,path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def paint_images(self,frames):
        for cam,encoded in frames.items():
            if cam in self.images:
                pix=QPixmap()
                if pix.loadFromData(base64.b64decode(encoded),'JPEG'):
                    self.images[cam].setPixmap(pix.scaled(360,215,Qt.KeepAspectRatio,Qt.SmoothTransformation))

    def capture_info(self,row):
        name=self.job.state.get('checks',{}).get(row['id'],row['id']+'.json')
        path=self.job.folder/'检查'/name
        return read(path) if path.is_file() else {}

    def show_saved(self,row):
        self.paint_images(self.capture_info(row).get('previews',{}))

    def review_group(self,candidates,message):
        dialog=QDialog(self)
        dialog.setWindowTitle('核对三个摆板姿态')
        layout=QVBoxLayout(dialog)
        note=QLabel(message)
        note.setWordWrap(True)
        layout.addWidget(note)
        bar=QHBoxLayout()
        layout.addLayout(bar)
        for row,info in candidates:
            col=QVBoxLayout()
            bar.addLayout(col)
            col.addWidget(QLabel(row['label']))
            preview=QLabel()
            col.addWidget(preview)
            pix=QPixmap()
            for data in info.get('previews',{}).values():
                if pix.loadFromData(base64.b64decode(data),'JPEG'):
                    preview.setPixmap(pix.scaled(230,160,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            def choose(r=row):
                self.list.setCurrentRow(self.rows.index(r)+1)
                dialog.accept()
            button(col,'调整这一步',choose)
        dialog.exec_()

    def stop_monitor(self):
        if self.monitor:
            proc,self.monitor=self.monitor,None
            proc.terminate()
            if not proc.waitForFinished(900):
                proc.kill()
                proc.waitForFinished(1200)
            proc.deleteLater()

    def process(self):
        proc=QProcess(self)
        proc.setWorkingDirectory(str(HERE))
        env=QProcessEnvironment.systemEnvironment()
        for k,v in [('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','2'),('MPLBACKEND','Agg')]:
            env.insert(k,v)
        proc.setProcessEnvironment(env)
        return proc

    def start_monitor(self,cams):
        self.stop_monitor()
        self.alive=set()
        proc=self.process()
        self.monitor=proc
        self.status.setText('正在等待在线数据…')
        def update():
            while proc.canReadLine():
                try:
                    info=json.loads(bytes(proc.readLine()))
                except ValueError:
                    continue
                if self.monitor is not proc:return
                if 'error' in info:
                    self.diagnostic('连接检查',info['error'])
                self.alive=set(info.get('alive',[]))
                if self.recorder and not self.record_requested_stop:
                    missing=[f.LABELS[k] for k in f.sensors_for(self.rows[self.index-1]) if k not in self.alive]
                    if missing:
                        self.record_problem='录制中断开了'+'、'.join(missing)+'。请重新连接后补录这一步。'
                        self.stop_record()
                if self.index==0:
                    self.live_ok=set(f.LABELS)<=self.alive
                    self.status.setText('   '.join(label+(' ✓' if k in self.alive else ' 等待数据') for k,label in f.LABELS.items()))
                    self.next_btn.setEnabled(self.live_ok)
                else:
                    self.paint_images(info.get('frames',{}))
                    if self.recorder is None and self.proc is None:
                        self.status.setText('在线预览' if self.alive else '等待设备数据…')
        def failed():
            if self.monitor is proc:
                self.alive=set()
                self.live_ok=False
                if self.recorder and not self.record_requested_stop:
                    self.record_problem='录制过程中工位连接中断。请检查网络并补录这一步。'
                    self.stop_record()
                self.status.setText('未连接到机器狗。请检查工位网络、ROS 主站和传感器驱动后重新检查。')
                if self.index==0:self.next_btn.setEnabled(False)
        proc.readyReadStandardOutput.connect(update)
        proc.finished.connect(lambda code,status: self.diagnostic('预览退出', str(code)+' '+bytes(proc.readAllStandardError()).decode(errors='replace')) if self.monitor is proc else None)
        proc.finished.connect(failed)
        proc.errorOccurred.connect(failed)
        proc.start(sys.executable,['-B','-m','multi_sensor.factory_capture','monitor',str(self.job.folder/'project.yaml'),*cams])
        def no_data():
            if self.monitor is proc and not self.alive:failed()
        QTimer.singleShot(7000,no_data)

    def busy(self,yes):
        for w in (self.home_btn,self.list,self.import_btn):
            w.setEnabled(not yes)
        if self.index==0:
            self.check_btn.setEnabled(not yes)
            self.next_btn.setEnabled(not yes and self.live_ok)
        if self.index==len(self.rows)+1:
            self.solve_btn.setEnabled(not yes and not self.job.state.get('姿态待核对') and all(r['id'] in self.job.state['captures'] for r in self.rows))
            self.confirm.setEnabled(not yes)
        if self.index in range(1,len(self.rows)+1):
            self.pick_btn.setEnabled(not yes)
            self.next_btn.setEnabled(not yes and self.rows[self.index-1]['id'] in self.job.state['captures'])
            self.record_btn.setEnabled(not yes)

    def record(self):
        row=self.rows[self.index-1]
        missing=[f.LABELS[k] for k in f.sensors_for(row) if k not in self.alive]
        if missing:
            self.warn('尚未收到'+'、'.join(missing)+'的数据。请到“设备连接”检查后再录制。')
            return
        from roslib.packages import find_node
        nodes=find_node('rosbag','record')
        if not nodes:
            self.warn('工位缺少 ROS1 rosbag 录制程序。')
            return
        folder=self.job.folder/'录制'/row['id']
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(row['id']+'-'+uuid4().hex[:8]+'.bag')
        proc=self.process()
        self.recorder=proc
        self.record_requested_stop=False
        self.record_problem=''
        self.busy(True)
        self.stop_btn.setEnabled(True)
        self.status.setText('正在录制 '+row['label']+' …')
        def done(code=1,*_):
            if self.recorder is not proc:return
            self.recorder=None
            self.stop_btn.setEnabled(False)
            proc.deleteLater()
            self.busy(False)
            if self.record_requested_stop and not self.record_problem and code==0 and path.is_file():
                self.inspect_rows([(row,str(path))])
            else:
                self.status.setText(self.record_problem or '本次录制未完成。请检查磁盘与设备后重试。')
                self.warn(self.status.text())
        proc.finished.connect(done)
        proc.errorOccurred.connect(lambda err:done() if err==QProcess.FailedToStart else None)
        proc.start(nodes[0],['-O',str(path)]+[self.job.project['sensors'][k]['topic'] for k in f.sensors_for(row)])

    def stop_record(self):
        if self.recorder and self.recorder.processId():
            self.record_requested_stop=True
            self.stop_btn.setEnabled(False)
            self.status.setText('正在写完本次录制…')
            try:os.kill(int(self.recorder.processId()),signal.SIGINT)
            except ProcessLookupError:pass

    def pick(self):
        row=self.rows[self.index-1]
        path,_=QFileDialog.getOpenFileName(self,'选择'+row['label']+'的录制',self.directory,'ROS bag (*.bag)')
        if path:
            self.directory=str(Path(path).parent)
            self.inspect_rows([(row,path)])

    def import_directory(self):
        folder=QFileDialog.getExistingDirectory(self,'选择本机采集目录',self.directory)
        if folder:self.import_folder(folder)

    def import_folder(self,folder):
        self.directory=str(folder)
        try:
            paths=f.find_recordings(folder,self.rows)
            if not paths:raise ValueError('没有找到与本型号步骤匹配的文件。可选中一个步骤，点“导入这一步”。')
        except Exception as exc:
            self.warn(exc)
            return
        self.inspect_rows([(r,paths[r['id']]) for r in self.rows if r['id'] in paths])

    def run_check(self,mode,args,callback):
        proc=self.process()
        self.proc=proc
        def done(code=1,*_):
            if self.proc is not proc:return
            self.proc=None
            raw=bytes(proc.readAllStandardOutput()).strip()
            proc.deleteLater()
            try:result=json.loads(raw.splitlines()[-1])
            except (IndexError,ValueError):result=dict(error='无法读取录制，请检查文件是否完整。')
            try:
                callback(result if code==0 or 'error' in result else dict(error='读取录制失败。'))
            except OSError as exc:
                self.busy(False)
                self.warn('无法保存本机采集检查。请检查工位磁盘和任务目录后重试。\n'+str(exc))
        proc.finished.connect(done)
        proc.errorOccurred.connect(lambda err:done() if err==QProcess.FailedToStart else None)
        proc.start(sys.executable,['-B','-m','multi_sensor.factory_capture',mode,str(self.job.folder/'project.yaml'),*args])

    def inspect_rows(self,items):
        self.stop_monitor()
        self.busy(True)
        pending=list(items)
        staged={}
        issues=[]

        def commit(entries, side=None, issue=None):
            state=copy.deepcopy(self.job.state)
            if side and issue:
                state.setdefault('姿态待核对',{})[side]=issue
            elif side:
                state.get('姿态待核对',{}).pop(side,None)
            for row,info in entries:
                name=row['id']+'-'+uuid4().hex+'.json'
                f.write(self.job.folder/'检查'/name,info)
                state.setdefault('checks',{})[row['id']]=name
                state['captures'][row['id']]=info['record']['bag']
            state.update(delivery='',confirmed=False)
            self.job.save(state)
            self.refresh_list()

        def finish():
            self.busy(False)
            self.select(self.index)
            if not issues:
                self.status.setText('采集检查完成，已保存 '+str(len(self.job.state['captures']))+' / '+str(len(self.rows))+' 步。')
                return
            first,msg,group=issues[0]
            self.list.setCurrentRow(self.rows.index(first)+1)
            self.status.setText(msg)
            if group:
                self.review_group(group,msg)
            else:
                self.warn('\n\n'.join(message for _,message,_ in issues))

        def verify_side(side,entries):
            candidates=[]
            for row in self.rows:
                if row.get('lidar')!=side:continue
                info=entries.get(row['id']) or self.capture_info(row)
                if info:candidates.append((row,info))
            changed=[(r,info) for r,info in candidates if r['id'] in entries]
            if len(candidates)<3:
                commit(changed)
                next_item()
                return
            records=[info['record'] for _,info in candidates]
            def checked(result):
                if 'error' in result:
                    msg=result['error']
                    named=[r for r,info in candidates if Path(info['record']['bag']).name in msg]
                    if not all(r['id'] in self.job.state['captures'] for r,_ in candidates) or side in self.job.state.get('姿态待核对',{}):
                        issue=('前方' if side=='front_lidar' else '后方')+'三次板面朝向'
                        # Keep each independently usable recording for the next group check.
                        accepted=[(r,info) for r,info in changed if len(named)!=1 or r!=named[0]]
                        commit(accepted,side,issue)
                    if len(named)==1:
                        issues.append((named[0],msg,None))
                    else:
                        label='前方' if side=='front_lidar' else '后方'
                        issues.append((candidates[0][0],label+'三个姿态无法配对。请对照画面，正对后分别向两侧转板约 30°。',candidates))
                else:
                    commit(changed,side)
                next_item()
            self.run_check('group',[json.dumps(records)],checked)

        def next_item():
            if not pending:
                if staged:
                    side,entries=staged.popitem()
                    verify_side(side,entries)
                else:finish()
                return
            row,path=pending.pop(0)
            path=str(Path(path).resolve())
            self.status.setText('正在检查 '+row['label']+' …')
            duplicate=next((r for r in self.rows if r['id']!=row['id'] and self.job.state['captures'].get(r['id'])==path),None)
            if duplicate:
                issues.append((row,'该文件已用于 '+duplicate['label']+'。请分别录制。',None))
                next_item()
                return
            def checked(result):
                if 'error' in result:
                    issues.append((row,result['error'],None))
                elif row['group']=='targets':
                    staged.setdefault(row['lidar'],{})[row['id']]=result
                else:
                    commit([(row,result)])
                next_item()
            self.run_check('inspect',[json.dumps(row),path],checked)
        next_item()

    def solve(self):
        if not self.confirm.isChecked():
            self.warn('请先确认这些数据来自本机同一次安装。')
            return
        try:
            self.job.save(dict(self.job.state,confirmed=True,delivery=''))
        except OSError as exc:
            self.warn('本机任务保存失败，请检查磁盘。\n'+str(exc))
            return
        self.select(self.index)
        self.solve_btn.setEnabled(False)
        self.confirm.setEnabled(False)
        self.busy(True)
        self.status.setText('正在检查本机输入数据…')
        proc=self.process()
        self.proc=proc
        delivery=''
        stage=''
        error=''
        log=(self.job.folder/'运行日志.txt').open('w',encoding='utf-8')
        proc.setProcessChannelMode(QProcess.MergedChannels)
        def update():
            nonlocal delivery,stage,error
            while proc.canReadLine():
                line=bytes(proc.readLine()).decode('utf-8','replace')
                log.write(line)
                log.flush()
                try:event=json.loads(line)
                except ValueError:continue
                if not isinstance(event,dict):continue
                if event.get('stage'):
                    stage=event['stage']
                    self.status.setText(STAGES.get(stage,stage))
                if event.get('event')=='finished':delivery=event.get('delivery','')
                if event.get('event') in ('error','failed'):error=event.get('message','')
        def done(code=1,*_):
            if self.proc is not proc:return
            update()
            log.close()
            self.proc=None
            proc.deleteLater()
            self.busy(False)
            calibration=delivered_calibration(delivery)
            if code==0 and calibration:
                try:
                    self.job.save(dict(self.job.state,delivery=delivery))
                except OSError as exc:
                    self.warn('标定文件已保存到 '+str(calibration)+'，本机任务状态保存失败。\n'+str(exc))
                    return
                self.select(self.index)
                self.sig_bundle.emit(str(calibration))
                return
            self.select(self.index)
            self.troubleshoot(stage,error)
        proc.readyReadStandardOutput.connect(update)
        proc.finished.connect(done)
        proc.errorOccurred.connect(lambda err:done() if err==QProcess.FailedToStart else None)
        proc.start(sys.executable,['-B','-m','multi_sensor.workflow','run','--project',str(self.job.folder/'project.yaml'),'--stage','all'])

    def troubleshoot(self,stage,error):
        matches=[r for r in self.rows if r['id'] in error or
                 (self.job.state['captures'].get(r['id']) and Path(self.job.state['captures'][r['id']]).name in error)]
        if stage in ('imu','dynamic'):
            matches=[self.rows[-1]]
            message='机身运动数据未通过检查。请确认相机画面清晰、IMU 有数据，并同时完成转向和俯仰后重录。'
        elif len(matches)==1:
            r=matches[0]
            message=(r['label']+'：让整块棋盘在两台相机里同时可见，在几个位置停稳后重录。'
                     if r['group']=='surround' else r['label']+'：请按本步摆板图检查无遮挡后补录。')
        elif matches:
            message='这组录制未通过检查，请核对'+'、'.join(r['label'] for r in matches)+'后补录。'
        else:
            message='标定未完成。请工位负责人查看本机任务中的运行日志，核对数据和设备配置。'
        self.status.setText(message)
        self.warn(message)
        if len(matches)==1:self.list.setCurrentRow(self.rows.index(matches[0])+1)

    def shutdown(self):
        self.stop_monitor()
        if self.recorder:
            p,self.recorder=self.recorder,None
            if p.processId():
                try:os.kill(int(p.processId()),signal.SIGINT)
                except ProcessLookupError:pass
            if not p.waitForFinished(5000):
                p.kill()
                p.waitForFinished(1500)
        if self.proc:
            p,self.proc=self.proc,None
            p.terminate()
            if not p.waitForFinished(2000):
                p.kill()
                p.waitForFinished(1500)
        if self.job:self.job.close()

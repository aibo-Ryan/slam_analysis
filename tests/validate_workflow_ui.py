#!/usr/bin/env python3
"""Opt-in real-bag end-to-end acceptance through the actual Qt workbench.

This is deliberately outside unittest discovery: it runs the full calibration.
No solver mocks, imported extrinsics, or pre-extracted observations are used.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest, QSignalSpy
from PyQt5.QtWidgets import QApplication
from analysis_ui import MainWindow
from multi_sensor.workflow.common import read, write, digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default=str(ROOT/'projects/current_rig/project.yaml'))
    parser.add_argument('--evidence',default=str(ROOT/'docs/verification/current_rig'))
    parser.add_argument('--timeout',type=float,default=1800.)
    parser.add_argument('--resume',action='store_true',help='Also click Run All a second time to check resume')
    args=parser.parse_args()
    evidence=Path(args.evidence);evidence.mkdir(parents=True,exist_ok=True)
    app=QApplication([])
    window=MainWindow();window.resize(1540,980);window.show()
    panel=window.multi_sensor
    if panel is None:
        raise RuntimeError('The workbench failed to load in the real main window')
    window.setCurrentWidget(panel)
    assert panel.load_project_file(args.project)
    panel.tabs.setCurrentIndex(0);panel.navigation.setCurrentRow(1)
    QTest.qWait(100)
    assert window.grab().save(str(evidence/'01_inputs.png'))
    assert all(panel.navigation.item(row).text() != '基座与地面' for row in range(panel.navigation.count()))
    panel.navigation.setCurrentRow(2);QTest.qWait(50)
    window.grab().save(str(evidence/'02_registered_captures.png'))
    bundles=QSignalSpy(panel.sig_bundle)
    measurements=[]
    try:
        for attempt in range(2 if args.resume else 1):
            started=time.monotonic()
            QTest.mouseClick(panel.run_button,Qt.LeftButton)
            assert panel.process is not None,panel.log.toPlainText()
            assert not panel.input_page.isEnabled()
            previous=None;last_print=0.;captured=set()
            while panel.process is not None:
                QTest.qWait(100)
                elapsed=time.monotonic()-started
                if elapsed>args.timeout:
                    raise TimeoutError('UI calibration exceeded the requested timeout')
                status=[]
                for i in range(panel.stage_tree.topLevelItemCount()):
                    row=panel.stage_tree.topLevelItem(i)
                    status.append([row.text(0),row.text(1)])
                if status!=previous or elapsed-last_print>30:
                    print(json.dumps({'attempt':attempt+1,'elapsed_s':round(elapsed,1),'stages':status},ensure_ascii=False),flush=True)
                    previous=status;last_print=elapsed
                    (evidence/'ui_process.log').write_text(panel.log.toPlainText(),encoding='utf-8')
                running=tuple(s[0] for s in status if s[1]=='运行中' and s[0]!='输入检查')
                if attempt==0 and running and running not in captured:
                    captured.add(running)
                    window.grab().save(str(evidence/'03_running.png'))
            elapsed=time.monotonic()-started
            (evidence/('ui_process.log' if attempt==0 else 'ui_resume.log')).write_text(panel.log.toPlainText(),encoding='utf-8')
            assert panel.last_exit_code==0,panel.log.toPlainText()[-10000:]
            assert panel.last_task_status=='completed',panel.last_task_status
            state=read(panel.run_dir/'workflow_state.json')
            assert state['status']=='completed'
            assert all(value['status']=='completed' for value in state['stages'].values())
            verification=read(panel.run_dir/'reports/verification.json')
            assert verification['status']=='passed'
            assert verification['reference_comparison']['status'] in ['passed','not_requested']
            assert panel.result_table.rowCount()==7
            measurements.append({'attempt':attempt+1,'elapsed_s':elapsed,'run_dir':str(panel.run_dir),
                                 'config_sha256':digest(panel.run_dir/'config/calibration.json'),
                                 'stages':{key:{k:v for k,v in value.items() if k in ['status','elapsed_s']} for key,value in state['stages'].items()}})
            panel.tabs.setCurrentIndex(2);QTest.qWait(100)
            window.grab().save(str(evidence/'04_results.png'))
            if attempt==0:
                panel.tabs.setCurrentIndex(1);QTest.qWait(50)
                window.grab().save(str(evidence/'05_completed_stages.png'))
            assert len(bundles)>=attempt+1,'No verified result reached the main window'
        if len(measurements)==2:
            assert measurements[0]['run_dir']==measurements[1]['run_dir']
            assert measurements[0]['config_sha256']==measurements[1]['config_sha256']
            assert 'cached' in (evidence/'ui_resume.log').read_text()
        write(evidence/'ui_acceptance.json',{'status':'passed','project':str(Path(args.project).resolve()),
              'qt_platform':os.environ.get('QT_QPA_PLATFORM','desktop'),'actual_main_window':True,
              'actual_run_button_clicked':True,'subprocess_solver_mocked':False,'main_window_bundle_signals':len(bundles),
              'runs':measurements,'verification':verification})
        print('UI_ACCEPTANCE_PASSED '+str(evidence/'ui_acceptance.json'),flush=True)
    finally:
        panel.shutdown();window.close();app.processEvents()


if __name__=='__main__':
    main()

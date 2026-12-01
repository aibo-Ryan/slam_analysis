"""CLI used unchanged by the Qt workbench and terminal."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
import json
import signal
import sys
import traceback

from .common import CalibrationCancelled, json_value
from .engine import check_project, run


def main(argv=None):
    parser=argparse.ArgumentParser(description='从原始bag完成空间、动态时间、IMU标定与验证')
    sub=parser.add_subparsers(dest='command',required=True)
    check=sub.add_parser('check');check.add_argument('--project',required=True)
    task=sub.add_parser('run');task.add_argument('--project',required=True)
    task.add_argument('--stage',choices=['all','spatial','dynamic','imu','verify','export'],default='all')
    task.add_argument('--force',action='store_true',help='重新执行选定步骤，不使用已核验缓存')
    args=parser.parse_args(argv)
    # Give the UI a process group it can terminate including any future children.
    if hasattr(os,'setsid') and os.getpgrp()!=os.getpid():
        os.setsid()
    cancelled=[False]
    def on_signal(signum,frame):
        cancelled[0]=True
    signal.signal(signal.SIGTERM,on_signal);signal.signal(signal.SIGINT,on_signal)
    def cancel_check():
        if cancelled[0]:
            raise CalibrationCancelled('用户取消了任务；原始数据和既有交付未修改')
    def progress(value):
        print(json.dumps(value,ensure_ascii=False,default=json_value) if isinstance(value,dict) else str(value),flush=True)
    try:
        if args.command=='check':
            result=check_project(args.project,progress,cancel_check)
            result.pop('project',None)
            progress({'event':'input_check',**result})
            return 0 if result['valid'] else 2
        run(args.project,args.stage,progress,cancel_check,args.force)
        return 0
    except (CalibrationCancelled,KeyboardInterrupt) as exc:
        progress({'event':'cancelled','message':str(exc)})
        return 130
    except Exception as exc:
        progress({'event':'error','message':str(exc)})
        traceback.print_exc()
        return 1


if __name__=='__main__':
    sys.exit(main())

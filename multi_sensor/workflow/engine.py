"""Offline orchestration with content-addressed runs and evidence-aware resume."""
import copy
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import shutil
import tempfile
import time

from .common import read, write, digest, object_digest, enabled_sensors, CalibrationCancelled
from .schema import load_project, validate_project, input_files
from .export import write_config, verify_config, compare_reference
from .reports import render

STAGES = ['inputs','spatial','dynamic','imu','verify','export']


def now():
    return datetime.now(timezone.utc).isoformat()


def effective_options(project):
    project=copy.deepcopy(project)
    for name in ['spatial','dynamic','imu']:
        try:
            module=importlib.import_module('.'+name,__package__)
            values=module.defaults()
        except (ImportError,AttributeError):
            values={}
        supplied=project.get('options',{}).get(name,{})
        unknown=set(supplied)-set(values)
        if values and unknown:
            raise ValueError('未知的'+name+'算法参数：'+', '.join(sorted(unknown)))
        values.update(supplied)
        project['options'][name]=values
    return project


def check_project(path, progress=print, cancel_check=lambda:None):
    """Read declared bag metadata and first point layout, without ROS publishing."""
    project=effective_options(load_project(path,resolve=True))
    check=validate_project(project,check_files=True)
    if check['errors']:
        return dict(check,project=project,bags={})
    import rosbag
    expected={}
    sensors=enabled_sensors(project)
    for group,records in project['data'].items():
        for record in records:
            ids=(record['cameras'] if group=='surround' else [record['lidar'],record['camera']] if group=='targets' else list(sensors))
            expected.setdefault(record['bag'],set()).update(ids)
    ground=project['base']['ground']
    if not ground.get('auto'):
        expected.setdefault(ground['bag'],set()).add(ground['lidar'])
    bags={}
    for path,names in sorted(expected.items()):
        cancel_check();progress('检查采集数据：'+Path(path).name)
        with rosbag.Bag(path,'r') as bag:
            topics=bag.get_type_and_topic_info().topics
            summary={'duration_s':float(bag.get_end_time()-bag.get_start_time()),'topics':{}}
            for name in sorted(names):
                sensor=sensors[name];topic=sensor['topic'];info=topics.get(topic)
                if info is None:
                    check['errors'].append(Path(path).name+' 缺少 '+name+' 的话题 '+topic);continue
                actual=info.msg_type
                valid={'camera':['sensor_msgs/Image','sensor_msgs/CompressedImage'],'lidar':['sensor_msgs/PointCloud2'],'imu':['sensor_msgs/Imu']}[sensor['kind']]
                if actual not in valid:
                    check['errors'].append(topic+' 类型 '+actual+' 不匹配 '+sensor['kind'])
                summary['topics'][topic]={'sensor':name,'type':actual,'message_count':int(info.message_count)}
                if sensor['kind']=='lidar':
                    first=next(bag.read_messages(topics=[topic]),None)
                    if first:
                        summary['topics'][topic]['fields']=[f.name for f in first.message.fields]
                        summary['topics'][topic]['bag_frame_id']=first.message.header.frame_id
            bags[path]=summary
    check['valid']=not check['errors']
    return dict(check,project=project,bags=bags,
                scope='All declared input files and bag topic metadata; dynamic stage performs the full timestamp/motion audit')


def prepare_run(path, project, progress, cancel_check):
    inputs={}
    for filename in input_files(project):
        progress('记录输入SHA256：'+Path(filename).name)
        inputs[filename]={'sha256':digest(filename,cancel_check),'bytes':Path(filename).stat().st_size}
    source_root=Path(__file__).parent
    code={str(p.relative_to(source_root)):digest(p) for p in sorted(source_root.rglob('*.py'))}
    identity=copy.deepcopy(project)
    identity.pop('output_dir',None)
    # A regression reference is never a numerical input to extraction or solvers.
    fingerprint=object_digest({'project':identity,'input_sha256':inputs,'code_sha256':code})
    output=Path(project['output_dir']);run_dir=output/('run_'+fingerprint[:16])
    run_dir.mkdir(parents=True,exist_ok=True)
    snapshot=copy.deepcopy(project)
    write(run_dir/'project_snapshot.yaml',snapshot)
    manifest={'schema_version':2,'project_file':str(Path(path).resolve()),'fingerprint':fingerprint,
              'inputs':inputs,'method_sha256':code,'created_at':now(),
              'raw_input_reused_from_another_result':False}
    if not (run_dir/'manifest.json').exists():
        write(run_dir/'manifest.json',manifest)
    write(output/'latest_run.json',{'run_dir':str(run_dir),'project':str(Path(path).resolve()),'fingerprint':fingerprint})
    return run_dir


def _evidence(run_dir,stage, *, calibration_only=False):
    if stage=='export' and calibration_only:
        return ['delivery/calibration.yaml']
    mapping={'inputs':['reports/input_audit.json'],'spatial':['spatial_result.json','config/calibration.json'],
             'dynamic':['reports/time_sync/summary.json'],'imu':['reports/imu_calibration/solution.json'],
             'verify':['reports/verification.json'],'export':['delivery/config/calibration.json','delivery/checksums.sha256']}
    result=set(mapping[stage])
    folders={'spatial':'reports/calibration','dynamic':'reports/time_sync','imu':'reports/imu_calibration'}
    if stage in folders:
        for path in (run_dir/folders[stage]).rglob('*'):
            if path.is_file() and 'cache' not in path.parts and '__pycache__' not in path.parts and not path.name.endswith('verification.json') and path.suffix in ['.json','.npz','.yaml','.jsonl']:
                result.add(str(path.relative_to(run_dir)))
    if stage == 'verify':
        result.update(str(p.relative_to(run_dir)) for p in (run_dir/'config').rglob('*') if p.is_file())
    return sorted(result)


def _evidence_ok(run_dir,entry):
    return bool(entry.get('evidence')) and all((run_dir/p).is_file() and digest(run_dir/p)==d for p,d in entry['evidence'].items())


def export_delivery(run_dir, *, calibration_only=False, cancel_check=lambda:None):
    run_dir=Path(run_dir)
    temp=Path(tempfile.mkdtemp(prefix='.delivery-',dir=str(run_dir)))
    try:
        if calibration_only:
            shutil.copy2(run_dir/'config/calibration.yaml',temp/'calibration.yaml')
        else:
            shutil.copytree(run_dir/'config',temp/'config')
            def ignore(directory,names):
                return [n for n in names if n in ['cache','__pycache__'] or n.endswith('.log')]
            shutil.copytree(run_dir/'reports',temp/'reports',ignore=ignore)
            for filename in ['project_snapshot.yaml','manifest.json']:
                shutil.copy2(run_dir/filename,temp/filename)
            archived_state=read(run_dir/'workflow_state.json')
            archived_state['archived_delivery_summary']=True
            # Avoid a checksum self-reference through the run's export-cache ledger.
            for entry in archived_state['stages'].values():
                entry.pop('evidence',None)
            write(temp/'workflow_state.json',archived_state)
        files=sorted(p for p in temp.rglob('*') if p.is_file())
        if not calibration_only:
            (temp/'checksums.sha256').write_text(''.join(digest(p)+'  '+str(p.relative_to(temp))+'\n' for p in files))
        cancel_check()
        destination=run_dir/'delivery'
        previous=run_dir/'.delivery-previous'
        if previous.exists():
            shutil.rmtree(previous)
        if destination.exists():
            destination.rename(previous)
        try:
            temp.rename(destination)
        except Exception:
            if previous.exists():
                previous.rename(destination)
            raise
        if previous.exists():
            shutil.rmtree(previous)
        return {'delivery':str(destination),'files':len(files),'status':'engineering_candidate'}
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def run(path, stage='all', progress=print, cancel_check=lambda:None, force=False):
    check=check_project(path,progress,cancel_check)
    if check['errors']:
        raise ValueError('\n'.join(check['errors']))
    project=check.pop('project')
    calibration_only=bool(project.get('factory_model'))
    run_dir=prepare_run(path,project,progress,cancel_check)
    progress({'event':'run','run_dir':str(run_dir)})
    state_path=run_dir/'workflow_state.json'
    state=read(state_path) if state_path.exists() else {'status':'pending','stages':{n:{'status':'pending'} for n in STAGES}}
    state.update(status='running',run_dir=str(run_dir),started_at=now(),requested_stage=stage)
    write(state_path,state)
    write(run_dir/'reports/input_audit.json',check)
    need_dynamic=bool(project['data']['dynamic'])
    need_imu=bool(project['imu']['enabled'])
    plans={'all':['inputs','spatial']+(['dynamic'] if need_dynamic else [])+(['imu'] if need_imu else [])+['verify','export'],
           'spatial':['inputs','spatial'],'dynamic':['inputs','dynamic'],
           'imu':['inputs','spatial','dynamic','imu'],'verify':['verify'],'export':['verify','export']}
    if stage not in plans:
        raise ValueError('未知执行步骤：'+stage)
    current=None
    try:
        for current in plans[stage]:
            cancel_check()
            old=state['stages'][current]
            # Verification replays the retained observations and reads the current
            # regression reference on every request, including a resumed run.
            # Cached solver outputs must never bypass a changed delivery artifact.
            if current != 'verify' and old.get('status')=='completed' and _evidence_ok(run_dir,old) and not force:
                progress({'event':'stage','stage':current,'status':'cached','run_dir':str(run_dir)})
                continue
            downstream={'spatial':['imu','verify','export'],'dynamic':['imu','verify','export'],
                        'imu':['verify','export'],'verify':['export']}.get(current,[])
            for child in downstream:
                state['stages'][child]={'status':'pending','message':'上游步骤重新执行，需重新验证'}
            started=time.monotonic()
            state['stages'][current]={'status':'running','started_at':now()}
            write(state_path,state);progress({'event':'stage','stage':current,'status':'running'})
            if current=='inputs':
                result={'status':'passed','bags':len(check['bags'])}
            elif current=='spatial':
                from . import spatial
                result=spatial.run(project,run_dir,progress,cancel_check)
                spatial_result=read(run_dir/'spatial_result.json')
                write_config(project,run_dir,spatial_result,calibration_only=calibration_only)
            elif current=='dynamic':
                from . import dynamic
                result=dynamic.run(project,run_dir,progress,cancel_check)
            elif current=='imu':
                from . import imu
                result=imu.run(project,run_dir,progress,cancel_check)
                solution=read(run_dir/'reports/imu_calibration/solution.json')
                if result.get('status')=='failed' or solution.get('T_base_imu') is None:
                    raise ValueError('IMU外参未通过可观测性/重复性检查：'+solution.get('status','unknown'))
                write_config(project,run_dir,read(run_dir/'spatial_result.json'),solution,
                             calibration_only=calibration_only)
                # The spatial matrices are unchanged when the seventh sensor is added.
                if state['stages']['spatial'].get('evidence'):
                    state['stages']['spatial']['evidence']['config/calibration.json']=digest(run_dir/'config/calibration.json')
            elif current=='verify':
                required=['spatial']+(['dynamic'] if need_dynamic else [])+(['imu'] if need_imu else [])
                for previous in required:
                    if state['stages'][previous].get('status')!='completed' or not _evidence_ok(run_dir,state['stages'][previous]):
                        raise ValueError(previous+' 尚未完成或保留证据已变化，不能发布验证通过')
                if not (run_dir/'config/calibration.json').exists():
                    raise ValueError('请先完成空间标定')
                if need_imu and not (run_dir/'reports/imu_calibration/solution.json').exists():
                    raise ValueError('IMU已启用，但尚未完成IMU标定')
                result=verify_config(run_dir,calibration_only=calibration_only)
                for module_name in required:
                    module=importlib.import_module('.'+module_name,__package__)
                    verifier=getattr(module,'verify',None)
                    if verifier is not None:
                        result[module_name+'_observation_checks']=verifier(project,run_dir)
                result['reference_comparison']=compare_reference(project,run_dir)
                result['pipeline_sources']={'spatial':state['stages']['spatial'].get('status'),'dynamic':state['stages']['dynamic'].get('status'),'imu':state['stages']['imu'].get('status')}
                result['independent_absolute_accuracy_accepted']=False
                write(run_dir/'reports/verification.json',result)
            else:
                if state['stages']['verify'].get('status')!='completed':
                    raise ValueError('未完成当前配置验证，不能导出交付')
                if not calibration_only:
                    render(project,run_dir,state)
                result=export_delivery(run_dir,calibration_only=calibration_only,cancel_check=cancel_check)
            if current!='export' or not calibration_only:
                cancel_check()
            entry={'status':'completed','started_at':state['stages'][current]['started_at'],'finished_at':now(),
                   'elapsed_s':time.monotonic()-started,'message':'完成','result':result,
                   'evidence':{p:digest(run_dir/p) for p in _evidence(run_dir,current,calibration_only=calibration_only)}}
            state['stages'][current]=entry;write(state_path,state)
            progress({'event':'stage','stage':current,'status':'completed','elapsed_s':entry['elapsed_s']})
        state['status']='completed';state['finished_at']=now();write(state_path,state)
        report=render(project,run_dir,state)
        # Final delivery includes the completed run record, not an in-progress label.
        if 'export' in plans[stage] and not calibration_only:
            result=export_delivery(run_dir)
            state['stages']['export']['evidence']={p:digest(run_dir/p) for p in _evidence(run_dir,'export')}
            write(state_path,state)
        delivery=run_dir/'delivery'
        calibration=run_dir/'config/calibration.yaml'
        if calibration_only:
            if 'export' not in plans[stage]:
                delivery=calibration=None
            else:
                calibration=delivery/'calibration.yaml'
        result={'status':'completed','run_dir':str(run_dir),'report':str(report),
                'calibration':str(calibration) if calibration and calibration.is_file() else None,
                'delivery':str(delivery) if delivery and delivery.is_dir() else None}
        progress({'event':'finished',**result})
        return result
    except BaseException as exc:
        cancelled=isinstance(exc,(CalibrationCancelled,KeyboardInterrupt))
        status='cancelled' if cancelled else 'failed'
        state['status']=status;state['finished_at']=now();state['error']=str(exc)
        if current:
            state['stages'][current].update(status=status,message=str(exc),finished_at=now())
        write(state_path,state);render(project,run_dir,state)
        progress({'event':status,'stage':current,'message':str(exc),'run_dir':str(run_dir)})
        raise


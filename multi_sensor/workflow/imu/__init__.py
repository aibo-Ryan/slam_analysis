"""IMU spatial calibration from recomputed motion, with explicit translation origin."""
from pathlib import Path
import html
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..dynamic.common import enabled,read_json,save_json


def defaults():
    return dict(rotation_integration_steps=40,cv_purge_buffer_s=.20,
        run_cross_validation=True,run_translation_diagnostics=True,
        translation_repeatability_m=.02,maximum_rotation_condition_number=100.,
        maximum_joint_cv_angle_deg=2.)


def _mechanical(project,cfg):
    imu=project.get('imu',{})
    if not imu.get('measurement_center_confirmed',False):return None
    point=np.asarray(imu.get('measurement_center_reference_m'),float)
    if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Confirmed IMU measurement center must contain three finite meter values')
    value=cfg.get('metadata',{}).get('T_base_mechanical_reference',cfg.get('T_base_mechanical_reference'))
    if value is None:raise ValueError('config metadata lacks T_base_mechanical_reference; cannot convert mechanical IMU center')
    t=np.asarray(value,float)
    if t.shape!=(4,4):raise ValueError('T_base_mechanical_reference must be 4x4')
    return (t@np.r_[point,1])[:3]


def _static_check(project,root,out,rotation,progress,cancel_check):
    """Independent static raw IMU against explicitly framed ground observations."""
    evidence=root/'reports/calibration/evidence/planes/ground_planes.json'
    unavailable=dict(status='not_available_without_matched_independent_static_ground_evidence',used_for_fit=False,yaw_validated=False,translation_validated=False)
    if not evidence.exists():save_json(out/'static_validation.json',unavailable);return
    planes=read_json(evidence)
    if not isinstance(planes,list):planes=planes.get('observations',[])
    cfg=read_json(root/'config/calibration.json');cfg=cfg.get('solver_reference',cfg);sensor=next(iter(enabled(project,'imu').values()));Rbi=np.asarray(rotation)
    dynamic_bags={Path(x['bag']).resolve() for x in project.get('data',{}).get('dynamic',[]) if x.get('bag')}
    bags={}
    for collection in project.get('data',{}).values():
        if not isinstance(collection,list):continue
        for item in collection:
            if isinstance(item,dict) and item.get('bag'):bags[Path(item['bag']).name]=Path(item['bag'])
    import rosbag
    observations=[]
    for name in sorted({x.get('bag') for x in planes if x.get('bag')}):
        rows=[x for x in planes if x.get('bag')==name and x.get('sensor') in cfg['sensors']]
        if not rows:continue
        bag_path=Path(rows[0].get('bag_path',bags.get(name,'')))
        if not bag_path.is_file() or bag_path.resolve() in dynamic_bags:continue
        cancel_check();progress('Independent stationary IMU/ground direction: '+name)
        with rosbag.Bag(str(bag_path)) as bag:
            imu=[(t.to_sec(),m) for _,m,t in bag.read_messages(topics=[sensor['topic']])]
        if not imu:continue
        times=np.array([t for t,m in imu]);a=np.array([[m.linear_acceleration.x,m.linear_acceleration.y,m.linear_acceleration.z] for t,m in imu]);w=np.array([[m.angular_velocity.x,m.angular_velocity.y,m.angular_velocity.z] for t,m in imu])
        for plane in rows:
            mask=abs(times-plane['record_stamp'])<=.5
            if mask.sum()<50:continue
            gyro_rms=float(np.sqrt(np.mean(np.sum(w[mask]**2,axis=1))))
            if gyro_rms>.05:continue
            rb=np.asarray(cfg['sensors'][plane['sensor']]['T_base_sensor'])[:3,:3]
            normal=rb@np.asarray(plane['normal']);accel=Rbi@a[mask].mean(0)
            angle=float(np.degrees(np.arccos(np.clip(normal@accel/np.linalg.norm(normal)/np.linalg.norm(accel),-1,1))))
            observations.append(dict(bag=name,sensor=plane['sensor'],fraction=plane.get('fraction'),samples=int(mask.sum()),normal_base=normal.tolist(),accel_mean_imu_m_s2=a[mask].mean(0).tolist(),gyro_vector_rms_rad_s=gyro_rms,angle_deg=angle))
    if not observations:save_json(out/'static_validation.json',unavailable);return
    angle=np.array([x['angle_deg'] for x in observations])
    save_json(out/'static_observations.json',dict(observations=observations,used_for_fit=False,matching='Stationary receipt-time windows +/-0.5s; not a lag estimate'))
    save_json(out/'static_validation.json',dict(status='independent_static_direction_check',samples=len(angle),angle_median_deg=float(np.median(angle)),angle_max_deg=float(angle.max()),angle_rms_deg=float(np.sqrt(np.mean(angle**2))),accel_bias_imu_m_s2=[0,0,0],used_for_fit=False,yaw_validated=False,translation_validated=False,limits='Unsurveyed floor slope and accelerometer bias affect this direction comparison; it does not validate yaw or translation.'))


def _translation(project,root,time_dir,rotation_path,mechanical,options,progress,cancel_check,final_pass):
    from . import translation as m
    lids=[n for n in enabled(project,'lidar') if n in read_json(time_dir/'summary.json')['sensors']]
    out=rotation_path.parent
    if not lids:
        report=dict(status='not_available_no_lidar_trajectory',translation_identified_reliably=False,sensors={})
        save_json(out/'translation.json',report);return report
    m.ROOT=root;m.TIME=time_dir;m.OUT=out;m.SCRATCH=root/'work/imu_calibration/translation'/out.name;m.SCRATCH.mkdir(parents=True,exist_ok=True)
    m.SENSORS=lids;m.FINAL_PASS=final_pass;m.MECHANICAL_ORIGIN=mechanical;m.CANCEL=cancel_check
    results={}
    for name in lids:
        cancel_check();progress('IMU lever-arm observability and model sensitivity: '+name)
        results[name]=m.analyze(name,rotation_path)
    origins=np.array([z['full']['imu_origin_in_base_m'] for z in results.values()])
    separation=max([float(np.linalg.norm(a-b)) for a in origins for b in origins],default=0.)
    tolerance=float(options['translation_repeatability_m'])
    passed=len(results)>=2 and all(z['internal_20mm_diagnostic_gate'] for z in results.values()) and separation<=tolerance
    report=dict(status='conditional_translation_candidate' if passed else 'unreliable_translation_do_not_promote',translation_identified_reliably=bool(passed),sensors=results,
        maximum_independent_lidar_origin_difference_m=separation,
        confirmed_mechanical_origin_m=None if mechanical is None else mechanical.tolist(),
        no_mechanical_position_prior_in_free_fit=True,
        coordinate_definition='r_base is base-to-IMU measurement origin in base axes, meters',
        assessment='Convergence or algebraic full rank does not establish lever-arm accuracy. Pure-lidar drift, gravity/bias degeneracy and weak excitation can prevent a reliable dynamic translation.',
        independent_lidar_trajectory_consistency=m.trajectory_consistency(rotation_path) if len(lids)==2 else None)
    save_json(out/'translation.json',report)
    return report


def _one(project,root,time_dir,out,options,progress,cancel_check):
    from . import rotation as m
    cfg=read_json(root/'config/calibration.json');cfg=cfg.get('solver_reference',cfg);summary=read_json(time_dir/'summary.json')
    imus=enabled(project,'imu')
    if len(imus)!=1:raise ValueError('IMU solve requires exactly one enabled reference IMU')
    imu_id,sensor=next(iter(imus.items()))
    sources={s:v for s,v in project['sensors'].items() if v.get('enabled',True) and v.get('kind') in ['camera','lidar'] and s in summary['sensors']}
    missing=set(sources)-set(cfg['sensors'])
    if missing:raise ValueError('IMU rotation needs the solved spatial chain for: '+', '.join(sorted(missing)))
    if not sources:raise ValueError('IMU rotation needs at least one enabled camera or lidar')
    # The copied equations receive an isolated output context, never frozen observations.
    out.mkdir(parents=True,exist_ok=True)
    m.ROOT=root;m.TIME=time_dir;m.OUT=out;m.SENSORS=list(sources);m.KINDS={s:v['kind'] for s,v in sources.items()}
    m.FINAL_PASS=summary['final_lidar_pass'];m.STEPS=int(options['rotation_integration_steps']);m.CANCEL=cancel_check
    if m.STEPS<10:raise ValueError('rotation_integration_steps must be at least 10')
    m.CV_PURGE_BUFFER_S=max(.20,float(options['cv_purge_buffer_s']))
    m.print=lambda *a,**kw:progress(' '.join(map(str,a)))
    progress('Fit independent IMU rotations and one common rotation from raw-derived motion')
    m.full();cancel_check()
    if options['run_cross_validation']:m.validate()
    else:
        r=read_json(out/'rotation.json');r['validation']=dict(performed=False,joint_leave_one_time_block_out=[],leave_one_source_out=[],independent_leave_one_time_block_out={},sensor_group_fits={},max_joint_temporal_angle_to_full_deg=None);save_json(out/'rotation.json',r)
    m.convergence();m.verify()
    if options['run_cross_validation']:m.plot()
    r=read_json(out/'rotation.json')
    r['method']=r['method'].replace('20-step',str(m.STEPS)+'-step')
    r['installation_continuity']='All sessions belong to the installation declared by this workflow project; no prior robot calibration imported'
    save_json(out/'rotation.json',r)
    mechanical=_mechanical(project,cfg)
    save_json(out/'mechanical_reference.json',dict(measurement_center_confirmed=mechanical is not None,measurement_center_reference_m=project.get('imu',{}).get('measurement_center_reference_m'),T_base_mechanical_reference=cfg.get('metadata',{}).get('T_base_mechanical_reference',cfg.get('T_base_mechanical_reference')),translation_base_m=None if mechanical is None else mechanical.tolist(),source='User-declared measurement center; base conversion comes from current spatial solve, not a previous robot result'))
    if options['run_translation_diagnostics']:
        # Existing diagnostics use the primary canonical time folder. Additional
        # session diagnostics are performed in a separate context by run().
        trans=_translation(project,root,time_dir,out/'rotation.json',mechanical,options,progress,cancel_check,m.FINAL_PASS)
    else:
        trans=dict(status='not_run',translation_identified_reliably=False)
        save_json(out/'translation.json',trans)
    mode=project.get('imu',{}).get('translation_mode','mechanical')
    q=np.asarray(r['R_base_imu']);condition=r['joint']['rotation_jacobian_condition_number']
    cv=r.get('validation',{}).get('max_joint_temporal_angle_to_full_deg')
    rotation_ok=bool(r['joint']['optimizer_success'] and condition<=float(options['maximum_rotation_condition_number']) and (cv is None or cv<=float(options['maximum_joint_cv_angle_deg'])))
    if mode=='mechanical':
        if mechanical is None:raise ValueError('Mechanical IMU translation needs a confirmed measurement center; zero is not substituted')
        position=mechanical;translation_source='confirmed mechanical measurement center transformed by T_base_mechanical_reference'
    elif mode=='dynamic':
        if not trans.get('translation_identified_reliably',False):
            failure=dict(status='failed_dynamic_translation_unreliable',sensor=imu_id,R_base_imu=q.tolist(),T_base_imu=None,translation_m=None,translation_dynamically_identified=False,translation_source='dynamic diagnostic failed; no zero or mechanical fallback',rotation_report='rotation.json',translation_report='translation.json')
            save_json(out/'solution.json',failure);return failure
        position=np.mean([z['full']['imu_origin_in_base_m'] for z in trans['sensors'].values()],axis=0)
        translation_source='mean of agreeing independently fitted lidar lever arms; conditional diagnostic acceptance'
    else:raise ValueError('Unknown IMU translation_mode: '+str(mode))
    T=np.eye(4);T[:3,:3]=q;T[:3,3]=position
    status=('engineering_candidate_dynamic_rotation_mechanical_translation' if mode=='mechanical' else 'conditional_dynamic_extrinsic_candidate') if rotation_ok else 'failed_rotation_observability_or_repeatability'
    solution=dict(status=status,sensor=imu_id,frame_id=sensor.get('frame_id',imu_id),topic=sensor['topic'],base_frame='solver_reference' if project['base'].get('align_to_imu') else cfg.get('base_frame','base_link'),
        expressed_in_intermediate_solver_reference=bool(project['base'].get('align_to_imu')),
        transform_convention='p_solver = T_solver_imu @ p_imu; intermediate reference, meters' if project['base'].get('align_to_imu') else 'p_base = T_base_imu @ p_imu; meters',
        T_base_imu=T.tolist() if rotation_ok else None,T_imu_base=np.linalg.inv(T).tolist() if rotation_ok else None,
        R_base_imu=q.tolist(),translation_m=position.tolist(),quaternion_xyzw=Rotation.from_matrix(q).as_quat().tolist(),rpy_xyz_deg=Rotation.from_matrix(q).as_euler('xyz',degrees=True).tolist(),
        rotation_source='joint raw gyro / independently observed camera and lidar motion; fixed current project spatial chain',translation_source=translation_source,
        translation_dynamically_identified=mode=='dynamic',source_offsets_s=r['source_offsets_s'],
        validation_files=dict(rotation='rotation.json',dynamic_translation='translation.json',independent_static='static_validation.json'),
        limitations=['Source-dependent rotation systematics remain; internal CV does not establish absolute accuracy','Mechanical translation is not claimed as dynamically identified','No online timestamp or bias compensation applied'])
    save_json(out/'solution.json',solution)
    _static_check(project,root,out,q,progress,cancel_check)
    links='<a href="solution.json">空间结果</a> · <a href="rotation.json">旋转拟合与留出</a> · <a href="translation.json">平移可观测性</a> · <a href="rotation_verification.json">数值验证</a>'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>IMU联合标定</title><style>body{font:16px sans-serif;max-width:1050px;margin:40px auto}pre{white-space:pre-wrap}</style><h1>IMU联合标定</h1><p>'+html.escape(status)+'</p><p>旋转由原始数据重新估计；平移来源：'+html.escape(translation_source)+'</p><pre>'+html.escape(str(solution['rpy_xyz_deg']))+' deg\n'+html.escape(str(solution['translation_m']))+' m</pre><p>'+links+'</p>'+('<img style="max-width:100%" src="rotation_consistency.png">' if (out/'rotation_consistency.png').exists() else '')+'<p>时间分段稳定性与数值收敛不代表绝对外参精度；跨源系统差应与结果一同评估。</p>')
    return solution


def run(project,run_dir,progress=print,cancel_check=lambda:None):
    run_dir=Path(run_dir).resolve();options=defaults();options.update(project.get('options',{}).get('imu',{}))
    if not project.get('imu',{}).get('enabled',True):return dict(status='disabled')
    start=time.monotonic();time_dir=run_dir/'reports/time_sync';out=run_dir/'reports/imu_calibration'
    if not (time_dir/'summary.json').is_file():raise ValueError('Run the raw dynamic stage before IMU calibration')
    solution=_one(project,run_dir,time_dir,out,options,progress,cancel_check)
    sessions=read_json(time_dir/'summary.json').get('session_results',{})
    comparisons={}
    for sid,item in sessions.items():
        other_time=Path(item['output'])
        if not other_time.is_absolute():other_time=time_dir/other_time
        if other_time.resolve()==time_dir.resolve():continue
        cancel_check();progress('Independent dynamic session IMU calibration: '+sid)
        other=_one(project,run_dir,other_time,out/'sessions'/sid,options,progress,cancel_check)
        comparisons[sid]=dict(status=other['status'],rotation_difference_to_primary_deg=float((Rotation.from_matrix(solution['R_base_imu']).inv()*Rotation.from_matrix(other['R_base_imu'])).magnitude()*180/np.pi),source_offsets_s=other.get('source_offsets_s',{}),solution='sessions/'+sid+'/solution.json')
    save_json(out/'independent_session_validation.json',dict(performed=bool(comparisons),sessions=comparisons,interpretation='Separately refitted recordings; each retains its own effective timing. Agreement alone is not absolute metrology.'))
    failed=solution['status'].startswith('failed')
    return dict(status='failed' if failed else 'completed',report=str(out/'index.html'),solution=str(out/'solution.json'),sensor=solution['sensor'],result=solution,elapsed_s=time.monotonic()-start)


def _verify_one(project,root,time_dir,out,export_check=True):
    """Replay rotation and accelerometer equations from retained observations."""
    from . import rotation as r,translation as t
    from ..dynamic.common import sha256
    root=Path(root).resolve()
    report=read_json(out/'rotation.json');solution=read_json(out/'solution.json');export_cfg=read_json(root/'config/calibration.json');cfg=export_cfg.get('solver_reference',export_cfg)
    if solution.get('T_base_imu') is None:raise ValueError('No accepted IMU transform was produced')
    r.ROOT=root;r.TIME=time_dir;r.OUT=out;r.SENSORS=list(report['source_R_base_sensor']);r.KINDS={s:project['sensors'][s]['kind'] for s in r.SENSORS}
    r.STEPS=int(project.get('options',{}).get('imu',{}).get('rotation_integration_steps',defaults()['rotation_integration_steps']));r.FINAL_PASS=read_json(time_dir/'summary.json')['final_lidar_pass'];r.CANCEL=lambda:None
    _,ti,gyro,sources=r.load();x=r.parameters(report['joint'],sources);replayed=r.evaluate(sources,ti,gyro,x)
    if r.spatial_snapshot(cfg,sources)[1]!=report['source_spatial_rotation_sha256']:raise ValueError('IMU source spatial rotations/frame/topic changed')
    for p,h in report['input_sha256'].items():
        if sha256(root/p)!=h:raise ValueError('IMU source evidence changed: '+p)
    max_rms=max(abs(z['vector_rms_rad_s']-report['joint']['sources'][s]['residual_vector_rms_rad_s']) for s,z in replayed.items())
    if max_rms>1e-10:raise ValueError('IMU rotation residual replay differs')
    R=np.asarray(solution['R_base_imu']);T=np.asarray(solution['T_base_imu'])
    if not np.allclose(R,report['R_base_imu'],atol=1e-12,rtol=0) or not np.allclose(T[:3,:3],R,atol=1e-12,rtol=0):raise ValueError('IMU solution/rotation mismatch')
    exported=export_cfg['sensors'].get(solution['sensor'])
    expected=np.asarray(export_cfg.get('T_base_solver',np.eye(4)))@T
    if export_check and exported and not np.allclose(exported['T_base_sensor'],expected,atol=1e-10,rtol=0):raise ValueError('Exported IMU transform differs from solution')
    if project.get('imu',{}).get('translation_mode','mechanical')=='mechanical':
        mechanical=_mechanical(project,cfg)
        if mechanical is None or not np.allclose(T[:3,3],mechanical,atol=1e-12,rtol=0):raise ValueError('IMU translation differs from confirmed mechanical center conversion')
    translation=read_json(out/'translation.json');translation_replay={}
    t.ROOT=root;t.OUT=out;t.TIME=time_dir;t.FINAL_PASS=r.FINAL_PASS;t.CANCEL=lambda:None
    for sensor,z in translation.get('sensors',{}).items():
        for p,h in z['source_sha256'].items():
            if sha256(root/p)!=h:raise ValueError('Accelerometer diagnostic source changed: '+p)
        if not np.allclose(cfg['sensors'][sensor]['T_base_sensor'],z['source_parameters']['T_base_lidarInput'],atol=1e-12,rtol=0):raise ValueError('Accelerometer diagnostic spatial input changed')
        data=t.source(sensor,parameters=z['source_parameters']);M,y,c,h=t.matrices(data)
        full=z['full'];v=np.r_[full['imu_origin_in_base_m'],full['gravity_world_m_s2'],full['accelerometer_bias_imu_m_s2']]
        residual=M@v-y;rms=float(np.sqrt(np.mean(np.sum(residual**2,axis=1))))
        if abs(rms-full['window_residual_vector_rms_m_s2'])>1e-9:raise ValueError('Accelerometer/lever-arm residual replay differs: '+sensor)
        translation_replay[sensor]=dict(recomputed_vector_rms_m_s2=rms)
    result=dict(status='passed',scope='Saved raw-derived observations, gyro SO3 residuals, accelerometer rigid-body equations, source fingerprints and exported IMU transform',maximum_rotation_rms_difference_rad_s=max_rms,rotation_sources=replayed,translation_sources=translation_replay,translation_dynamically_identified=solution['translation_dynamically_identified'],source_systematic_disagreement_retained=True,independent_absolute_accuracy_accepted=False)
    save_json(out/'verification.json',result);return result


def verify(project,run_dir):
    """Validate primary export and every separately fitted dynamic session."""
    root=Path(run_dir).resolve();time_dir=root/'reports/time_sync';out=root/'reports/imu_calibration'
    result=_verify_one(project,root,time_dir,out);additional={}
    for sid,item in read_json(time_dir/'summary.json').get('session_results',{}).items():
        directory=Path(item['output'])
        if not directory.is_absolute():directory=time_dir/directory
        if directory.resolve()!=time_dir.resolve():additional[sid]=_verify_one(project,root,directory,out/'sessions'/sid,export_check=False)
    result['additional_sessions']=additional;save_json(out/'verification.json',result);return result

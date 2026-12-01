"""Raw-bag dynamic timing pipeline. Outputs are recording-specific candidates."""
import copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import html
import os
import time
import numpy as np
from .common import enabled,save_json,read_json,sha256


def defaults():
    return dict(image_scale=.5,camera_workers=4,lidar_workers=2,lidar_passes=4,
        voxel_m=.10,range_m=[.7,25.],icp_voxel_m=.18,icp_map_keyframes=7,
        point_time_field='timestamp',point_time_semantics='absolute_seconds',point_time_scale=1.,
        max_scan_span_s=.3,max_point_header_distance_s=2.,
        camera_lag_bounds_s=[-1.5,1.5],lidar_lag_bounds_s=[-.5,.5],
        camera_frame_interval_range_s=None,lidar_max_interval_s=None,
        primary_session=None,motion_sensors=None)


def configure_fit(module,out,options,progress):
    module.OUT=out;module.OPTIONS=options
    module.print=lambda *a,**kw:progress(' '.join(map(str,a)))


def _integrated_rates(t,gyro,a,b,R,bias,shift):
    from scipy.spatial.transform import Rotation
    duration=b-a;query=a[:,None]+duration[:,None]*(np.arange(20)+.5)[None,:]/20+shift
    w=np.stack([np.interp(query,t,gyro[:,k]) for k in range(3)],axis=-1)-bias
    integ=Rotation.identity(len(a))
    for k in range(20):integ=integ*Rotation.from_rotvec(w[:,k]*(duration/20)[:,None])
    r=Rotation.from_matrix(R)
    return (r*integ*r.inv()).as_rotvec()/duration[:,None]


def _zero_and_plot(out,sensors,camera_results,lidar_results,passn):
    from scipy.spatial.transform import Rotation
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import math
    im=np.load(out/'lidar_motion/imu.npz')['data'];series=[]
    for name,item in sensors.items():
        if name in camera_results:
            f=camera_results[name];motion=np.load(out/'camera_motion'/name/'essential_motion.npz')
            a,b,t,g,obs=[motion[k] for k in ['a','b','imu_time','gyro','omega']]
            R=np.asarray(f['R_camera_imu']);bias=np.asarray(f['gyro_bias_imu_rad_s']);lag=f['full_offset_s']
            zero=f['zero_offset_rms_rad_s_after_R_bias_refit'];best=f['rms_rad_s']
            baseline='Zero lag with rotation and bias refitted'
            mid=(a+b)/2
        else:
            f=lidar_results[name];motion=np.load(out/'lidar_motion'/('%s_pass%d_motion.npz'%(name,passn)));odom=np.load(out/'lidar_motion'/('%s_pass%d.npz'%(name,passn)))
            a,b=motion['interval_start'],motion['interval_end'];idx=np.searchsorted(odom['time'],a);rr=Rotation.from_matrix(odom['T'][:,:3,:3]);observed=rr[idx].inv()*rr[idx+1];obs=observed.as_rotvec()/(b-a)[:,None]
            t,g=im[:,0],im[:,2:5];R=np.asarray(f['R_lidarInput_imu']);bias=np.asarray(f['gyro_bias_rad_s']);lag=f['offset_s'];best=f['residual_vector_rms_rad_s'];baseline='Zero lag with the same fitted rotation and bias'
            pred0=_integrated_rates(t,g,a,b,R,bias,0.)
            errors=(observed.inv()*Rotation.from_rotvec(pred0*(b-a)[:,None])).as_rotvec()/(b-a)[:,None]
            zero=float(np.sqrt(np.mean(np.sum(errors**2,axis=1))));mid=(a+b)/2-im[0,0]
        improvement=float((1-best/zero)*100) if zero>0 else 0.
        weak=improvement<5.
        item.update(zero_offset_residual_vector_rms_rad_s=float(zero),best_offset_residual_vector_rms_rad_s=float(best),zero_offset_comparison_model=baseline,rms_improvement_percent_vs_zero=improvement,identification_status='near_zero_or_weakly_identified' if weak else 'effective_nonzero_shift_supported',interpretation='Zero lag is nearly as good; report as near zero/weakly identified rather than a precise nonzero delay' if weak else 'Nonzero effective motion alignment improves the zero-lag model; hardware phase is not established')
        raw=_integrated_rates(t,g,a,b,R,bias,0.);aligned=_integrated_rates(t,g,a,b,R,bias,lag)
        series.append((name,mid,np.linalg.norm(obs,axis=1),np.linalg.norm(raw,axis=1),np.linalg.norm(aligned,axis=1)))
    cols=min(2,len(series));rows=int(math.ceil(len(series)/cols));fig,axes=plt.subplots(rows,cols,figsize=(13,2.8*rows),squeeze=False)
    for ax,(name,mid,observed,zero,aligned) in zip(axes.ravel(),series):
        ax.plot(mid,observed,color='black',lw=1,label='Observed sensor motion')
        ax.plot(mid,zero,color='tab:orange',lw=.8,alpha=.65,label='Gyro, zero lag')
        ax.plot(mid,aligned,color='tab:blue',lw=.8,alpha=.8,label='Gyro, estimated lag')
        ax.set_title(name);ax.set_xlabel('Seconds since first IMU header');ax.set_ylabel('Angular speed (rad/s)');ax.grid(alpha=.2)
    axes.ravel()[0].legend(fontsize=7)
    for ax in axes.ravel()[len(series):]:ax.set_visible(False)
    fig.suptitle('Raw-derived sensor motion versus integrated gyro',fontsize=13);fig.tight_layout(rect=[0,0,1,.95]);(out/'figures').mkdir(exist_ok=True);fig.savefig(out/'figures/motion_alignment.png',dpi=140);plt.close(fig)


def _session(project,bag,out,options,progress,cancel_check):
    from . import raw,camera_fit,lidar_fit,odometry
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    selected=options.get('motion_sensors')
    if selected is not None:
        available={n for n,s in project['sensors'].items() if s.get('enabled',True) and s['kind'] in ['camera','lidar']}
        if not selected or len(set(selected))!=len(selected) or not set(selected)<=available:
            raise ValueError('motion_sensors must select unique enabled cameras/lidars')
        project=copy.deepcopy(project)
        for n,s in project['sensors'].items():
            if s['kind'] in ['camera','lidar']:s['enabled']=n in selected
    audit=raw.clock_and_lidar(project,bag,out,options,progress,cancel_check)
    cams=enabled(project,'camera');lidars=enabled(project,'lidar')
    # Intrinsics are declared inputs, never silently obtained from another project.
    fixed={}
    for name,s in cams.items():
        if s.get('K') is None or s.get('D') is None:raise ValueError('Camera intrinsics missing: '+name)
        fixed[name]={k:s.get(k) for k in ['K','D','camera_model','image_size']}
    save_json(out/'source_snapshot/fixed_camera_intrinsics.json',fixed)
    if cams:
        with ThreadPoolExecutor(max_workers=max(1,min(int(options['camera_workers']),len(cams)))) as pool:
            jobs=[pool.submit(raw.camera,bag,name,s,out/'camera_motion',options,progress,cancel_check) for name,s in cams.items()]
            for job in as_completed(jobs):cancel_check();progress('Camera motion complete: '+str(job.result()))
    configure_fit(camera_fit,out/'camera_motion',options,progress)
    camera_results={}
    for name in cams:
        cancel_check();camera_fit.fit(name);camera_results[name]=camera_fit.refine_integral(name)
    save_json(out/'camera_motion/camera_imu_integrated_solutions.json',list(camera_results.values()))
    odometry.OPTIONS=options;odometry.PROGRESS=progress;odometry.CANCEL=cancel_check
    final_pass=int(options['lidar_passes'])-1
    if final_pass<0:raise ValueError('lidar_passes must be positive')
    # Pure lidar odometry: IMU is never read by the registration/deskew frontend.
    def lidar_path(name):
        for p in range(final_pass+1):
            cancel_check();progress('Lidar-only trajectory '+name+', deskew pass '+str(p))
            odometry.run_odometry(out/'lidar_motion/cache',name,out/'lidar_motion'/('%s_pass%d.npz'%(name,p)),prior=None if p==0 else out/'lidar_motion'/('%s_pass%d.npz'%(name,p-1)))
        return name
    if lidars:
        with ThreadPoolExecutor(max_workers=max(1,min(int(options['lidar_workers']),len(lidars)))) as pool:
            for job in as_completed([pool.submit(lidar_path,name) for name in lidars]):cancel_check();progress('Lidar trajectory complete: '+job.result())
    configure_fit(lidar_fit,out/'lidar_motion',options,progress)
    lidar_results={}
    for name in lidars:
        cancel_check();lidar_fit.fit_motion(name,final_pass);lidar_fit.exact_so3(name,final_pass)
        lidar_results[name]=read_json(out/'lidar_motion'/('%s_pass%d_exact_so3.json'%(name,final_pass)))
    sensors={}
    for name,r in camera_results.items():sensors[name]=dict(topic=cams[name]['topic'],estimated_effective_offset_s=r['full_offset_s'],motion_residual_rms_rad_s=r['rms_rad_s'],usable_motion_intervals=r['usable_intervals'],source='camera_motion/'+name+'/integrated_time_solution.json',auto_applied=False)
    for name,r in lidar_results.items():sensors[name]=dict(topic=lidars[name]['topic'],estimated_effective_offset_s=r['offset_s'],motion_residual_rms_rad_s=r['residual_vector_rms_rad_s'],usable_motion_intervals=r['samples'],source='lidar_motion/%s_pass%d_exact_so3.json'%(name,final_pass),auto_applied=False)
    _zero_and_plot(out,sensors,camera_results,lidar_results,final_pass)
    summary=dict(source_bag=audit['source'],duration_s=audit['duration_record_s'],sensors=sensors,
        reference_imu_topic=next(iter(enabled(project,'imu').values()))['topic'],
        offset_definition='t_imu_label(same motion event) = t_sensor_label + delta_sensor',
        physical_hardware_sync_verified=False,independent_second_recording_validation=False,
        final_lidar_pass=final_pass,raw_frontend_recomputed=True,elapsed_s=time.monotonic()-start,
        options=options,limitations=['Effective motion timing, not hardware firing/exposure phase','Camera parallax/rolling shutter and lidar ICP/deskew affect estimates','Source XYZ remain in each declared input coordinate frame; no additional driver transform applied'])
    save_json(out/'summary.json',summary)
    evidence=['clock_audit/clock_audit.json','clock_audit/timestamps.npz','clock_audit/all_header_record_seq.csv','mcu_audit/summary.json','mcu_audit/clock_messages.json','source_snapshot/fixed_camera_intrinsics.json','lidar_motion/imu.npz','camera_motion/imu.npz']
    for name in cams:evidence += ['camera_motion/'+name+'/'+p for p in ['intervals.json','essential_motion.npz','essential_time_solution.json','integrated_time_solution.json']]
    for name in lidars:evidence += ['lidar_motion/%s_pass%d%s'%(name,final_pass,suffix) for suffix in ['.npz','_motion.npz','_time_fit.json','_exact_so3.json']]
    save_json(out/'provenance.json',dict(raw_frontend_recomputed=True,source_bag_sha256=audit['source']['sha256'],evidence_sha256={p:sha256(out/p) for p in evidence},cache_included_in_evidence_hashes=False))
    import yaml
    (out/'candidate_time_offsets.yaml').write_text(yaml.safe_dump(dict(definition=summary['offset_definition'],recording_specific=True,auto_applied=False,offsets_s={s:z['estimated_effective_offset_s'] for s,z in sensors.items()}),allow_unicode=True,sort_keys=False))
    rows=''.join('<tr><td>%s</td><td>%.3f</td><td>%.5f</td><td>%.5f</td><td>%.2f%%</td><td>%s</td></tr>'%(html.escape(s),z['estimated_effective_offset_s']*1000,z['motion_residual_rms_rad_s'],z['zero_offset_residual_vector_rms_rad_s'],z['rms_improvement_percent_vs_zero'],'近零或弱识别' if z['identification_status']=='near_zero_or_weakly_identified' else '支持有效非零时移') for s,z in sensors.items())
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>动态时间标定</title><style>body{font:16px sans-serif;max-width:1100px;margin:40px auto}td,th{padding:10px;border-bottom:1px solid #ddd}</style><h1>动态时间标定</h1><p>原始 bag 已重新计算。时移定义：t_imu = t_sensor + delta；这些是运动模型下的有效时移，不证明硬同步。不会自动修改原包或在线时钟。</p><table><tr><th>传感器</th><th>delta (ms)</th><th>最佳残差 (rad/s)</th><th>零时移残差</th><th>改善幅度</th><th>识别结论</th></tr>'+rows+'</table><p>相机的零时移对照重新拟合了旋转和偏置；雷达对照保持相同旋转和偏置。改善不足5%标为弱识别诊断，不是置信区间或硬件精度门槛。</p><p><a href="summary.json">完整结果</a> · <a href="clock_audit/clock_audit.json">原始时钟审计</a> · <a href="mcu_audit/summary.json">MCU证据</a> · <a href="candidate_time_offsets.yaml">候选时间参数</a></p><img style="max-width:100%" src="figures/motion_alignment.png">')
    return summary


def run(project,run_dir,progress=print,cancel_check=lambda:None):
    """Run every declared dynamic session from raw data, with explicit primary session."""
    import copy,re
    project=copy.deepcopy(project);run_dir=Path(run_dir).resolve();project['_run_dir']=str(run_dir)
    options=defaults();options.update(project.get('options',{}).get('dynamic',{}))
    datasets=project.get('data',{}).get('dynamic',[])
    if not datasets:raise ValueError('No raw dynamic bag declared')
    primary=options['primary_session'] or datasets[0].get('id','dynamic_0')
    ids=[d.get('id','dynamic_%d'%i) for i,d in enumerate(datasets)]
    if len(set(ids))!=len(ids):raise ValueError('Dynamic session ids must be unique')
    if primary not in ids:raise ValueError('primary_session not found')
    if not enabled(project,'camera') and not enabled(project,'lidar'):raise ValueError('At least one camera or lidar must be enabled')
    os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    out=run_dir/'reports/time_sync';sessions={}
    for i,d in enumerate(datasets):
        sid=ids[i]
        if not re.fullmatch(r'[\w.-]+',str(sid)):raise ValueError('Invalid dynamic session id')
        bag=Path(d['bag']).expanduser().resolve()
        if not bag.is_file():raise FileNotFoundError(bag)
        dest=out if sid==primary else out/'sessions'/sid
        progress('Dynamic raw session: '+str(sid));cancel_check()
        sessions[sid]=dict(output=str(dest),**_session(project,bag,dest,options,progress,cancel_check))
    summary=read_json(out/'summary.json');summary.update(primary_session=primary,session_results={s:dict(output='.' if s==primary else 'sessions/'+s,source_bag=z['source_bag'],sensors=z['sensors']) for s,z in sessions.items()})
    save_json(out/'summary.json',summary)
    return dict(status='completed',report=str(out/'index.html'),summary=str(out/'summary.json'),primary_session=primary,sessions=sessions)


def _verify_one(project,out):
    from scipy.spatial.transform import Rotation
    summary=read_json(out/'summary.json');provenance=read_json(out/'provenance.json')
    for path,h in provenance['evidence_sha256'].items():
        if sha256(out/path)!=h:raise ValueError('Dynamic evidence changed: '+path)
    fixed=read_json(out/'source_snapshot/fixed_camera_intrinsics.json')
    for name,item in fixed.items():
        if not np.allclose(project['sensors'][name]['K'],item['K'],atol=1e-12,rtol=0) or not np.allclose(project['sensors'][name]['D'],item['D'],atol=1e-12,rtol=0):raise ValueError('Camera intrinsics changed after extraction: '+name)
    def exact(t,gyro,a,b,obs,R,bias,shift):
        dur=b-a;query=a[:,None]+dur[:,None]*(np.arange(20)+.5)[None,:]/20+shift
        if query.min()<t[0] or query.max()>t[-1]:raise ValueError('Gyro query lacks source support')
        w=np.stack([np.interp(query,t,gyro[:,k]) for k in range(3)],axis=-1)-bias
        integ=Rotation.identity(len(a))
        for k in range(20):integ=integ*Rotation.from_rotvec(w[:,k]*(dur/20)[:,None])
        r=Rotation.from_matrix(R);e=(obs.inv()*(r*integ*r.inv())).as_rotvec()/dur[:,None]
        return float(np.sqrt(np.mean(np.sum(e*e,axis=1))))
    computed={};p=summary['final_lidar_pass'];im=np.load(out/'lidar_motion/imu.npz')['data']
    for name,item in summary['sensors'].items():
        if name in fixed:
            a=np.load(out/'camera_motion'/name/'essential_motion.npz');fit=read_json(out/'camera_motion'/name/'integrated_time_solution.json')
            obs=Rotation.from_rotvec(a['omega']*(a['b']-a['a'])[:,None]);rms=exact(a['imu_time'],a['gyro'],a['a'],a['b'],obs,np.asarray(fit['R_camera_imu']),np.asarray(fit['gyro_bias_imu_rad_s']),fit['full_offset_s']);expected=fit['rms_rad_s'];lag=fit['full_offset_s']
        else:
            a=np.load(out/'lidar_motion'/('%s_pass%d_motion.npz'%(name,p)));od=np.load(out/'lidar_motion'/('%s_pass%d.npz'%(name,p)));fit=read_json(out/'lidar_motion'/('%s_pass%d_exact_so3.json'%(name,p)))
            ix=np.searchsorted(od['time'],a['interval_start']);rs=Rotation.from_matrix(od['T'][:,:3,:3]);obs=rs[ix].inv()*rs[ix+1]
            rms=exact(im[:,0],im[:,2:5],a['interval_start'],a['interval_end'],obs,np.asarray(fit['R_lidarInput_imu']),np.asarray(fit['gyro_bias_rad_s']),fit['offset_s']);expected=fit['residual_vector_rms_rad_s'];lag=fit['offset_s']
        if abs(rms-expected)>1e-10 or abs(lag-item['estimated_effective_offset_s'])>1e-12:raise ValueError('Dynamic residual/summary mismatch: '+name)
        computed[name]=dict(offset_s=lag,recomputed_vector_rms_rad_s=rms)
    clock=read_json(out/'clock_audit/clock_audit.json');ts=np.load(out/'clock_audit/timestamps.npz')
    count=sum(len(ts[k]) for k in ts.files if k.endswith('__header_ns'))
    if count!=sum(x['count'] for x in clock['topics'].values()):raise ValueError('Clock audit message count mismatch')
    result=dict(status='passed',scope='Retained raw-derived evidence hashes, declared intrinsics, full clock counts and exact gyro/motion residual replay',source_sha256=provenance['source_bag_sha256'],physical_hardware_sync_verified=False,absolute_accuracy_accepted=False,message_count=count,sensor_results=computed)
    save_json(out/'verification.json',result);return result


def verify(project,run_dir):
    out=Path(run_dir)/'reports/time_sync';summary=read_json(out/'summary.json')
    result=_verify_one(project,out);sessions={}
    for sid,item in summary.get('session_results',{}).items():
        directory=Path(item['output'])
        if not directory.is_absolute():directory=out/directory
        if directory.resolve()!=out.resolve():sessions[sid]=_verify_one(project,directory)
    result['additional_sessions']=sessions
    save_json(out/'verification.json',result);return result

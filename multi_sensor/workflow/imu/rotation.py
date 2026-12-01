#!/usr/bin/env python3
"""Estimate one IMU-to-base rotation from retained camera/lidar body rotations.

Reads the fixed spatial chain and retained raw gyro/motion, never writes config.
Delta is added to each sensor time to select the same event on the IMU clock.
All times below use the first IMU header as zero. Output rotations map vectors:
v_base = R_base_imu @ v_imu. Translation is outside this rotational objective.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
TIME = ROOT / 'reports/time_sync'
OUT = ROOT / 'reports/imu_calibration'
SENSORS = []
KINDS = {}
FINAL_PASS = 3
STEPS = 20
CANCEL = lambda: None
CV_PURGE_BUFFER_S = .20
SOURCE_WEIGHT_DESCRIPTION = 'per-source interval-count normalization sqrt(mean(n)/n), applied before soft_l1; not exact equal total robust weight'


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def spatial_snapshot(cfg, sources):
    snapshot={s['name']:dict(R_base_sensor=s['R_base_source'].tolist(),
        frame_id=cfg['sensors'][s['name']]['frame_id'],topic=cfg['sensors'][s['name']]['topic']) for s in sources}
    encoded=json.dumps(snapshot,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return snapshot, hashlib.sha256(encoded).hexdigest()


def load():
    cfg = json.loads((ROOT / 'config/calibration.json').read_text())
    cfg = cfg.get('solver_reference', cfg)
    raw = np.load(TIME / 'lidar_motion/imu.npz')['data']
    ti, gyro = raw[:, 0] - raw[0, 0], raw[:, 2:5]
    camera_sources=[name for name in SENSORS if KINDS[name]=='camera']
    if camera_sources:
        ca=np.load(TIME / ('camera_motion/'+camera_sources[0]+'/essential_motion.npz'))
        assert np.max(abs(ca['imu_time']-ti))<1e-9
        assert np.max(abs(ca['gyro']-gyro))<1e-12
    sources = []
    for s in SENSORS:
        rb = Rotation.from_matrix(np.asarray(cfg['sensors'][s]['T_base_sensor'])[:3, :3])
        if KINDS[s]=='camera':
            d = np.load(TIME / f'camera_motion/{s}/essential_motion.npz')
            a, b = d['a'], d['b']
            obs = Rotation.from_rotvec(d['omega'] * (b-a)[:, None])
            paths = [f'camera_motion/{s}/essential_motion.npz']
        else:
            d = np.load(TIME / f'lidar_motion/{s}_pass{FINAL_PASS}_motion.npz')
            od = np.load(TIME / f'lidar_motion/{s}_pass{FINAL_PASS}.npz')
            idx = np.searchsorted(od['time'], d['interval_start'])
            assert np.max(abs(od['time'][idx] - d['interval_start'])) < 1e-9
            assert np.max(abs(od['time'][idx+1] - d['interval_end'])) < 1e-9
            rs = Rotation.from_matrix(od['T'][:, :3, :3])
            obs = rs[idx].inv() * rs[idx+1]
            a = d['interval_start'] - raw[0, 0]
            b = d['interval_end'] - raw[0, 0]
            paths = [f'lidar_motion/{s}_pass{FINAL_PASS}_motion.npz', f'lidar_motion/{s}_pass{FINAL_PASS}.npz']
        observed = rb * obs * rb.inv()
        sources.append(dict(name=s, a=a, b=b, mid=(a+b)/2, dur=b-a,
                            observed=observed, omega=observed.as_rotvec()/(b-a)[:, None],
                            R_base_source=rb.as_matrix(), paths=paths))
    return cfg, ti, gyro, sources


def subset(source, mask):
    return {k: (v[mask] if k in ['a', 'b', 'mid', 'dur', 'observed', 'omega'] else v)
            for k, v in source.items()}


def coarse(source, ti, gyro):
    """Fresh initialization by a lag scan + centered Wahba; no old fit loaded."""
    integ = cumulative_trapezoid(gyro, ti, axis=0, initial=0)
    y, a, b, dur = [source[k] for k in ['omega', 'a', 'b', 'dur']]
    best = None
    for delta in np.arange(-.25, .250001, .0025):
        avg = np.stack([(np.interp(b+delta, ti, integ[:, j]) -
                         np.interp(a+delta, ti, integ[:, j])) / dur for j in range(3)], axis=1)
        keep = np.ones(len(y), bool)
        for _ in range(3):
            x, z = avg[keep], y[keep]
            r, _ = Rotation.align_vectors(z-z.mean(0), x-x.mean(0))
            bias = x.mean(0) - r.inv().apply(z.mean(0))
            e = np.linalg.norm(r.apply(avg-bias)-y, axis=1)
            keep = e < max(.06, np.percentile(e, 90))
        score = np.mean(np.minimum(e, .12)**2)
        if best is None or score < best[0]:
            best = score, np.r_[r.as_rotvec(), bias, delta]
    return best[1]


def residual_function(sources, ti, gyro, steps=None):
    steps = STEPS if steps is None else steps
    sizes = [len(s['a']) for s in sources]
    a = np.concatenate([s['a'] for s in sources])
    dur = np.concatenate([s['dur'] for s in sources])
    source_index = np.repeat(np.arange(len(sources)), sizes)
    observed = Rotation.concatenate([s['observed'] for s in sources])
    query = a[:, None] + dur[:, None] * (np.arange(steps)+.5)[None, :] / steps
    # Per-source interval-count normalization before soft_l1 (not exact equal robust weight).
    weight = np.sqrt(np.mean(sizes) / np.asarray(sizes))[source_index]

    def raw(x):
        CANCEL()
        q = query + x[6:][source_index, None]
        w = np.stack([np.interp(q, ti, gyro[:, j]) for j in range(3)], axis=-1)-x[3:6]
        integrated = Rotation.identity(len(a))
        for k in range(steps):
            integrated = integrated * Rotation.from_rotvec(w[:, k] * (dur/steps)[:, None])
        r = Rotation.from_rotvec(x[:3])
        pred = r * integrated * r.inv()
        return (observed.inv()*pred).as_rotvec()/dur[:, None]

    def fun(x):
        return (raw(x) * weight[:, None]).ravel()
    return raw, fun


def fit(sources, ti, gyro, x0, steps=None):
    raw, fun = residual_function(sources, ti, gyro, steps)
    steps = np.r_[np.full(6, 1e-5), np.full(len(sources), 1e-4)]
    opt = least_squares(fun, x0, loss='soft_l1', f_scale=.03,
                        bounds=(np.r_[np.full(3, -np.inf), np.full(3, -.1), np.full(len(sources), -.5)],
                                np.r_[np.full(3, np.inf), np.full(3, .1), np.full(len(sources), .5)]),
                        jac=lambda x: approx_derivative(fun, x, method='3-point', abs_step=steps),
                        max_nfev=80, ftol=1e-10, xtol=1e-10, gtol=1e-9)
    x = opt.x
    errors = raw(x)
    r = Rotation.from_rotvec(x[:3])
    result = dict(R_base_imu=r.as_matrix().tolist(), quaternion_xyzw=r.as_quat().tolist(),
                  rpy_xyz_deg=r.as_euler('xyz', degrees=True).tolist(),
                  gyro_bias_imu_rad_s=x[3:6].tolist(),
                  delta_sensor_to_imu_s={s['name']: float(v) for s, v in zip(sources, x[6:])},
                  optimizer_success=bool(opt.success), optimizer_message=opt.message,
                  optimizer_nfev=int(opt.nfev), cost=float(opt.cost), sources={})
    offset = 0
    for s in sources:
        n = len(s['a']); e = np.linalg.norm(errors[offset:offset+n], axis=1)
        eig = np.linalg.eigvalsh(np.cov(s['omega'].T))
        result['sources'][s['name']] = dict(intervals=n, time_range_s=[float(s['mid'].min()), float(s['mid'].max())],
            residual_vector_rms_rad_s=float(np.sqrt(np.mean(e**2))), residual_p95_rad_s=float(np.percentile(e, 95)),
            motion_covariance_eigenvalues_rad2_s2=eig.tolist(), motion_small_to_large_eigenvalue_ratio=float(eig[0]/eig[-1]))
        offset += n
    # Local curvature conditional on this observation/spatial model, not hardware accuracy.
    j = opt.jac
    nuisance = j[:, 3:]
    projected = j[:, :3] - nuisance @ np.linalg.lstsq(nuisance, j[:, :3], rcond=None)[0]
    sv = np.linalg.svd(projected, compute_uv=False)
    result['rotation_jacobian_singular_values_after_bias_lag_elimination'] = sv.tolist()
    result['rotation_jacobian_condition_number'] = float(sv[0]/sv[-1])
    return result, x


def rotation_angle(a, b):
    return float((Rotation.from_matrix(a).inv()*Rotation.from_matrix(b)).magnitude()*180/np.pi)


def parameters(result, sources):
    return np.r_[Rotation.from_matrix(result['R_base_imu']).as_rotvec(),
                 result['gyro_bias_imu_rad_s'],
                 [result['delta_sensor_to_imu_s'][s['name']] for s in sources]]


def evaluate(sources, ti, gyro, x):
    e = residual_function(sources, ti, gyro)[0](x)
    out = {}; i = 0
    for s in sources:
        n = len(s['a']); v = np.linalg.norm(e[i:i+n], axis=1)
        out[s['name']] = dict(intervals=n, vector_rms_rad_s=float(np.sqrt(np.mean(v**2))), p95_rad_s=float(np.percentile(v,95)))
        i += n
    return out


def full():
    cfg, ti, gyro, sources = load()
    independent = {}; xs = {}
    for s in sources:
        CANCEL()
        r, x = fit([s], ti, gyro, coarse(s, ti, gyro))
        independent[s['name']], xs[s['name']] = r, x
        print('INDEPENDENT', s['name'], r['rpy_xyz_deg'], r['delta_sensor_to_imu_s'], flush=True)
    q0 = Rotation.from_rotvec(np.stack([v[:3] for v in xs.values()])).mean().as_rotvec()
    x0 = np.r_[q0, np.median(np.stack([v[3:6] for v in xs.values()]), axis=0), [xs[s['name']][6] for s in sources]]
    joint, x = fit(sources, ti, gyro, x0)
    for s in independent:
        independent[s]['angle_to_joint_deg'] = rotation_angle(independent[s]['R_base_imu'], joint['R_base_imu'])
    pairwise = {s: {t: rotation_angle(independent[s]['R_base_imu'], independent[t]['R_base_imu']) for t in SENSORS} for s in SENSORS}
    prefix=TIME.relative_to(ROOT).as_posix()
    paths = [prefix+'/lidar_motion/imu.npz']
    paths += [prefix+'/'+p for s in sources for p in s['paths']]
    hashes = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
    snapshot, spatial_sha=spatial_snapshot(cfg,sources)
    report = dict(status='candidate_pending_cross_validation',
        method='Independent lag-scan centered Wahba initialization; exact 20-step midpoint SO(3) integration; robust common rotation + common gyro bias + per-source lag',
        transform_convention='v_base = R_base_imu @ v_imu; no translation in this objective',
        relative_rotation_convention='body relative rotation R_world_sensor(t0).T @ R_world_sensor(t1); camera background scene rotation already inverted in retained omega',
        time_convention='t_imu_header(same event) = t_sensor + delta_sensor_to_imu_s; all times relative to first IMU header',
        gyro_bias_convention='gyro_true_imu = gyro_measured_imu - gyro_bias_imu_rad_s',
        installation_continuity='User confirmed dynamic and static calibration use unchanged installation',
        coordinate_definition_version=cfg.get('coordinate_definition_version','workflow_project_base'),
        imu_samples=len(ti), imu_duration_s=float(ti[-1]-ti[0]), raw_gyro_covariance_eigenvalues=np.linalg.eigvalsh(np.cov(gyro.T)).tolist(),
        source_R_base_sensor={s['name']:s['R_base_source'].tolist() for s in sources},
        source_spatial_rotation_snapshot=snapshot,source_spatial_rotation_sha256=spatial_sha,
        loss=dict(name='soft_l1',component_scale_rad_s=.03,source_weights=SOURCE_WEIGHT_DESCRIPTION),
        initialization='Fresh lag grid [-0.25,0.25]s step 2.5ms + centered Wahba; no earlier nuisance rotations read',
        independent_sources=independent, independent_pairwise_angle_deg=pairwise,
        maximum_independent_pair_angle_deg=max(v for row in pairwise.values() for v in row.values()),
        joint=joint, R_base_imu=joint['R_base_imu'], source_offsets_s=joint['delta_sensor_to_imu_s'], input_sha256=hashes,
        limitations=['Single dynamic session; camera parallax/rolling shutter and lidar ICP/deskew errors remain',
                    'Known camera/lidar spatial chain treated as fixed; its systematic errors are not included in local Jacobian',
                    'Source-dependent disagreement must be reported; a shared rotation is a compromise, not six independent precision confirmations',
                    'Rotation objective contains no lever arm and cannot supply IMU translation',
                    'Estimated lags are effective motion alignments, not exposure/firing hardware synchronization proof'])
    save(OUT/'rotation.json', report)
    scratch = ROOT/'work/imu_calibration/rotation'; scratch.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(scratch/'full_parameters.npz', joint=x, **xs)
    print('JOINT', joint['rpy_xyz_deg'], joint['delta_sensor_to_imu_s'], flush=True)


def temporal_split(sources, left, right, last):
    test=[(s['mid']>=left)&(s['mid']<=(right if last else right-1e-9)) for s in sources]
    # Reject every training interval intersecting the entire expanded holdout block.
    train=[(s['b']<left-CV_PURGE_BUFFER_S)|(s['a']>right+CV_PURGE_BUFFER_S) for s in sources]
    return train,test


def annotate_validation(report):
    report['loss']['source_weights']=SOURCE_WEIGHT_DESCRIPTION
    v=report['validation']
    v['joint_time_block_purge']=dict(buffer_s=CV_PURGE_BUFFER_S,
        training_rule='Keep interval only if end < heldout_left - 0.20s OR start > heldout_right + 0.20s; reject touching intervals',
        test_rule='Original interval midpoint inside heldout block; training purge uses full interval endpoints',
        scope='Purged joint rotation/bias/per-source-lag cross-validation; no shared endpoint frames or integrated gyro snippets at the fitted lags')
    v['independent_time_block_scope']='Internal non-purged midpoint-split consistency only; adjacent train/test intervals can share endpoint frames or gyro snippets; not independent holdout validation'
    for folds in v['independent_leave_one_time_block_out'].values():
        for fold in folds: fold['validation_scope']=v['independent_time_block_scope']
    v['leave_one_source_out_scope']='Rotation-transfer consistency only: the excluded source lag used for scoring is taken from its own independent full-data fit; this does not test complete spatiotemporal generalization'
    for fold in v['leave_one_source_out']:
        fold['excluded_source_lag_origin']='Own independent full-data fit, including the excluded source data'
        fold['validation_scope']=v['leave_one_source_out_scope']
    v['interpretation']='Purged joint time-block CV tests internal motion generalization. Independent source time-block fits are non-purged diagnostics; leave-one-source-out uses the excluded source own full-fit lag. Source/group disagreement includes fixed spatial-chain and motion-estimator systematics; no subdegree absolute accuracy claim.'


def joint_fold(sources, ti, gyro, x, left, right, last, reference_r):
    train_masks,test_masks=temporal_split(sources,left,right,last)
    train=[subset(s,m) for s,m in zip(sources,train_masks)]
    test=[subset(s,m) for s,m in zip(sources,test_masks)]
    z,xx=fit(train,ti,gyro,x)
    z['held_out_time_s']=[float(left),float(right)]
    z['angle_to_full_joint_deg']=rotation_angle(z['R_base_imu'],reference_r)
    z['held_out_residuals']=evaluate(test,ti,gyro,xx)
    z['purge_buffer_s']=CV_PURGE_BUFFER_S
    z['purged_training_intervals_per_source']={s['name']:int((~test_mask).sum()-train_mask.sum()) for s,test_mask,train_mask in zip(sources,test_masks,train_masks)}
    # Confirm interval and gyro-query separation after applying the fold's fitted lags.
    for prefix,shift in [('sensor',np.zeros(len(sources))),('gyro',xx[6:])]:
        ta=np.concatenate([s['a'][m]+d for s,m,d in zip(sources,test_masks,shift)])
        tb=np.concatenate([s['b'][m]+d for s,m,d in zip(sources,test_masks,shift)])
        ra=np.concatenate([s['a'][m]+d for s,m,d in zip(sources,train_masks,shift)])
        rb=np.concatenate([s['b'][m]+d for s,m,d in zip(sources,train_masks,shift)])
        before=rb[rb<ta.min()];after=ra[ra>tb.max()]
        gaps=([float(ta.min()-before.max())] if len(before) else [])+([float(after.min()-tb.max())] if len(after) else [])
        assert np.all((rb<ta.min())|(ra>tb.max()))
        z[f'minimum_train_to_test_{prefix}_interval_gap_s']=min(gaps)
    return z


def purge_cv():
    cfg,ti,gyro,sources=load()
    report=json.loads((OUT/'rotation.json').read_text())
    x=parameters(report['joint'],sources)
    edges=report['validation']['time_blocks_relative_first_imu_s']
    folds=[]
    for k in range(3):
        z=joint_fold(sources,ti,gyro,x,edges[k],edges[k+1],k==2,report['R_base_imu'])
        folds.append(z)
        print('PURGED TEMPORAL JOINT',k,z['rpy_xyz_deg'],z['angle_to_full_joint_deg'],z['minimum_train_to_test_gyro_interval_gap_s'],flush=True)
    report['validation']['joint_leave_one_time_block_out']=folds
    report['validation']['max_joint_temporal_angle_to_full_deg']=max(z['angle_to_full_joint_deg'] for z in folds)
    annotate_validation(report)
    save(OUT/'rotation.json',report)


def validate():
    cfg,ti,gyro,sources=load()
    report=json.loads((OUT/'rotation.json').read_text())
    x=parameters(report['joint'],sources)
    edges=np.linspace(max(s['mid'].min() for s in sources),min(s['mid'].max() for s in sources),4)
    folds=[];individual={s['name']:[] for s in sources}
    for k in range(3):
        CANCEL()
        folds.append(joint_fold(sources,ti,gyro,x,edges[k],edges[k+1],k==2,report['R_base_imu']))
        # Retain the original per-source internal midpoint-split diagnostic.
        for source in sources:
            m=(source['mid']>=edges[k])&(source['mid']<=(edges[k+1] if k==2 else edges[k+1]-1e-9))
            r,xx=fit([subset(source,~m)],ti,gyro,parameters(report['independent_sources'][source['name']],[source]))
            r['held_out_time_s']=[float(edges[k]),float(edges[k+1])]
            r['held_out_residuals']=evaluate([subset(source,m)],ti,gyro,xx)
            r['angle_to_own_full_fit_deg']=rotation_angle(r['R_base_imu'],report['independent_sources'][source['name']]['R_base_imu'])
            individual[source['name']].append(r)
    excluded=[]
    if len(sources)>1:
        for i,source in enumerate(sources):
            CANCEL();others=[s for j,s in enumerate(sources) if j!=i]
            r,xx=fit(others,ti,gyro,np.r_[x[:6],np.delete(x[6:],i)])
            lag=report['independent_sources'][source['name']]['delta_sensor_to_imu_s'][source['name']]
            r.update(excluded_source=source['name'],angle_to_full_joint_deg=rotation_angle(r['R_base_imu'],report['R_base_imu']),excluded_source_residual_with_independent_lag=evaluate([source],ti,gyro,np.r_[xx[:6],lag]))
            excluded.append(r)
    groups={}
    for name,kind in [('cameras_only','camera'),('lidars_only','lidar')]:
        inds=[i for i,s in enumerate(sources) if KINDS[s['name']]==kind]
        if not inds:continue
        r,xx=fit([sources[i] for i in inds],ti,gyro,np.r_[x[:6],x[6:][inds]])
        r['angle_to_full_joint_deg']=rotation_angle(r['R_base_imu'],report['R_base_imu']);groups[name]=r
    report['validation']=dict(time_blocks_relative_first_imu_s=edges.tolist(),joint_leave_one_time_block_out=folds,independent_leave_one_time_block_out=individual,leave_one_source_out=excluded,sensor_group_fits=groups,cameras_to_lidars_rotation_angle_deg=rotation_angle(groups['cameras_only']['R_base_imu'],groups['lidars_only']['R_base_imu']) if len(groups)==2 else None,max_joint_temporal_angle_to_full_deg=max(r['angle_to_full_joint_deg'] for r in folds),max_excluded_source_angle_to_full_deg=max([r['angle_to_full_joint_deg'] for r in excluded],default=0.),max_independent_temporal_angle_to_own_full_deg={s:max(r['angle_to_own_full_fit_deg'] for r in rr) for s,rr in individual.items()},independent_second_recording=False)
    annotate_validation(report);report['status']='estimated_with_reported_source_dependent_systematics';save(OUT/'rotation.json',report)


def verify():
    """Read-only verification of the retained result, including discretization."""
    cfg,ti,gyro,sources=load()
    report=json.loads((OUT/'rotation.json').read_text())
    x=parameters(report['joint'],sources)
    r=np.asarray(report['R_base_imu'])
    checks={}
    checks['rotation_orthogonality_max_error']=float(np.max(abs(r.T@r-np.eye(3))))
    checks['rotation_determinant']=float(np.linalg.det(r))
    checks['source_fixed_rotation_max_element_change']=max(float(np.max(abs(s['R_base_source']-report['source_R_base_sensor'][s['name']]))) for s in sources)
    checks['source_spatial_rotation_sha256_unchanged']=spatial_snapshot(cfg,sources)[1]==report['source_spatial_rotation_sha256']
    reproduced=evaluate(sources,ti,gyro,x)
    checks['maximum_reproduced_source_rms_difference_rad_s']=max(abs(z['vector_rms_rad_s']-report['joint']['sources'][s]['residual_vector_rms_rad_s']) for s,z in reproduced.items())
    e20=residual_function(sources,ti,gyro,20)[0](x)
    e40=residual_function(sources,ti,gyro,40)[0](x)
    diff=np.linalg.norm(e20-e40,axis=1)
    checks['20_to_40_step_residual_vector_difference_rms_rad_s']=float(np.sqrt(np.mean(diff**2)))
    checks['20_to_40_step_residual_vector_difference_max_rad_s']=float(np.max(diff))
    e80=residual_function(sources,ti,gyro,80)[0](x)
    e160=residual_function(sources,ti,gyro,160)[0](x)
    checks['80_to_160_step_residual_vector_difference_max_rad_s']=float(np.max(np.linalg.norm(e80-e160,axis=1)))
    conv=json.loads((OUT/'rotation_integration_convergence.json').read_text())
    checks['reference_to_refined_rotation_change_deg']=conv['refits'][str(STEPS*4)]['angle_to_reference_joint_deg']
    checks['motion_and_raw_gyro_hashes_unchanged']=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in report['input_sha256'].items())
    checks['all_optimizer_success']=all([report['joint']['optimizer_success']]+[z['optimizer_success'] for z in report['independent_sources'].values()]+[z['optimizer_success'] for z in report['validation']['joint_leave_one_time_block_out']]+[z['optimizer_success'] for z in report['validation']['leave_one_source_out']]+[z['optimizer_success'] for values in report['validation']['independent_leave_one_time_block_out'].values() for z in values])
    checks['numerical_checks_passed']=bool(checks['rotation_orthogonality_max_error']<1e-12 and abs(checks['rotation_determinant']-1)<1e-12 and checks['source_fixed_rotation_max_element_change']<1e-12 and checks['source_spatial_rotation_sha256_unchanged'] and checks['maximum_reproduced_source_rms_difference_rad_s']<1e-10 and checks['80_to_160_step_residual_vector_difference_max_rad_s']<.001 and checks['reference_to_refined_rotation_change_deg']<.02 and checks['motion_and_raw_gyro_hashes_unchanged'] and checks['all_optimizer_success'])
    checks['interpretation']='Numerical/model consistency only. Does not validate absolute extrinsic accuracy or hardware synchronization; source systematic disagreement remains.'
    save(OUT/'rotation_verification.json',checks)
    print(json.dumps(checks,indent=2),flush=True)
    if not checks['numerical_checks_passed']:
        change = checks['reference_to_refined_rotation_change_deg']
        if change >= .02:
            raise ValueError(f'IMU旋转积分未收敛：{STEPS} 步与 {STEPS*4} 步重拟合相差 {change:.4f}°，超过 0.02° 门限。')
        raise ValueError('IMU旋转未通过数值一致性验证，详见 rotation_verification.json。')
    return checks


def convergence():
    cfg,ti,gyro,sources=load()
    report=json.loads((OUT/'rotation.json').read_text())
    x=parameters(report['joint'],sources)
    changes=[]; previous=None
    for n in [STEPS,STEPS*2,STEPS*4,STEPS*8]:
        e=residual_function(sources,ti,gyro,n)[0](x)
        if previous is not None:
            d=np.linalg.norm(e-previous,axis=1)
            changes.append(dict(steps=n,compared_to_steps=n//2,residual_difference_rms_rad_s=float(np.sqrt(np.mean(d*d))),residual_difference_max_rad_s=float(d.max())))
        previous=e
    refits={}
    for n in [STEPS*2,STEPS*4]:
        z,xx=fit(sources,ti,gyro,x,steps=n)
        z['angle_to_reference_joint_deg']=rotation_angle(z['R_base_imu'],report['R_base_imu'])
        z['max_lag_change_from_reference_s']=max(abs(z['delta_sensor_to_imu_s'][s]-report['source_offsets_s'][s]) for s in SENSORS)
        refits[str(n)]=z
    save(OUT/'rotation_integration_convergence.json',dict(reference_steps=STEPS,residual_discretization_changes=changes,refits=refits,
        interpretation='Configured integration resolution is compared with 2x/4x refits and 8x residual evaluation. The numerical convergence gate remains 0.02 degrees; timing changes are model sensitivities, not hardware synchronization.'))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=json.loads((OUT/'rotation.json').read_text())
    y=np.arange(len(SENSORS))
    full=np.array([r['independent_sources'][s]['rpy_xyz_deg'] for s in SENSORS])
    temporal=np.array([[z['rpy_xyz_deg'] for z in r['validation']['independent_leave_one_time_block_out'][s]] for s in SENSORS])
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    for k,(ax,label) in enumerate(zip(axes,['Roll','Pitch','Yaw'])):
        for i,s in enumerate(SENSORS):
            color='tab:blue' if KINDS[s]=='camera' else 'tab:orange'
            ax.plot(temporal[i,:,k],[i]*3,'|',color=color,markersize=10,alpha=.65)
            ax.plot(full[i,k],i,'o',color=color,label='Independent full fit' if i==0 else None)
        ax.axvline(r['joint']['rpy_xyz_deg'][k],color='black',label='Common full fit')
        for z in r['validation']['joint_leave_one_time_block_out']:
            ax.axvline(z['rpy_xyz_deg'][k],color='gray',alpha=.35,linestyle=':')
        ax.set_xlabel(f'{label} (deg)')
        ax.grid(alpha=.2)
    axes[0].set_yticks(y,SENSORS)
    axes[0].invert_yaxis()
    axes[0].legend(loc='best',fontsize=8)
    fig.suptitle('IMU to base rotation: independent sources and common fit',fontsize=13)
    fig.text(.5,.02,'Circles: full fits. Colored ticks: non-purged source splits. Gray: purged joint splits with 0.20s buffer.\nSource disagreement includes spatial-chain and motion-estimation systematics; these ranges are not absolute-accuracy confidence intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.1,1,.94])
    fig.savefig(OUT/'rotation_consistency.png',dpi=160)
    plt.close(fig)

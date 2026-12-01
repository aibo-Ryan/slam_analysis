#!/usr/bin/env python3
"""Refit time offsets from retained motion observations; no live settings changed."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares,minimize_scalar
OPTIONS={}
from scipy.optimize._numdiff import approx_derivative
from scipy.integrate import cumulative_trapezoid
OUT=None  # Set by dynamic.run
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def fit_motion(sensor,passn):
 data=np.load(OUT/'imu.npz')['data'];odom=np.load(OUT/f'{sensor}_pass{passn}.npz');t=odom['time'];poses=odom['T'];valid=odom['valid'];it=data[:,0];iw=data[:,2:5];integ=cumulative_trapezoid(iw,it,axis=0,initial=0)
 dr=Rotation.from_matrix(poses[:-1,:3,:3]).inv()*Rotation.from_matrix(poses[1:,:3,:3]);dur=np.diff(t);wl=dr.as_rotvec()/dur[:,None];mid=(t[:-1]+t[1:])/2
 mask=valid[:-1]&valid[1:]&(dur<(OPTIONS.get('lidar_max_interval_s') or 1.5*np.median(dur)))&(mid>it[0]+.65)&(mid<it[-1]-.65)&(np.linalg.norm(wl,axis=1)<2)
 if mask.sum()<30:raise ValueError('Too few lidar motion intervals: '+sensor)
 t0=t[:-1][mask];t1=t[1:][mask];wl=wl[mask];mid=mid[mask];duration=t1-t0
 def wi_delta(delta,sel):
  ends=np.stack([t0[sel]+delta,t1[sel]+delta]);vals=np.stack([np.interp(ends,it,integ[:,j])for j in range(3)],axis=-1);return(vals[1]-vals[0])/duration[sel,None]
 def fit(sel):
  y=wl[sel];profile=[];best=None
  for delta in np.arange(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0],OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1]+.000001,.0025):
   x=wi_delta(delta,sel);r,_=Rotation.align_vectors(y-y.mean(0),x-x.mean(0));b=x.mean(0)-r.inv().apply(y.mean(0));e=r.apply(x-b)-y;score=float(np.mean(np.sum(e*e,axis=1)));profile.append([float(delta),score])
   if best is None or score<best[0]:best=(score,delta,r,b)
  def residual(z):return(Rotation.from_rotvec(z[:3]).apply(wi_delta(z[6],sel)-z[3:6])-y).ravel()
  opt=least_squares(residual,np.r_[best[2].as_rotvec(),best[3],best[1]],bounds=(np.r_[[-np.inf]*6,OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0]],np.r_[[np.inf]*6,OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1]]),loss='soft_l1',f_scale=.025,jac=lambda z:approx_derivative(residual,z,method='3-point',abs_step=np.r_[np.full(6,1e-5),1e-4]),max_nfev=120,xtol=1e-11,ftol=1e-11,gtol=1e-10)
  err=residual(opt.x).reshape(-1,3);signal=y-y.mean(0);mse=float(np.mean(np.sum(err*err,axis=1)));var=float(np.mean(np.sum(signal*signal,axis=1)))
  return {'offset_s':float(opt.x[6]),'R_lidarInput_imu':Rotation.from_rotvec(opt.x[:3]).as_matrix().tolist(),'gyro_bias_rad_s':opt.x[3:6].tolist(),'residual_vector_rms_rad_s':float(np.sqrt(mse)),'gyro_signal_vector_rms_rad_s':float(np.sqrt(var)),'explained_variance':float(1-mse/var),'motion_eigenvalues':np.linalg.eigvalsh(np.cov(y.T)).tolist(),'optimizer_success':bool(opt.success),'samples':len(y),'profile':profile,'time_range_s':[float(mid[sel].min()),float(mid[sel].max())]}
 allsel=np.arange(len(mid));full=fit(allsel);folds=[];edges=np.linspace(mid.min(),mid.max(),5)
 for a,b in zip(edges[:-1],edges[1:]):
  test=(mid>=a)&(mid<=b);train=~test
  if train.sum()<30 or test.sum()<15:continue
  fold=fit(np.flatnonzero(train));r=Rotation.from_matrix(fold['R_lidarInput_imu']);bias=np.array(fold['gyro_bias_rad_s']);err=r.apply(wi_delta(fold['offset_s'],np.flatnonzero(test))-bias)-wl[test]
  fold['held_out_interval_s']=[float(a),float(b)];fold['held_out_samples']=int(test.sum());fold['held_out_vector_rms_rad_s']=float(np.sqrt(np.mean(np.sum(err*err,axis=1))));folds.append(fold)
 segments=[]
 for a,b in zip(edges[:-1],edges[1:]):
  sel=(mid>=a)&(mid<=b)
  if sel.sum()>20:
   z=fit(np.flatnonzero(sel));segments.append(z)
 fixed_segments=[]
 fixed_r=Rotation.from_matrix(full['R_lidarInput_imu']);fixed_bias=np.array(full['gyro_bias_rad_s'])
 def fixed_score(delta,sel):
  e=fixed_r.apply(wi_delta(delta,sel)-fixed_bias)-wl[sel]
  return float(np.mean(np.sum(e*e,axis=1)))
 def fixed_objective(delta,sel):
  e=fixed_r.apply(wi_delta(delta,sel)-fixed_bias)-wl[sel]
  return float(np.mean(np.sum(2*.025**2*(np.sqrt(1+(e/.025)**2)-1),axis=1)))
 for a,b in zip(edges[:-1],edges[1:]):
  sel=np.flatnonzero((mid>=a)&(mid<=b))
  if len(sel)<20:continue
  grid=np.arange(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0],OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1]+.000001,.0025);scores=np.array([fixed_objective(d,sel)for d in grid]);j=int(np.argmin(scores));opt=minimize_scalar(lambda d:fixed_objective(d,sel),bounds=(max(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0],grid[j]-.005),min(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1],grid[j]+.005)),method='bounded',options={'xatol':1e-7})
  fixed_segments.append({'time_range_s':[float(a),float(b)],'samples':len(sel),'offset_s':float(opt.x),'residual_vector_rms_rad_s':float(np.sqrt(fixed_score(opt.x,sel))),'full_model_offset_residual_vector_rms_rad_s':float(np.sqrt(fixed_score(full['offset_s'],sel))),'rotation_and_bias':'fixed from full fit; conditional segment timing check'})
 rng=np.random.default_rng(20261109);block=np.floor((mid-mid.min())/2).astype(int);blocks=np.unique(block);boot=[]
 for _ in range(100):
  sel=np.concatenate([np.flatnonzero(block==k)for k in rng.choice(blocks,len(blocks),replace=True)])
  opt=minimize_scalar(lambda d:fixed_objective(d,sel),bounds=(max(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0],full['offset_s']-.1),min(OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1],full['offset_s']+.1)),method='bounded',options={'xatol':1e-6})
  boot.append(float(opt.x))
 profile=np.asarray(full['profile']);away=np.abs(profile[:,0]-full['offset_s'])>.05
 full['profile_best_mse']=float(profile[:,1].min());full['profile_best_away_50ms_mse']=float(profile[away,1].min()) if away.any() else None;full['profile_away_50ms_mse_ratio']=float(profile[away,1].min()/profile[:,1].min()) if away.any() else None
 full['conditional_block_bootstrap']={'block_s':2.,'replicates':100,'offset_p025_p50_p975_s':np.quantile(boot,[.025,.5,.975]).tolist(),'rotation_bias':'fixed at full-fit values; conditional random consistency only, not total hardware accuracy','all_offsets_s':boot}
 result={'sensor':sensor,'pass':passn,'time_convention':'t_imu_header = actual_lidar_point_mid + offset_s; to place IMU on lidar time subtract offset','method':'independent lidar-only local-map ICP, interval-integrated raw gyro, free rotation/bias and shift; no receipt-time matching in fit','input_clouds':'already driver-transformed per-topic XYZ','full':full,'leave_one_temporal_quarter_out':folds,'independent_quarter_fits':segments,'fixed_rotation_bias_quarter_offsets':fixed_segments,'accepted_motion_pairs':len(mid),'total_motion_pairs':len(t)-1,'odometry_source':str(OUT/f'{sensor}_pass{passn}.npz'),'limitations':'single recording; scan deskew and spatial motion model affect the conditional estimate; not hardware firing/exposure truth'}
 result['time_block_cv_scope']='Internal non-purged midpoint splits; boundary intervals can share endpoint frames/gyro snippets; not independent validation'
 save(OUT/f'{sensor}_pass{passn}_time_fit.json',result);np.savez_compressed(OUT/f'{sensor}_pass{passn}_motion.npz',time=mid,angular_velocity=wl,interval_start=t0,interval_end=t1)
 print('FIT',sensor,passn,'offset',full['offset_s'],'rms',full['residual_vector_rms_rad_s'],'R2',full['explained_variance'],'folds',[x['offset_s']for x in folds],'segments',[x['offset_s']for x in segments],flush=True)

def exact_so3(sensor,passn):
 data=np.load(OUT/'imu.npz')['data'];odom=np.load(OUT/f'{sensor}_pass{passn}.npz');motion=np.load(OUT/f'{sensor}_pass{passn}_motion.npz');fit=json.loads((OUT/f'{sensor}_pass{passn}_time_fit.json').read_text())['full']
 it=data[:,0];gyro=data[:,2:5];start=motion['interval_start'];end=motion['interval_end'];dur=end-start;idx=np.searchsorted(odom['time'],start);Rs=Rotation.from_matrix(odom['T'][:,:3,:3]);observed=Rs[idx].inv()*Rs[idx+1];q=start[:,None]+dur[:,None]*(np.arange(20)+.5)[None,:]/20
 def residual(z):
  wi=np.stack([np.interp(q+z[6],it,gyro[:,j])for j in range(3)],axis=-1)-z[3:6]
  delta=Rotation.identity(len(start))
  for k in range(20):delta=delta*Rotation.from_rotvec(wi[:,k]*(dur/20)[:,None])
  r=Rotation.from_rotvec(z[:3]);predicted=r*delta*r.inv()
  return ((observed.inv()*predicted).as_rotvec()/dur[:,None]).ravel()
 x0=np.r_[Rotation.from_matrix(fit['R_lidarInput_imu']).as_rotvec(),fit['gyro_bias_rad_s'],fit['offset_s']]
 opt=least_squares(residual,x0,jac=lambda z:approx_derivative(residual,z,method='3-point',abs_step=np.r_[np.full(6,1e-5),1e-4]),bounds=(np.r_[[-np.inf]*6,OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[0]],np.r_[[np.inf]*6,OPTIONS.get('lidar_lag_bounds_s',[-.5,.5])[1]]),loss='soft_l1',f_scale=.025,max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
 e=residual(opt.x).reshape(-1,3);result={'sensor':sensor,'pass':passn,'time_convention':'t_imu_header = actual_lidar_point_mid + offset_s; subtract offset from IMU to place on lidar clock','method':'20-step midpoint SO(3) raw-gyro integration conjugated by free spatial rotation; free bias and lag; absolute central finite differences','optimizer_success':bool(opt.success),'optimizer_message':opt.message,'nfev':int(opt.nfev),'offset_s':float(opt.x[6]),'R_lidarInput_imu':Rotation.from_rotvec(opt.x[:3]).as_matrix().tolist(),'gyro_bias_rad_s':opt.x[3:6].tolist(),'residual_vector_rms_rad_s':float(np.sqrt(np.mean(np.sum(e*e,axis=1)))),'interval_mean_model_offset_s':fit['offset_s'],'change_from_interval_mean_s':float(opt.x[6]-fit['offset_s']),'samples':len(start),'cv_scope':'Existing folds and bootstrap use the interval-mean model, not exact SO3; full-fit approximation check only'}
 save(OUT/f'{sensor}_pass{passn}_exact_so3.json',result);print('EXACT SO3',sensor,passn,result,flush=True)

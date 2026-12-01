#!/usr/bin/env python3
"""Refit time offsets from retained motion observations; no live settings changed."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares,minimize_scalar
OPTIONS={}
OUT=None  # Set by dynamic.run; no implicit data source
def save(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def fit(i,method='essential'):
 raw=json.loads((OUT/f'{i}/intervals.json').read_text());imu=np.load(OUT/'imu.npz')['data'];origin=imu[0,0];ti=imu[:,0]-origin;wi=imu[:,2:5]
 key='omega_camera'if method=='essential'else'omega_homography'
 good=[d for d in raw if d.get('valid')and key in d];a=np.array([d['start_header_ns']for d in good],np.int64)/1e9-origin;b=np.array([d['end_header_ns']for d in good],np.int64)/1e9-origin;w=np.array([d[key]for d in good]);mid=(a+b)/2
 # Gross geometry failures cannot influence lag estimation.
 limits=OPTIONS.get('camera_frame_interval_range_s') or [.8*np.median(b-a),1.2*np.median(b-a)]
 mask=(np.linalg.norm(w,axis=1)<3)&(b-a>limits[0])&(b-a<limits[1])
 a,b,w,mid=a[mask],b[mask],w[mask],mid[mask]
 keep=(mid>ti[0]+2)&(mid<ti[-1]-2)
 a,b,w,mid=a[keep],b[keep],w[keep],mid[keep]
 if len(mid)<30:raise ValueError('Too few camera motion intervals after geometry/time filters: '+str(i))
 query=a[:,None]+(np.arange(15)[None,:]+.5)/15*(b-a)[:,None]
 def vals(dt):return np.stack([np.interp((query+dt).ravel(),ti,wi[:,k]).reshape(query.shape).mean(1)for k in range(3)],axis=1)
 def alignment(x,y,mask):
  xx=x[mask];yy=y[mask];r,_=Rotation.align_vectors(yy-yy.mean(0),xx-xx.mean(0));bias=yy.mean(0)-r.apply(xx.mean(0));return r,bias
 def solve(mask):
  profiles=[];best=None
  for dt in np.arange(OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[0],OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[1]+.0001,.005):
   v=vals(dt);r,bias=alignment(v,w,mask);e=np.linalg.norm(r.apply(v)+bias-w,axis=1);score=float(np.mean(np.minimum(e[mask],.15)**2));profiles.append([float(dt),score])
   if best is None or score<best[0]:best=(score,dt,r,bias)
  def res(x):return ((Rotation.from_rotvec(x[:3]).apply(vals(x[6]))+x[3:6]-w)[mask]/.02).ravel()
  op=least_squares(res,np.r_[best[2].as_rotvec(),best[3],best[1]],bounds=(np.r_[[-np.inf]*6,OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[0]],np.r_[[np.inf]*6,OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[1]]),loss='soft_l1',f_scale=1.5,max_nfev=120,diff_step=1e-4)
  x=op.x;r=Rotation.from_rotvec(x[:3]);e=np.linalg.norm(r.apply(vals(x[6]))+x[3:6]-w,axis=1)
  return {'offset_s':float(x[6]),'R_camera_imu':r.as_matrix().tolist(),'camera_rate_bias_rad_s':x[3:6].tolist(),'rms_rad_s':float(np.sqrt(np.mean(e[mask]**2))),'p95_rad_s':float(np.percentile(e[mask],95)),'success':bool(op.success),'coarse_profile':profiles},e
 # Nonoverlapping time blocks, not random adjacent frames, for validation.
 edges=np.linspace(mid.min(),mid.max(),4);allmask=np.ones(len(mid),bool);full,errors=solve(allmask);folds=[]
 for k in range(3):
  test=(mid>=edges[k])&(mid<=(edges[k+1]if k==2 else edges[k+1]-1e-9));train=~test
  z,e=solve(train);z['held_out_interval_s']=[float(edges[k]),float(edges[k+1])];z['test_rms_rad_s']=float(np.sqrt(np.mean(e[test]**2)));z['test_count']=int(test.sum());folds.append(z)
 result={'camera':f'{i}','method':method,'offset_convention':'t_imu = t_camera + offset_s; camera corrected into IMU clock by ADDING offset','input_intervals':len(raw),'usable_intervals':len(mid),'camera_mid_range_relative_imu_origin_s':[float(mid.min()),float(mid.max())],'gyro_motion_singular_values':np.linalg.svd(w-w.mean(0),compute_uv=False).tolist(),'median_camera_angular_speed_rad_s':float(np.median(np.linalg.norm(w,axis=1))),'p95_camera_angular_speed_rad_s':float(np.percentile(np.linalg.norm(w,axis=1),95)),'full':full,'time_block_leaveout':folds,'fold_offset_range_s':[min(z['offset_s']for z in folds),max(z['offset_s']for z in folds)],'notes':['Rotation estimated from background optical flow; moving objects/parallax can bias estimates','Unknown exposure/rolling shutter and IMU stamp semantics affect interpretation; no hardware synchronization proof','A camera bias plus fixed SO(3) mapping are nuisance parameters; no prior IMU extrinsic used']}
 result['time_block_cv_scope']='Internal non-purged midpoint splits; boundary intervals can share endpoint frames/gyro snippets; not independent validation'
 save(OUT/f'{i}/{method}_time_solution.json',result)
 np.savez_compressed(OUT/f'{i}/{method}_motion.npz',a=a,b=b,mid=mid,omega=w,imu_time=ti,gyro=wi,predicted=Rotation.from_matrix(np.array(full['R_camera_imu'])).apply(vals(full['offset_s']))+full['camera_rate_bias_rad_s'],error=errors)
 print('FIT cam',i,method,'offset',full['offset_s'],'rms',full['rms_rad_s'],'folds',result['fold_offset_range_s'],flush=True)
 return result


def refine_integral(i):
 """Check small-angle approximation with exact midpoint SO(3) integration."""
 from scipy.optimize import minimize_scalar
 prior=json.loads((OUT/f'{i}/essential_time_solution.json').read_text());arr=np.load(OUT/f'{i}/essential_motion.npz');a,b,w,ti,wi=[arr[k]for k in ['a','b','omega','imu_time','gyro']];dt=b-a;mid=(a+b)/2;steps=20;query=a[:,None]+(np.arange(steps)[None,:]+.5)/steps*dt[:,None];obs=Rotation.from_rotvec(w*dt[:,None]);f=prior['full'];r0=Rotation.from_matrix(np.array(f['R_camera_imu']));bias0=-r0.inv().apply(f['camera_rate_bias_rad_s'])
 def values(shift):return np.stack([np.interp((query+shift).ravel(),ti,wi[:,k]).reshape(query.shape)for k in range(3)],axis=-1)
 def error(x):
  r=Rotation.from_rotvec(x[:3]);g=values(x[6])-x[3:6];integ=Rotation.identity(len(dt))
  for k in range(steps):integ=integ*Rotation.from_rotvec(g[:,k]*dt[:,None]/steps)
  pred=r*integ*r.inv();return (obs.inv()*pred).as_rotvec()/dt[:,None]
 x0=np.r_[r0.as_rotvec(),bias0,f['offset_s']];op=least_squares(lambda x:(error(x)/.02).ravel(),x0,bounds=(np.r_[[-np.inf]*6,OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[0]],np.r_[[np.inf]*6,OPTIONS.get('camera_lag_bounds_s',[-1.5,1.5])[1]]),loss='soft_l1',f_scale=1.5,max_nfev=100,diff_step=1e-4)
 x=op.x;err=np.linalg.norm(error(x),axis=1);zero=x.copy();zero[6]=0;e0=np.linalg.norm(error(zero),axis=1)
 def residual_zero(z):return (error(np.r_[z,0.])/.02).ravel()
 opzero=least_squares(residual_zero,zero[:6],loss='soft_l1',f_scale=1.5,max_nfev=100,diff_step=1e-4)
 ezero_refit=np.linalg.norm(error(np.r_[opzero.x,0.]),axis=1)
 profile=np.array(f['coarse_profile']);best=profile[np.argmin(profile[:,1])];outside=abs(profile[:,0]-x[6])>.1
 edges=np.linspace(mid.min(),mid.max(),4);segments=[]
 for k in range(3):
  m=(mid>=edges[k])&(mid<=(edges[k+1]if k==2 else edges[k+1]-1e-9));indexes=np.flatnonzero(m)
  def objective(shift):
   z=x.copy();z[6]=shift;er=error(z)[m];return np.mean(np.minimum(np.linalg.norm(er,axis=1),.15)**2)
  zz=minimize_scalar(objective,bounds=(x[6]-.15,x[6]+.15),method='bounded',options={'xatol':1e-6});z=x.copy();z[6]=zz.x;es=np.linalg.norm(error(z)[m],axis=1)
  segments.append({'interval_relative_imu_origin_s':[float(edges[k]),float(edges[k+1])],'intervals':len(indexes),'offset_s':float(zz.x),'rms_rad_s':float(np.sqrt(np.mean(es**2))),'camera_rate_std_xyz_rad_s':np.std(w[m],axis=0).tolist(),'R_and_gyro_bias_fixed_to_full_fit':True})
 # Deterministic moving temporal block bootstrap, conditional on fitted rotation
 # and gyro bias. This quantifies internal sample variability, not absolute bias.
 rng=np.random.default_rng(20261109);blocks=np.floor((mid-mid.min())/2.).astype(int);keys=np.unique(blocks);samples=[]
 # Local profile at 1ms spacing: restrict to the identified global valley.
 grid=np.arange(x[6]-.025,x[6]+.02501,.001);cost=[]
 for sh in grid:
  z=x.copy();z[6]=sh;cost.append(np.minimum(np.linalg.norm(error(z),axis=1),.15)**2)
 cost=np.array(cost)
 for rep in range(160):
  idx=np.concatenate([np.flatnonzero(blocks==k)for k in rng.choice(keys,len(keys),replace=True)]);samples.append(float(grid[np.argmin(cost[:,idx].mean(1))]))
 # Keep the full geometric residual and timestamps for direct independent review.
 result={'camera':f'{i}','method':'exact 20-step midpoint SO(3) gyro integration vs epipolar camera relative rotation','offset_convention':prior['offset_convention'],'usable_intervals':len(mid),'full_offset_s':float(x[6]),'small_angle_average_offset_s':f['offset_s'],'exact_minus_small_angle_offset_ms':float((x[6]-f['offset_s'])*1000),'R_camera_imu':Rotation.from_rotvec(x[:3]).as_matrix().tolist(),'gyro_bias_imu_rad_s':x[3:6].tolist(),'rms_rad_s':float(np.sqrt(np.mean(err**2))),'p95_rad_s':float(np.percentile(err,95)),'zero_offset_rms_rad_s_fixed_same_R_bias':float(np.sqrt(np.mean(e0**2))),'zero_offset_rms_rad_s_after_R_bias_refit':float(np.sqrt(np.mean(ezero_refit**2))),'rms_reduction_percent_vs_zero_fixed_R_bias':float((1-np.sqrt(np.mean(err**2))/np.sqrt(np.mean(e0**2)))*100),'coarse_profile_best_score':float(best[1]),'coarse_profile_best_score_outside_100ms':float(profile[outside,1].min()) if outside.any() else None,'coarse_profile_outside100ms_score_ratio':float(profile[outside,1].min()/best[1]) if outside.any() else None,'segments_fixed_R_bias':segments,'conditional_2s_block_bootstrap_95pct_offset_s':np.quantile(samples,[.025,.975]).tolist(),'bootstrap_repetitions':len(samples),'bootstrap_note':'R/bias fixed; 1ms local grid, conditional internal variability, not absolute timing accuracy or exposure-ground-truth confidence','optimizer_success':bool(op.success),'interval_angular_residual_norm_rad_s':err.tolist()}
 result['time_block_cv_scope']='Internal non-purged midpoint splits; boundary intervals can share endpoint frames/gyro snippets; not independent validation'
 save(OUT/f'{i}/integrated_time_solution.json',result);print('INTEGRATED',i,result['full_offset_s'],result['rms_rad_s'],result['conditional_2s_block_bootstrap_95pct_offset_s'],flush=True);return result

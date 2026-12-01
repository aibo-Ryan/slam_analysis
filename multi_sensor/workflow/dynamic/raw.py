"""Raw ROS1 extraction: integer clock audit, background camera rotations, lidar caches.

Camera geometry reproduces the original half-resolution GFTT/LK/essential-matrix
frontend. The lidar cache preserves scan-relative float64 point times for pure
lidar trajectory deskew. No stored calibration result or frozen motion is read.
"""
import csv
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .common import save_json,sha256,points,point_time,enabled


def stats(values,scale=1.):
    a=np.asarray(values,float)*scale
    if not len(a):return dict(count=0)
    return dict(count=len(a),min=float(a.min()),p01=float(np.quantile(a,.01)),p05=float(np.quantile(a,.05)),median=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),max=float(a.max()),mean=float(a.mean()),std=float(a.std()))


def nearest(a,b):
    j=np.searchsorted(b,a);l=np.clip(j-1,0,len(b)-1);r=np.clip(j,0,len(b)-1)
    return np.where(abs(a-b[l])<=abs(a-b[r]),l,r)


def camera_pair(a,b):
    ha,ra,sa=a.T;hb,rb,sb=b.T;idx=nearest(ra,rb);hd=hb[idx]-ha;rd=rb[idx]-ra
    off=int(np.median(hd));period=int(np.median(np.diff(ha)));same=abs(hd-off)<period*.25
    return dict(record_nearest=dict(header_other_minus_ref_ms=stats(hd,1e-6),record_other_minus_ref_ms=stats(rd,1e-6),robust_header_offset_ns=off,same_header_phase_count=int(same.sum()),phase_outlier_count=int((~same).sum()),header_delta_std_same_phase_ns=float(np.std(hd[same]))),meaning='Clock-label/receipt pairing diagnostic, not physical measurement delay or shutter phase')


def clock_and_lidar(project,bag_path,out,options,progress,cancel_check):
    import rosbag
    cameras=enabled(project,'camera');lidars=enabled(project,'lidar');imus=enabled(project,'imu')
    if len(imus)!=1:raise ValueError('Dynamic calibration requires exactly one enabled reference IMU')
    imu_id,imu=next(iter(imus.items()));mapping={v['topic']:k for k,v in lidars.items()}
    out=Path(out);cache=out/'lidar_motion/cache';cache.mkdir(parents=True,exist_ok=True)
    rows={};frames={k:[] for k in lidars};imu_rows=[];clock_messages=[];gnss=[];layouts={};point_samples=[]
    tstart=time.monotonic();progress('Read raw bag clock headers, IMU and lidar points: '+str(bag_path))
    with rosbag.Bag(str(bag_path)) as bag:
        info=bag.get_type_and_topic_info().topics
        for s in [imu]+list(cameras.values())+list(lidars.values()):
            if s['topic'] not in info:raise ValueError('Missing enabled sensor topic: '+s['topic'])
        origin=bag.get_start_time()
        for j,(topic,msg,arrival) in enumerate(bag.read_messages()):
            if j%100==0:cancel_check()
            if hasattr(msg,'header'):
                h=msg.header.stamp.to_nsec();r=arrival.to_nsec();seq=int(msg.header.seq)
                rows.setdefault(topic,[]).append((h,r,seq))
            if topic==imu['topic']:
                imu_rows.append([msg.header.stamp.to_sec()-origin,arrival.to_sec()-origin,msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z,msg.linear_acceleration.x,msg.linear_acceleration.y,msg.linear_acceleration.z])
            if hasattr(msg,'T_sec') and hasattr(msg,'pps_seq'):
                clock_messages.append(dict(topic=topic,header_ns=msg.header.stamp.to_nsec(),record_ns=arrival.to_nsec(),T_sec_ns=msg.T_sec.to_nsec(),gpio_mono_ns=msg.t_gpio_mono.to_nsec() if hasattr(msg,'t_gpio_mono') else None,pps_seq=int(msg.pps_seq),valid=bool(msg.valid),gprmc_delay_ms=float(msg.gprmc_delay_ms) if hasattr(msg,'gprmc_delay_ms') else None,source=getattr(msg,'source',None)))
            if hasattr(msg,'position_status') and hasattr(msg,'latitude'):
                gnss.append(dict(position_status=int(msg.position_status),heading_status=int(getattr(msg,'heading_status',0)),nonzero_position=bool(msg.latitude or msg.longitude),satellites_forward=int(getattr(msg,'forward_antenna_satellite_count',0))))
            if topic not in mapping:continue
            name=mapping[topic];sensor=lidars[name]
            x,pt=points(msg,sensor.get('point_time_field',options['point_time_field']))
            pt=point_time(msg,pt,sensor,options)
            valid=np.isfinite(x).all(1)&np.isfinite(pt)
            if not valid.any():raise ValueError('No finite point timestamps/XYZ: '+name)
            lo,hi=pt[valid].min(),pt[valid].max();mid=(lo+hi)/2
            if not (0<hi-lo<float(options.get('max_scan_span_s',.3))):raise ValueError('Invalid scan point-time span: '+name)
            if abs(mid-msg.header.stamp.to_sec())>float(options.get('max_point_header_distance_s',2.)):
                raise ValueError('Point timestamps do not match the declared clock semantics: '+name)
            radius=np.linalg.norm(x,axis=1);valid&=(radius>=options['range_m'][0])&(radius<=options['range_m'][1]);x,pt=x[valid],pt[valid]
            if len(x)<100:raise ValueError('Too few lidar points after range filtering: '+name)
            _,ix=np.unique(np.floor(x/options['voxel_m']).astype(np.int32),axis=0,return_index=True);x,pt=x[ix],pt[ix]
            dest=cache/name;dest.mkdir(exist_ok=True);filename='%05d.npz'%len(frames[name])
            np.savez_compressed(dest/filename,xyz=x.astype(np.float32),dt=pt-mid)
            frames[name].append(dict(file=filename,time=float(mid-origin),header_time=msg.header.stamp.to_sec()-origin,bag_time=arrival.to_sec()-origin,duration_s=float(hi-lo),min_point_time=float(lo-origin),max_point_time=float(hi-origin),points=len(x),frame_id=msg.header.frame_id))
            if name not in layouts:
                layouts[name]=dict(fields=[dict(name=f.name,datatype=f.datatype,offset=f.offset) for f in msg.fields],point_step=msg.point_step,row_step=msg.row_step,is_bigendian=msg.is_bigendian)
                point_samples.append(dict(sensor=name,topic=topic,point_span_ms=float((hi-lo)*1000),min_minus_header_ms=float((lo-msg.header.stamp.to_sec())*1000),max_minus_header_ms=float((hi-msg.header.stamp.to_sec())*1000),frame_id=msg.header.frame_id))
            if len(frames[name])%100==0:progress('Raw '+name+': '+str(len(frames[name]))+' scans')
    im=np.asarray(imu_rows,float)
    if len(im)<200:raise ValueError('Too few raw IMU samples')
    if np.any(np.diff(im[:,0])<=0):raise ValueError('IMU headers reverse or duplicate; refusing to sort away acquisition errors')
    np.savez_compressed(out/'lidar_motion/imu.npz',data=im)
    np.savez_compressed(cache/'imu.npz',data=im)
    (out/'camera_motion').mkdir(exist_ok=True)
    # Preserve the original camera solver epoch subtraction, including its float rounding.
    camera_imu=np.c_[im[:,:2]+origin,im[:,2:5]]
    np.savez_compressed(out/'camera_motion/imu.npz',data=camera_imu)
    for name,f in frames.items():save_json(cache/(name+'.json'),f)
    clock=out/'clock_audit';clock.mkdir(exist_ok=True);arrays={};topics={}
    with (clock/'all_header_record_seq.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['topic','header_ns','record_ns','seq'])
        for topic,rr in rows.items():
            a=np.asarray(rr,np.int64);h,r,s=a.T;dh=np.diff(h);dr=np.diff(r);ds=np.diff(s)
            key=topic.strip('/').replace('/','_')
            for k,v in zip(['header_ns','record_ns','seq'],a.T):arrays[key+'__'+k]=v
            for row in rr:writer.writerow([topic]+list(row))
            median=np.median(dh) if len(dh) else 0
            topics[topic]=dict(count=len(a),message_type=info[topic].msg_type,first_header_ns=int(h[0]),last_header_ns=int(h[-1]),first_record_ns=int(r[0]),last_record_ns=int(r[-1]),header_interval_ms=stats(dh,1e-6),record_interval_ms=stats(dr,1e-6),header_minus_record_ms=stats(h-r,1e-6),header_backwards=int((dh<0).sum()),header_duplicates=int((dh==0).sum()),record_backwards=int((dr<0).sum()),seq_missing_estimate=int(np.maximum(ds-1,0).sum()),overall_header_frequency_hz=float((len(h)-1)*1e9/(h[-1]-h[0])) if h[-1]!=h[0] else None,inverse_median_interval_hz=float(1e9/median) if median>0 else None)
    np.savez_compressed(clock/'timestamps.npz',**arrays)
    bag_path=Path(bag_path)
    audit=dict(source=dict(path=str(bag_path.resolve()),bytes=bag_path.stat().st_size,mtime_ns=bag_path.stat().st_mtime_ns,sha256=sha256(bag_path)),duration_record_s=float(max(a[-1][1] for a in rows.values())-min(a[0][1] for a in rows.values()))/1e9,epoch_origin_s=origin,topics=topics,point_timing_samples=point_samples,point_layouts=layouts,real_delay_estimated_in_this_audit=False,limitations=['Header/receipt differences are not physical sensor delays; no automatic clock correction','Clock/PPS valid flags do not certify sensor firing or exposure phase'])
    if cameras:
        ref=next(iter(cameras));reference=np.array(rows[cameras[ref]['topic']],np.int64)
        audit['camera_reference_sensor']=ref
        audit['camera_pairs_against_reference']={name:camera_pair(reference,np.array(rows[s['topic']],np.int64)) for name,s in cameras.items() if name!=ref}
    hi,ri,_=np.asarray(rows[imu['topic']],np.int64).T;paired={}
    for name,s in dict(cameras,**lidars).items():
        h,r,_=np.asarray(rows[s['topic']],np.int64).T;idx=nearest(r,ri);keep=abs(r-ri[idx])<=6000000
        paired[name]=dict(pairs=int(keep.sum()),header_sensor_minus_imu_ms=stats((h-hi[idx])[keep],1e-6),record_sensor_minus_imu_ms=stats((r-ri[idx])[keep],1e-6),meaning='Receipt paired within 6ms; not known simultaneous acquisition')
    audit['receipt_paired_sensor_minus_imu']=paired
    save_json(clock/'clock_audit.json',audit)
    clock_topics={}
    for topic in sorted({x['topic'] for x in clock_messages}):
        rr=[x for x in clock_messages if x['topic']==topic];pps=np.array([x['pps_seq'] for x in rr]);sec=np.array([x['T_sec_ns'] for x in rr],np.int64);h=np.array([x['header_ns'] for x in rr],np.int64);r=np.array([x['record_ns'] for x in rr],np.int64)
        mono=np.array([x['gpio_mono_ns'] for x in rr if x['gpio_mono_ns'] is not None],np.int64)
        clock_topics[topic]=dict(count=len(rr),valid_count=sum(x['valid'] for x in rr),pps_seq_diff=np.unique(np.diff(pps)).tolist(),missing_pps_sequences=int(np.maximum(np.diff(pps)-1,0).sum()),T_sec_intervals_s=stats(np.diff(sec),1e-9),monotonic_edge_intervals_s=stats(np.diff(mono),1e-9),header_minus_named_second_ms=stats(h-sec,1e-6),record_minus_header_ms=stats(r-h,1e-6),gprmc_delay_ms=stats([x['gprmc_delay_ms'] for x in rr if x['gprmc_delay_ms'] is not None]),clock_mapping_observation='Named whole-second and publication header are different events; their difference is not sensor latency')
    mcu=dict(clock_messages=len(clock_messages),valid_messages=sum(x['valid'] for x in clock_messages),mcu=clock_topics,gnss=dict(count=len(gnss),nonzero_positions=sum(x['nonzero_position'] for x in gnss),position_status_counts={str(k):sum(x['position_status']==k for x in gnss) for k in {z['position_status'] for z in gnss}}),physical_hardware_sync_verified=False,interpretation='PPS/GPRMC clock-state evidence only; no exposure/gyro event is paired with PPS')
    save_json(out/'mcu_audit/clock_messages.json',clock_messages);save_json(out/'mcu_audit/summary.json',mcu)
    save_json(cache/'audit.json',dict(source=str(bag_path),origin_epoch_s=origin,voxel_m=options['voxel_m'],range_m=options['range_m'],frames={s:len(f) for s,f in frames.items()},elapsed_s=time.monotonic()-tstart))
    return audit


def camera(bag_path,sensor_id,sensor,out,options,progress=print,cancel_check=lambda:None):
    import cv2,rosbag
    cv2.setNumThreads(1);out=Path(out)/sensor_id;out.mkdir(parents=True,exist_ok=True)
    scale=float(options['image_scale']);K=np.array(sensor['K'],float).reshape(3,3);K[:2]*=scale;D=np.asarray(sensor['D'],float)
    model=str(sensor.get('camera_model','')).lower()
    if model not in ['equidistant','fisheye','pinhole','radtan','plumb_bob','rational_polynomial']:
        raise ValueError('Unsupported camera motion model: '+str(sensor.get('camera_model')))
    fisheye=model in ['equidistant','fisheye']
    prior=None;intervals=[];headers=[];records=[];seqs=[];start=time.monotonic()
    def normalized(x):
        if fisheye:return cv2.fisheye.undistortPoints(x.reshape(-1,1,2),K,D).reshape(-1,2)
        return cv2.undistortPointsIter(x.reshape(-1,1,2),K,D,None,None,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,1e-10)).reshape(-1,2)
    with rosbag.Bag(str(bag_path)) as bag:
        for j,(_,msg,receipt) in enumerate(bag.read_messages(topics=[sensor['topic']])):
            cancel_check()
            if hasattr(msg,'format'):
                image=cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2 if scale==.5 else cv2.IMREAD_GRAYSCALE)
                if scale not in [.5,1.]:image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            else:
                enc=msg.encoding.lower();channels=1 if enc in ['mono8','8uc1'] else 3
                if enc not in ['mono8','8uc1','rgb8','bgr8','8uc3']:raise ValueError('Unsupported raw image encoding: '+enc)
                image=np.ndarray((msg.height,msg.width,channels),dtype=np.uint8,buffer=msg.data,strides=(msg.step,channels,1))
                image=image[:,:,0] if channels==1 else cv2.cvtColor(image,cv2.COLOR_RGB2GRAY if enc=='rgb8' else cv2.COLOR_BGR2GRAY)
                if scale!=1:image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
            if image is None:raise ValueError('Cannot decode camera frame: '+sensor_id)
            size=sensor.get('image_size')
            if size and (image.shape[1]!=int(round(size[0]*scale)) or image.shape[0]!=int(round(size[1]*scale))):raise ValueError('Camera resolution differs from declared intrinsics: '+sensor_id)
            h=msg.header.stamp.to_nsec();rr=receipt.to_nsec();headers.append(h);records.append(rr);seqs.append(msg.header.seq)
            if prior is not None:
                prev,ph,pr=prior;result=dict(start_header_ns=ph,end_header_ns=h,start_record_ns=pr,end_record_ns=rr,frame=j,valid=False)
                if h<=ph:raise ValueError('Camera header reversed/duplicated: '+sensor_id)
                mask=np.full(image.shape,255,np.uint8);mask[int(image.shape[0]*.9):]=0;mask[:25]=0;mask[:,:25]=0;mask[:,-25:]=0
                a=cv2.goodFeaturesToTrack(prev,maxCorners=900,qualityLevel=.012,minDistance=12,mask=mask,blockSize=7)
                if a is not None and len(a)>50:
                    z,status,error=cv2.calcOpticalFlowPyrLK(prev,image,a,None,winSize=(25,25),maxLevel=4,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
                    back,bs,_=cv2.calcOpticalFlowPyrLK(image,prev,z,None,winSize=(25,25),maxLevel=4)
                    good=(status.ravel()>0)&(bs.ravel()>0)&(np.linalg.norm(back-a,axis=2).ravel()<.8)&(error.ravel()<25)
                    x=a[good].reshape(-1,2);y=z[good].reshape(-1,2);result['tracked_features']=len(x)
                    if len(x)>45:
                        xn,yn=normalized(x),normalized(y)
                        E,em=cv2.findEssentialMat(xn,yn,np.eye(3),method=cv2.RANSAC,prob=.999,threshold=.0015)
                        if E is not None:
                            best=None
                            for e in E.reshape(-1,3,3):
                                n,r,t,pm=cv2.recoverPose(e,xn,yn,np.eye(3),mask=em.copy())
                                if best is None or n>best[0]:best=n,r
                            n,r=best;result.update(essential_inliers=int(em.sum()),cheirality_inliers=int(n),R_scene_new_old=r.tolist(),omega_camera=(-Rotation.from_matrix(r).as_rotvec()/((h-ph)/1e9)).tolist(),valid=bool(em.sum()>max(35,.4*len(x))))
                        H,hm=cv2.findHomography(xn,yn,cv2.RANSAC,.002)
                        if H is not None and hm.sum()>35:
                            u,sv,vh=np.linalg.svd(H);rh=u@vh
                            if np.linalg.det(rh)<0:rh=-rh
                            result.update(omega_homography=(-Rotation.from_matrix(rh).as_rotvec()/((h-ph)/1e9)).tolist(),homography_inliers=int(hm.sum()))
                intervals.append(result)
            prior=image,h,rr
            if j%80==0:progress('%s: %d image frames, %.1fs'%(sensor_id,j,time.monotonic()-start))
    save_json(out/'intervals.json',intervals)
    np.savez_compressed(out/'timestamps.npz',header_ns=np.array(headers,np.int64),record_ns=np.array(records,np.int64),seq=np.array(seqs,np.int64))
    return dict(sensor=sensor_id,intervals=len(intervals),valid_intervals=sum(x['valid'] for x in intervals),elapsed_s=time.monotonic()-start)

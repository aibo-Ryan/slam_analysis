"""Isolated ROS subscriber and capture inspection used by the station."""
import base64
import json
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .factory import LABELS, sensors_for
from .workflow import schema
from .workflow.spatial import settings
from .workflow.spatial.common import Geometry, decode_image
from .workflow.spatial.targets import estimate_target_rotations, prepare_station_capture

TYPES = {'camera':('sensor_msgs/Image','sensor_msgs/CompressedImage'),
         'lidar':('sensor_msgs/PointCloud2',),'imu':('sensor_msgs/Imu',)}


def thumbnails(msg):
    img = decode_image(msg)
    h,w = img.shape[:2]
    small = cv2.resize(img,(420,max(1,round(420*h/w))))
    return base64.b64encode(cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,72])[1]).decode()


def monitor(project, cameras):
    import rospy
    from sensor_msgs.msg import Image, CompressedImage
    image_types = {'sensor_msgs/Image':Image, 'sensor_msgs/CompressedImage':CompressedImage}
    from rosgraph import Master
    rospy.init_node('factory_preview',anonymous=True,disable_signals=True)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM,lambda *_: stopping.set())
    master = Master(rospy.get_name())
    last, frames, subscribers = {}, {}, {}
    guard = threading.Lock()

    def seen(msg, slot):
        now = time.monotonic()
        with guard:
            last[slot] = now
        if slot in cameras and now - frames.get(slot,(0,None))[0] >= .6:
            try:
                frame = thumbnails(msg)
                with guard:
                    frames[slot] = now, frame
            except (ValueError, cv2.error):
                pass

    while not stopping.is_set() and not rospy.is_shutdown():
        available = dict(master.getPublishedTopics(''))
        for slot,s in project['sensors'].items():
            t = available.get(s['topic'])
            if slot not in subscribers and t in TYPES[s['kind']]:
                cls = image_types[t] if slot in cameras else rospy.AnyMsg
                subscribers[slot] = rospy.Subscriber(s['topic'],cls,seen,slot,queue_size=1,buff_size=2**23)
        now = time.monotonic()
        with guard:
            alive = [k for k,t in last.items() if now-t < 3]
            out = dict(alive=alive,frames={k:v for k,(_,v) in frames.items() if k in alive})
        print(json.dumps(out),flush=True)
        stopping.wait(.6)
    rospy.signal_shutdown('工位切换采集步骤')


def inspect(project,row,path):
    import rosbag
    import rospy
    record = dict(row,bag=str(path),station_label=row['label'])
    previews = {}
    with rosbag.Bag(str(path)) as bag:
        topics=bag.get_type_and_topic_info().topics
        for slot in sensors_for(row):
            s=project['sensors'][slot]
            t=topics.get(s['topic'])
            if not t or not t.message_count or t.msg_type not in TYPES[s['kind']]:
                raise ValueError(row['label']+' 缺少'+LABELS[slot]+'数据，请检查连接后重录。')
            if s['kind']=='camera' and (row['group']!='dynamic' or slot=='front_camera'):
                mid=(bag.get_start_time()+bag.get_end_time())/2
                sample=next(bag.read_messages(topics=[s['topic']],start_time=rospy.Time.from_sec(mid)),None)
                if sample:
                    previews[slot]=thumbnails(sample.message)
        if row['group']=='dynamic':
            rates = [[msg.angular_velocity.x,msg.angular_velocity.y,msg.angular_velocity.z]
                     for _,msg,_ in bag.read_messages(topics=[project['sensors']['imu']['topic']])]
            values=np.asarray(rates)
            if len(values)<3 or not np.isfinite(values).all():
                raise ValueError('IMU 有效运动样本不足，请检查 IMU 后重录机身运动。')
            spread=np.linalg.svd(values-values.mean(axis=0),compute_uv=False)/np.sqrt(len(values))
            if spread[1]<.012:
                raise ValueError('IMU 记录到的转动方向不足。请在转向之外加入机身俯仰，再录一次。')
    if row['group']=='targets':
        record['roi']=prepare_station_capture(project,record,Geometry(project),settings(project),lambda:None)
    return dict(previews=previews,record=record)


def main():
    mode,project_path,*args=sys.argv[1:]
    p=schema.load_project(project_path,resolve=True)
    if mode=='monitor':
        monitor(p,args)
        return
    if mode=='inspect':
        result=inspect(p,json.loads(args[0]),args[1])
    else:
        records=json.loads(args[0])
        estimate_target_rotations(p,records,Geometry(p),settings(p),lambda _:None,lambda:None)
        result={}
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(error=str(exc)),ensure_ascii=False),flush=True)
        sys.exit(1)

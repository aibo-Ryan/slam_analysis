"""ROS1 metadata and bounded per-topic sampling; no decoding image payloads."""
from itertools import islice
from pathlib import Path

import numpy as np

from .core import load_project, write


def list_sensor_topics(bag_path):
    """Return calibration-compatible topics and frame IDs from their first messages."""
    import rosbag

    kinds = {
        'sensor_msgs/Image': 'camera',
        'sensor_msgs/CompressedImage': 'camera',
        'sensor_msgs/PointCloud2': 'lidar',
        'sensor_msgs/Imu': 'imu',
    }
    sensors = []
    with rosbag.Bag(str(bag_path), 'r') as bag:
        for topic, info in sorted(bag.get_type_and_topic_info().topics.items()):
            if info.msg_type not in kinds:
                continue
            frames = {
                entry.message.header.frame_id
                for entry in islice(bag.read_messages(topics=[topic]), 3)
            }
            sensors.append(dict(topic=topic, kind=kinds[info.msg_type], message_type=info.msg_type,
                                message_count=info.message_count, frame_ids=sorted(frames)))
    return sensors


def inspect_bag(project, bag_path, output, samples=500):
    try:
        import rosbag
    except ImportError as ex:
        raise RuntimeError('数据审计需要ROS1 rosbag；请使用安装了ROS依赖的/usr/bin/python3') from ex
    p = load_project(project)
    topics = {s['topic']: name for name, s in p['sensors'].items()}
    topics[p['cloud']['topic']] = 'fused_cloud'
    collected = {topic: [] for topic in topics}
    point_info = {}
    with rosbag.Bag(str(bag_path)) as bag:
        info = bag.get_type_and_topic_info().topics
        present = set(topics) & set(info)
        for topic, msg, arrival in bag.read_messages(topics=sorted(present)):
            if len(collected[topic]) >= samples:
                if all(len(collected[t]) >= min(samples, info[t].message_count) for t in present):
                    break
                continue
            stamp = msg.header.stamp.to_sec() if hasattr(msg, 'header') else None
            frame = msg.header.frame_id if hasattr(msg, 'header') else None
            row = {'header_s': stamp, 'arrival_s': arrival.to_sec(), 'frame_id': frame}
            if info[topic].msg_type == 'sensor_msgs/Imu':
                row['acc_norm'] = float(np.linalg.norm([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]))
                row['gyro_norm'] = float(np.linalg.norm([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z]))
            if info[topic].msg_type == 'sensor_msgs/PointCloud2':
                fields = {f.name: f for f in msg.fields}
                detail = {'fields': {n: {'datatype': f.datatype, 'offset': f.offset} for n, f in fields.items()},
                          'point_step': msg.point_step}
                point_info.setdefault(topic, detail)
                field = fields.get(p['cloud']['point_time_field'])
                if field and field.datatype in (7, 8) and msg.width*msg.height:
                    dt = np.dtype({'names': ['time'], 'formats': [('>' if msg.is_bigendian else '<')+('f8' if field.datatype == 8 else 'f4')],
                                   'offsets': [field.offset], 'itemsize': msg.point_step})
                    t = np.ndarray((msg.height, msg.width), dtype=dt, buffer=msg.data,
                                   strides=(msg.row_step, msg.point_step))['time'].ravel()
                    finite = t[np.isfinite(t)]
                    row.update(nonfinite_point_times=int(len(t)-len(finite)),
                               point_times_backwards=int(np.count_nonzero(np.diff(finite) < 0)))
                    if len(finite):
                        row.update(point_time_span_s=float(np.ptp(finite)),
                            first_point_minus_header_s=float(finite[0]-stamp),
                            last_point_before_max_s=float(finite.max()-finite[-1]))
            collected[topic].append(row)
        result = {'bag': str(Path(bag_path).resolve()), 'robot_id': p['robot_id'],
            'coverage': 'first up to %d messages PER topic; not a full-bag timing certification'%samples,
            'start_s': bag.get_start_time(), 'end_s': bag.get_end_time(), 'topics': {},
            'warnings': [], 'automatic_clock_correction_applied': False}
    for topic, name in topics.items():
        if topic not in info:
            result['warnings'].append('未找到话题: '+topic)
            continue
        rows = collected[topic]
        t = np.array([r['header_s'] for r in rows if r['header_s'] is not None])
        periods = np.diff(t)
        positive = periods[periods > 0]
        d = {'sensor': name, 'type': info[topic].msg_type, 'total_messages': info[topic].message_count,
            'sampled_messages': len(rows), 'frame_ids': sorted(set(r['frame_id'] for r in rows if r['frame_id'] is not None)),
            'header_backjumps_in_sample': int(np.count_nonzero(periods < 0)),
            'median_hz_in_sample': float(1/np.median(positive)) if len(positive) else None,
            'header_minus_arrival_median_s': float(np.median([r['header_s']-r['arrival_s'] for r in rows if r['header_s'] is not None])) if len(t) else None,
            'point_layout': point_info.get(topic), 'samples': rows}
        result['topics'][topic] = d
        if d['point_layout']:
            fields = d['point_layout']['fields']
            required = {'x': 7, 'y': 7, 'z': 7, 'intensity': 7, 'ring': 4, 'timestamp': 8}
            if any(fields.get(n, {}).get('datatype') != kind for n, kind in required.items()):
                result['warnings'].append('字段与当前AIRY/Super-LIO类型2解析器不匹配，请检查字段名和类型: '+topic)
            if any(r.get('nonfinite_point_times', 0) for r in rows):
                result['warnings'].append('逐点时间包含非有限值: '+topic)
            if any(r.get('point_time_span_s', .1) > .3 or r.get('point_time_span_s', .1) <= 0 for r in rows):
                result['warnings'].append('扫描内时间跨度异常，请核对秒/毫秒/纳秒单位与拼接窗口: '+topic)
            if p['cloud']['point_time_semantics'] == 'absolute_seconds' and any(abs(r.get('first_point_minus_header_s', 0)) > 5 for r in rows):
                result['warnings'].append('逐点时间与header相差超过5秒，可能是相对时间或不同时间基准: '+topic)
        if d['header_backjumps_in_sample']:
            result['warnings'].append('样本有时间回跳: '+topic)
        if any(r.get('point_times_backwards', 0) for r in rows):
            result['warnings'].append('点云逐点时间乱序，不能把最后一点当扫描结束: '+topic)
        if name == 'fused_cloud' and d['frame_ids'] != [p['cloud']['frame_id']]:
            result['warnings'].append('融合点云frame与项目声明不一致')
        if name in p['sensors'] and p['sensors'][name]['kind'] == 'imu':
            if any(r.get('acc_norm', 0) > 0 for r in rows):
                d['acc_norm_median'] = float(np.median([r['acc_norm'] for r in rows if 'acc_norm' in r]))
    result['warnings'].append('header与到达时间之差不是传感器间真实时延；本工具不会据此自动对时')
    write(output, result)
    return {'output': str(output), 'warnings': result['warnings']}


def main():
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description='读取 ROS1 bag 中可用于标定的传感器话题')
    parser.add_argument('bag')
    args = parser.parse_args()
    try:
        print(json.dumps(list_sensor_topics(args.bag), ensure_ascii=False))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

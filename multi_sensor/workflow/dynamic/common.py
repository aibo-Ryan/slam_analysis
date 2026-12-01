"""Small shared helpers for raw dynamic workflows; no project-specific paths."""
import hashlib
import json
from pathlib import Path
import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def transform(r,t):
    a=np.eye(4);a[:3,:3]=r;a[:3,3]=t;return a


def enabled(project,kind):
    return {str(k):v for k,v in project['sensors'].items() if v.get('enabled',True) and v.get('kind')==kind}


def points(msg,field='timestamp'):
    fields={f.name:f for f in msg.fields}
    names=['x','y','z',field];types={1:'i1',2:'u1',3:'i2',4:'u2',5:'i4',6:'u4',7:'f4',8:'f8'}
    missing=set(names)-set(fields)
    if missing:raise ValueError('PointCloud2 missing fields: '+', '.join(sorted(missing)))
    endian='>' if msg.is_bigendian else '<'
    dt=np.dtype(dict(names=names,formats=[endian+types[fields[n].datatype] for n in names],offsets=[fields[n].offset for n in names],itemsize=msg.point_step))
    a=np.ndarray((msg.height,msg.width),dtype=dt,buffer=msg.data,strides=(msg.row_step,msg.point_step)).ravel()
    return np.column_stack([a[n] for n in names[:3]]).astype(float),a[field].astype(float)


def point_time(msg,t,sensor,options):
    semantics=sensor.get('point_time_semantics',options.get('point_time_semantics','absolute_seconds'))
    scale=float(sensor.get('point_time_scale',options.get('point_time_scale',1.)))
    t=t*scale
    if semantics in ['relative_to_header','relative_seconds']:t=t+msg.header.stamp.to_sec()
    elif semantics!='absolute_seconds':raise ValueError('Unsupported point_time_semantics: '+semantics)
    return t

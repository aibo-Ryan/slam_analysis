"""Published factory models, assembly records and per-machine calibration jobs."""
import copy
import csv
import fcntl
import math
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .workflow import schema
from .workflow.common import read, write

ROOT = Path(os.environ.get('CALIB_FACTORY_HOME', Path(__file__).resolve().parents[1] / '工厂标定'))
LABELS = dict(front_camera='前相机', rear_camera='后相机', left_camera='左相机', right_camera='右相机',
              front_lidar='前雷达', rear_lidar='后雷达', imu='IMU')
CAMERAS = tuple(k for k in LABELS if k.endswith('camera'))
PAIRS = [('front_camera', 'right_camera'), ('front_camera', 'left_camera'),
         ('rear_camera', 'left_camera'), ('rear_camera', 'right_camera')]
POSES = dict(center='正对', left='向左转约 30°', right='向右转约 30°')
HEADERS = ['机身编号', '型号', '安装位', '相机品牌', '相机序列号']


def identifier(value, label):
    if not re.fullmatch(r'[\w-][\w.-]{0,79}', value):
        raise ValueError(label+'请使用 1 至 80 个字母、数字、汉字、短横线或下划线。')
    return value


@contextmanager
def locked(directory, blocking=True):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise ValueError('这台机器已有工位正在操作，请先关闭该任务。')
        yield


def new_model():
    return dict(code='', name='', photo='', library='', pairs=copy.deepcopy(PAIRS),
                motion_sources=list(CAMERAS), boards=schema.new_project()['boards'], mounts={
                    slot: dict(topic='', frame='', xyz_mm=None, input_coordinates='native',
                               native_origin_mm=[0, 0, 0]) for slot in LABELS},
                anchors=['left_camera', 'right_camera'], anchor_mean_mm=None)


def vector(v):
    if len(v or []) != 3 or not all(math.isfinite(float(x)) for x in v):
        raise ValueError('请填写三个有限的毫米数。')
    return [float(x) / 1000 for x in v]


def steps(model):
    rows = []
    for side, title, legacy in [('front','前方','front'), ('rear','后方','back')]:
        for pose, instruction in POSES.items():
            rows.append(dict(group='targets', id='board_'+side+'_'+pose, label=title+' · '+instruction,
                             camera=side+'_camera', lidar=side+'_lidar', station_pose=pose,
                             alias=legacy+'_lidar_'+('front' if pose=='center' else pose)))
    for a,b in model['pairs']:
        rows.append(dict(group='surround', id=a+'__'+b, cameras=[a,b], label='棋盘 · '+LABELS[a]+'和'+LABELS[b]))
    rows.append(dict(group='dynamic', id='dynamic_data', label='IMU 标定 · 录制机身运动'))
    return rows


def sensors_for(row):
    if row['group']=='targets':
        return [row['camera'], row['lidar']]
    return row.get('cameras', list(LABELS))


def project_for(model):
    project = schema.new_project()
    for slot, mount in model['mounts'].items():
        kind = slot.split('_')[-1]
        sensor = dict(enabled=True, kind=kind, topic=mount['topic'], frame_id=mount['frame'])
        if kind == 'lidar':
            sensor.update(input_coordinates=mount['input_coordinates'],
                          native_origin_in_input_m=vector(mount['native_origin_mm']))
        if mount.get('xyz_mm') is not None:
            sensor['design_position_m'] = vector(mount['xyz_mm'])
        project['sensors'][slot] = sensor
    anchors = model['anchors']
    if not anchors or any(a not in CAMERAS for a in anchors) or len(set(anchors))!=len(anchors):
        raise ValueError('请选择用于定位机械基准的相机安装位。')
    if model.get('anchor_mean_mm') is not None:
        mean = vector(model['anchor_mean_mm'])
    else:
        coords = [vector(model['mounts'][a]['xyz_mm']) for a in anchors]
        mean = [sum(axis)/len(coords) for axis in zip(*coords)]
    project['base'].update(reference_sensor='front_lidar', ground=dict(auto=True, lidar='front_lidar',front_camera='front_camera'))
    project['base']['origin'].update(mode='lidar_x_midpoint', midpoint_lidars=['front_lidar','rear_lidar'],
                                    anchor_sensors=anchors, anchor_mean_m=mean)
    project['imu'].update(enabled=True, measurement_center_confirmed=True,
                          measurement_center_reference_m=vector(model['mounts']['imu']['xyz_mm']))
    project['boards'] = copy.deepcopy(model['boards'])
    sources = model.get('motion_sources', list(CAMERAS))
    if not sources or not set(sources) <= set(LABELS)-{'imu'} or len(set(sources))!=len(sources):
        raise ValueError('请至少选择一路有效的动态运动来源。')
    project['options']['dynamic']['motion_sensors'] = list(sources)
    for row in steps(model):
        rec = {k:row[k] for k in ['id','camera','lidar','station_pose','cameras'] if k in row}
        if row['group']=='targets':
            rec['station_label'] = row['label']
        project['data'][row['group']].append(dict(rec,bag=''))
    return project


def models(root=ROOT):
    result = {}
    for folder in sorted((root/'型号').glob('*')):
        releases = sorted(folder.glob('v*.json'))
        if releases:
            result[folder.name] = read(releases[-1])
    return result


def publish(root, model):
    model = copy.deepcopy(model)
    code = identifier(model['code'], '型号编码')
    if not model['name'].strip():
        raise ValueError('请填写铭牌名称。')
    if not model['library'] or not Path(model['library']).is_dir():
        raise ValueError('请选择相机内参库目录。')
    model['library'] = str(Path(model['library']).expanduser().resolve())
    project = project_for(model)
    # Sensor geometry is per serial. Use well-formed placeholders only for schema validation.
    for slot in CAMERAS:
        project['sensors'][slot].update(K=[[1,0,1],[0,1,1],[0,0,1]],D=[0]*5,image_size=[2,2],camera_model='plumb_bob')
    for rows in project['data'].values():
        for row in rows:
            row['bag'] = 'validation.bag'
    project['installation_continuity']['user_confirmed'] = True
    errors = schema.validate_project(project, check_files=False)['errors']
    if errors:
        raise ValueError('\n'.join(errors))
    folder = root/'型号'/code
    with locked(folder):
        version = max([int(p.stem[1:]) for p in folder.glob('v*.json')]+[0])+1
        if model['photo']:
            src = Path(model['photo'])
            dest = folder/('photo-%06d'%version + src.suffix)
            shutil.copyfile(src,dest)
            model['photo'] = str(dest)
        model['version'] = version
        write(folder/('v%06d.json'%version), model)
    return model


def intrinsics(model, brand, serial):
    for part in (brand, serial):
        if (not part or part in ('.','..') or '__' in part or '/' in part or '\\' in part
                or any(ord(c)<32 for c in part)):
            raise ValueError('品牌和序列号须为有效文件名，双下划线用作两者的分隔符。')
    stem = brand+'__'+serial
    matches = [p for p in Path(model['library']).iterdir() if p.is_file() and p.stem==stem
               and p.suffix.lower() in ('.yaml','.yml','.txt','.json')]
    if len(matches)!=1:
        raise ValueError('请负责人检查内参库：'+stem+' 应有一个文件，实际找到 '+str(len(matches))+' 个。')
    schema.load_intrinsics_file(matches[0])
    return matches[0]


def read_assembly_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        rows = csv.DictReader(f)
        if not set(HEADERS)<=set(rows.fieldnames or []):
            raise ValueError('装配清单表头应含 '+ '、'.join(HEADERS))
        return [tuple(row[key] or '' for key in HEADERS) for row in rows]


def save_assembly_csv(path, rows):
    path = Path(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory)/'assembly.csv'
        with staged.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            writer.writerows(rows)
        staged.replace(path)


def import_assembly(root, path):
    return register_assembly(root, read_assembly_csv(path))


def register_assembly(root, rows):
    catalog = models(root)
    changes = {}
    for index, row in enumerate(rows, 1):
        unit, code, position, brand, serial = (value.strip() for value in row)
        identifier(unit,'第 %d 条的机身编号' % index)
        slot = next((key for key in CAMERAS if position in (key,LABELS[key])),None)
        if code not in catalog:
            raise ValueError('第 %d 条的型号「%s」尚未发布，请选择已发布型号。' % (index, code))
        if slot is None:
            raise ValueError('第 %d 条的相机安装位「%s」无法识别。' % (index, position))
        entry = changes.setdefault(unit, dict(model=code,cameras={}))
        if entry['model']!=code or slot in entry['cameras']:
            raise ValueError(unit+' 型号冲突或重复登记安装位。')
        intrinsics(catalog[code],brand,serial)
        entry['cameras'][slot] = [brand,serial]
    if not changes:
        raise ValueError('清单没有装配记录。')
    with locked(root/'装配'):
        dest = root/'装配/清单.json'
        data = read(dest) if dest.exists() else {}
        for unit, entry in changes.items():
            if unit in data and data[unit]['model']==entry['model']:
                entry['cameras'] = dict(data[unit]['cameras'], **entry['cameras'])
            if set(entry['cameras'])!=set(CAMERAS):
                raise ValueError(unit+' 缺少相机安装位。')
            data[unit] = entry
        seen = set()
        for unit,entry in data.items():
            for identity in entry['cameras'].values():
                if tuple(identity) in seen:
                    raise ValueError('相机重复装配：'+' / '.join(identity))
                seen.add(tuple(identity))
        write(dest,data)
    return len(changes)


class Job:
    def __init__(self, root, model, unit, fresh=False):
        identifier(unit,'机身编号')
        path = root/'装配/清单.json'
        entry = (read(path) if path.exists() else {}).get(unit)
        if not entry:
            raise ValueError('没有这台狗的装配记录。请核对机身编号或请负责人导入装配清单。')
        if entry['model'] != model['code']:
            raise ValueError('机身 '+unit+' 登记的型号是 '+entry['model']+'，请核对铭牌并重新选择。')
        base = root/'任务'/unit
        self.lock = locked(base, blocking=False)
        self.lock.__enter__()
        try:
            self._open(base, unit, model, entry, fresh)
        except Exception:
            self.close()
            raise

    def _open(self, base, unit, model, entry, fresh):
        current = base/'当前.json'
        if current.exists() and not fresh:
            self.folder = base/read(current)['job']
            self.state = read(self.folder/'任务.json')
            if self.state['assembly'] != entry:
                raise ValueError('本机装配清单已变更，请选择“新建本机任务”以使用新相机。')
            self.model = read(self.folder/'型号.json')
            self.project = schema.load_project(self.folder/'project.yaml')
            self.save()  # Restore the solver input from the last committed capture list.
            return
        destination = base/uuid4().hex
        self.model = model
        self.project = project_for(model)
        self.state = dict(assembly=entry, captures={}, delivery='', confirmed=False)
        self.project.update(robot_id=unit, output_dir=str(destination/'runs'),
                            factory_model=dict(code=model['code'], version=model['version']))
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            self.folder = Path(tmp)/'task'
            files = self.folder/'内参'
            files.mkdir(parents=True)
            for slot,(brand,serial) in entry['cameras'].items():
                source = intrinsics(model,brand,serial)
                local = files/source.name
                shutil.copyfile(source,local)
                self.project['sensors'][slot].update(schema.load_intrinsics_file(local), brand=brand, serial=serial,
                                                     intrinsics_path=str(destination/'内参'/source.name))
            write(self.folder/'型号.json',model)
            self.save()
            self.folder.rename(destination)
        self.folder = destination
        write(current,dict(job=self.folder.name))

    def save(self, state=None):
        state = self.state if state is None else state
        project = copy.deepcopy(self.project)
        for records in project['data'].values():
            for rec in records:
                rec['bag'] = state['captures'].get(rec['id'], '')
        project['installation_continuity']['user_confirmed'] = state['confirmed']
        schema.save_project(self.folder/'project.yaml',project)
        write(self.folder/'任务.json',state)
        self.project, self.state = project, state

    def close(self):
        if self.lock:
            self.lock.__exit__(None,None,None)
            self.lock = None


def find_recordings(folder, rows):
    files = list(Path(folder).rglob('*.bag'))
    results = {}
    for row in rows:
        names = {row['id'], row.get('alias','')}
        if row['group']=='surround':
            a,b = [n.split('_')[0].replace('rear','back') for n in row['cameras']]
            names.update([a+'_'+b,b+'_'+a])
            if {a,b}=={'left','back'}:
                names.add('letf_back')
        generated = re.compile(re.escape(row['id']) + r'-[0-9a-f]{8}')
        matches = [p for p in files if p.stem in names or
                   (p.parent.name == row['id'] and generated.fullmatch(p.stem))]
        if len(matches)>1:
            raise ValueError(row['label']+' 找到多个同名或同用途录制，请选择单台机器的数据目录。')
        if matches:
            results[row['id']] = str(matches[0].resolve())
    return results

"""Small shared I/O helpers; no per-machine calibration or data paths."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml


class CalibrationCancelled(RuntimeError):
    pass


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def read(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    """Replace a complete JSON/YAML document atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(value, default=json_value, allow_nan=False))
    text = (json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
            if path.suffix == '.json' else yaml.safe_dump(clean, allow_unicode=True, sort_keys=False))
    fd, name = tempfile.mkstemp(prefix='.'+path.name+'.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def digest(path, cancel_check=lambda: None):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            cancel_check()
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            result.update(block)
    return result.hexdigest()


def object_digest(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), default=json_value, allow_nan=False)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def enabled_sensors(project, kind=None):
    return {name: sensor for name, sensor in project['sensors'].items()
            if sensor.get('enabled', True) and (kind is None or sensor['kind'] == kind)}


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pcd_view.py —— PCD 点云页: 读单个 / 拼文件夹，叠画轨迹、回环边和第一人称回放。

给 analysis_ui 的「PCD 点云」页签用。渲染复用 cloud_view.CloudCanvas。
轨迹格式与地图评测相同(TUM / 序号+TUM / KITTI / VINS / traj),再加
`idx ts tx ty tz qx qy qz qw` 这种逐帧位姿文件。
回环来自 wuba 地图的 `factor`(FlatBuffers) 或文本 `id_from id_to` 对;
可叠关键帧编号(idx / optimized_poses 首列)。
"""
import os
import re
import json
import struct
import subprocess
import tempfile
import traceback

import numpy as np

from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QRadioButton, QSizePolicy,
    QSpinBox, QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

import cloud_view
import eval_map
from pcd_replay import LOAD_HINT, PcdReplayData, PcdReplayPanel
from pcd_surface import planar_mesh

ORG, APP = "wuba", "analysis_ui"

# 文件夹里这类文件不是扫描点云,拼接时跳过
_SKIP_SUBSTR = ("_btc",)

# 选中目录本身没有 pcd 时,自动往这些子目录看一眼
_PCD_SUBDIRS = ("pcds", "pcd", "clouds", "scans", "all_pcd_body")

# 点云旁常见的激光里程计文件名
_TRAJ_NAMES = (
    "lidar_poses.txt", "poses.txt", "trajectory.tum", "trajectory.txt",
    "optimized_poses.txt", "odom.txt", "lio_poses.txt",
)

# 点云 / 地图旁常见的回环约束文件
_LOOP_NAMES = (
    "factor", "loop_edges.txt", "loop_pairs.txt", "loops.txt",
)

# wuba_slam 保存的 factor 图 (FlatBuffers)
FACTOR_FBS = """namespace FactorGraph;
struct Pose { qx:float; qy:float; qz:float; qw:float; x:float; y:float; z:float; }
struct TransformationVector { x:float; y:float; z:float; }
struct LoopFactorNoise { noise_x:float; noise_y:float; noise_z:float; noise_roll:float; noise_pitch:float; noise_yaw:float; }
struct LoopFactor { id_from:int; id_to:int; pose:Pose; noise:LoopFactorNoise; }
struct GpsFactorNoise { noise_x:float; noise_y:float; noise_z:float; }
struct GpsFactor { id:int; pose:TransformationVector; noise:GpsFactorNoise; }
table FactorGraphData { loop_factor_vector:[LoopFactor]; gps_factor_vector:[GpsFactor]; }
root_type FactorGraphData;
"""

_FLATC = eval_map.FLATC

_PCD_DTYPE = {
    ("F", 4): np.float32, ("F", 8): np.float64,
    ("I", 1): np.int8, ("I", 2): np.int16, ("I", 4): np.int32, ("I", 8): np.int64,
    ("U", 1): np.uint8, ("U", 2): np.uint16, ("U", 4): np.uint32, ("U", 8): np.uint64,
}

_ID_VP = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)  # tx ty tz qw qx qy qz


class _Aborted(Exception):
    """用户点了停止。"""


# ────────────────────────── PCD 读写 ──────────────────────────

def _lzf_decompress(data, out_len):
    """PCL / liblzf 的解压(binary_compressed PCD 用)。"""
    inp = data if isinstance(data, (bytes, bytearray)) else bytes(data)
    in_len = len(inp)
    out = bytearray(out_len)
    ip = op = 0
    while ip < in_len:
        ctrl = inp[ip]
        ip += 1
        if ctrl < 32:
            n = ctrl + 1
            if op + n > out_len or ip + n > in_len:
                raise ValueError("PCD LZF 解压失败(literal)")
            out[op:op + n] = inp[ip:ip + n]
            ip += n
            op += n
        else:
            length = ctrl >> 5
            ref = op - ((ctrl & 0x1F) << 8) - 1
            if ip >= in_len:
                raise ValueError("PCD LZF 解压失败(ref)")
            if length == 7:
                length += inp[ip]
                ip += 1
                if ip >= in_len:
                    raise ValueError("PCD LZF 解压失败(len)")
            ref -= inp[ip]
            ip += 1
            length += 2
            if ref < 0 or op + length > out_len:
                raise ValueError("PCD LZF 解压失败(copy)")
            for _ in range(length):
                out[op] = out[ref]
                op += 1
                ref += 1
    return bytes(out[:op] if op != out_len else out)


def _parse_pcd_header(fh):
    """从已打开的二进制文件读到 DATA 行为止,返回 (header dict, data 类型)。"""
    header = {}
    while True:
        raw = fh.readline()
        if not raw:
            raise ValueError("PCD 缺少 DATA 行")
        s = raw.decode("ascii", "ignore").strip()
        if not s or s[0] == "#":
            continue
        key, _, rest = s.partition(" ")
        key = key.upper()
        if key == "DATA":
            return header, rest.strip().lower()
        header[key] = rest.strip()


def _pcd_layout(header):
    """FIELDS/SIZE/TYPE/COUNT → 逐列 (name, size, type, count)。"""
    if "FIELDS" not in header or "SIZE" not in header or "TYPE" not in header:
        raise ValueError("PCD 头缺少 FIELDS / SIZE / TYPE")
    names = header["FIELDS"].split()
    sizes = [int(x) for x in header["SIZE"].split()]
    types = header["TYPE"].split()
    if "COUNT" in header and header["COUNT"]:
        counts = [int(x) for x in header["COUNT"].split()]
    else:
        counts = [1] * len(names)
    n = len(names)
    if not (len(sizes) == len(types) == len(counts) == n):
        raise ValueError("PCD 头 FIELDS/SIZE/TYPE/COUNT 列数不一致")
    cols = []
    for name, sz, typ, cnt in zip(names, sizes, types, counts):
        typ = typ.upper()
        if (typ, sz) not in _PCD_DTYPE:
            raise ValueError("不支持的 PCD 字段类型 %s/%d (%s)" % (typ, sz, name))
        cols.append((name, sz, typ, max(int(cnt), 1)))
    return cols


def _pcd_npoints(header, cols):
    if "POINTS" in header and header["POINTS"]:
        return int(float(header["POINTS"]))
    w = int(float(header.get("WIDTH", 0) or 0))
    h = int(float(header.get("HEIGHT", 1) or 1))
    return w * h


def _pcd_viewpoint(header):
    if "VIEWPOINT" not in header:
        return _ID_VP
    toks = header["VIEWPOINT"].split()
    if len(toks) < 7:
        return _ID_VP
    try:
        return tuple(float(x) for x in toks[:7])
    except ValueError:
        return _ID_VP


def _cols_to_xyz_fields(get_col, n, cols):
    """get_col(name) → 长度 n 的 ndarray。抽出 xyz 和其余标量场。"""
    have = {c[0] for c in cols}
    for axis in ("x", "y", "z"):
        if axis not in have:
            raise ValueError("PCD 缺少 %s 字段(现有: %s)" % (axis, ", ".join(sorted(have))))
    xyz = np.empty((n, 3), dtype=np.float32)
    xyz[:, 0] = np.asarray(get_col("x"), dtype=np.float32)
    xyz[:, 1] = np.asarray(get_col("y"), dtype=np.float32)
    xyz[:, 2] = np.asarray(get_col("z"), dtype=np.float32)
    fields = {}
    for name, _sz, _typ, cnt in cols:
        if name in ("x", "y", "z") or cnt != 1:
            continue
        col = get_col(name)
        # rgb 是打包颜色(PCL 里为 0xFFBBGGRR),低 8 位是 R。
        # 过一遍 float32 会把低 8 位抹掉,保持整数原样。
        if name.lower() == "rgb" and np.issubdtype(np.asarray(col).dtype, np.integer):
            fields[name] = np.asarray(col)
        else:
            fields[name] = np.asarray(col, dtype=np.float32)
    ok = np.isfinite(xyz).all(axis=1)
    if not ok.all():
        xyz = xyz[ok]
        fields = {k: v[ok] for k, v in fields.items()}
    return xyz, fields


def _read_pcd_binary(payload, n, cols):
    names, formats, offsets = [], [], []
    off = 0
    for name, sz, typ, cnt in cols:
        dt = _PCD_DTYPE[(typ, sz)]
        for k in range(cnt):
            names.append(name if cnt == 1 else "%s_%d" % (name, k))
            formats.append(dt)
            offsets.append(off)
            off += sz
    if n <= 0:
        return _cols_to_xyz_fields(lambda _: np.empty(0), 0, cols)
    need = n * off
    if len(payload) < need:
        raise ValueError("PCD binary 数据不够: 要 %d 字节,只有 %d" % (need, len(payload)))
    dt = np.dtype({"names": names, "formats": formats,
                   "offsets": offsets, "itemsize": off})
    arr = np.frombuffer(payload, dtype=dt, count=n)
    return _cols_to_xyz_fields(lambda k: arr[k], n, cols)


def _read_pcd_ascii(payload, n, cols):
    width = sum(c[3] for c in cols)
    text = payload.decode("ascii", "ignore")
    data = np.array(text.split(), dtype=np.float64)
    if data.size < n * width:
        raise ValueError("PCD ascii 数据不够: 要 %d 个数,只有 %d" % (n * width, data.size))
    data = data[:n * width].reshape(n, width)
    colmap, j = {}, 0
    for name, _sz, _typ, cnt in cols:
        if cnt == 1:
            colmap[name] = data[:, j]
        j += cnt
    return _cols_to_xyz_fields(lambda k: colmap[k], n, cols)


def _read_pcd_compressed(payload, n, cols):
    if len(payload) < 8:
        raise ValueError("PCD binary_compressed 头不够 8 字节")
    csize, usize = struct.unpack("<II", payload[:8])
    blob = _lzf_decompress(payload[8:8 + csize], usize)
    if len(blob) < usize:
        # 有的实现按实际写出,少几个字节就按已有的用
        pass
    colmap, off = {}, 0
    for name, sz, typ, cnt in cols:
        nbytes = n * sz * cnt
        chunk = blob[off:off + nbytes]
        if len(chunk) < nbytes:
            raise ValueError("PCD binary_compressed 解压后字段 %s 不够" % name)
        arr = np.frombuffer(chunk, dtype=_PCD_DTYPE[(typ, sz)], count=n * cnt)
        if cnt == 1:
            colmap[name] = arr
        off += nbytes
    return _cols_to_xyz_fields(lambda k: colmap[k], n, cols)


def read_pcd(path):
    """读一个 PCD,返回 (xyz Nx3 float32, fields dict, viewpoint 7 元组)。

    支持 DATA ascii / binary / binary_compressed。
    """
    path = os.path.expanduser(path)
    with open(path, "rb") as f:
        header, fmt = _parse_pcd_header(f)
        payload = f.read()
    cols = _pcd_layout(header)
    n = _pcd_npoints(header, cols)
    vp = _pcd_viewpoint(header)
    if n < 0:
        raise ValueError("PCD POINTS 非法: %s" % path)
    if n == 0:
        return np.empty((0, 3), np.float32), {}, vp
    if fmt in ("ascii",):
        xyz, fields = _read_pcd_ascii(payload, n, cols)
    elif fmt in ("binary",):
        xyz, fields = _read_pcd_binary(payload, n, cols)
    elif fmt in ("binary_compressed", "binary-compressed"):
        xyz, fields = _read_pcd_compressed(payload, n, cols)
    else:
        raise ValueError("不支持的 PCD DATA 类型 %r: %s" % (fmt, path))
    return xyz, fields, vp


# ────────────────────────── 文件列举 / 轨迹 ──────────────────────────

_STEM_NUM = re.compile(r"^-?\d+(\.\d+)?$")
_STEM_INT = re.compile(r"^-?\d+$")


def _natural_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    # 只用纯数字文件名排序(0.pcd / 1661.022.pcd)。-1_0.pcd 这种块名别被
    # Python 的 1_0=10 字面量规则收成 -10。
    if _STEM_NUM.match(stem):
        return (0, float(stem), stem)
    return (1, 0.0, stem)


def list_pcd_files(d, skip_btc=True):
    """目录下一层的 .pcd(不递归),按文件名里的数字排序。"""
    d = os.path.expanduser(d)
    out = []
    try:
        names = os.listdir(d)
    except OSError as e:
        raise RuntimeError("读目录失败: %s" % e)
    for name in names:
        if not name.lower().endswith(".pcd"):
            continue
        if skip_btc and any(s in name.lower() for s in _SKIP_SUBSTR):
            continue
        p = os.path.join(d, name)
        if os.path.isfile(p):
            out.append(p)
    out.sort(key=_natural_key)
    return out


def resolve_pcd_dir(d):
    """选中的目录若本身没 pcd,试常见子目录(如 mapping_cache/pcds)。"""
    d = os.path.expanduser(d).rstrip("/")
    files = list_pcd_files(d)
    if files:
        return d, files
    for name in _PCD_SUBDIRS:
        sub = os.path.join(d, name)
        if os.path.isdir(sub):
            files = list_pcd_files(sub)
            if files:
                return sub, files
    # 只有一个含子 pcd 的一级子目录也认
    try:
        kids = [os.path.join(d, n) for n in os.listdir(d)
                if os.path.isdir(os.path.join(d, n))]
    except OSError:
        kids = []
    hits = []
    for sub in kids:
        files = list_pcd_files(sub)
        if files:
            hits.append((sub, files))
    if len(hits) == 1:
        return hits[0]
    return d, []


def guess_traj_path(pcd_path):
    """在点云文件/目录附近找激光里程计文件。"""
    pcd_path = os.path.expanduser(pcd_path)
    dirs = _nearby_dirs(pcd_path)
    for d in dirs:
        for name in _TRAJ_NAMES:
            f = os.path.join(d, name)
            if os.path.isfile(f):
                return f
    return ""


def guess_loop_path(pcd_path):
    """在点云 / 地图目录附近找回环约束文件。"""
    pcd_path = os.path.expanduser(pcd_path)
    for d in _nearby_dirs(pcd_path):
        for name in _LOOP_NAMES:
            f = os.path.join(d, name)
            if os.path.isfile(f):
                return f
    return ""


def _nearby_dirs(pcd_path):
    """点云路径及其父目录、常见子目录的上一级。"""
    pcd_path = os.path.expanduser(pcd_path)
    dirs = []
    if os.path.isfile(pcd_path):
        dirs.append(os.path.dirname(pcd_path))
    elif os.path.isdir(pcd_path):
        real, _ = resolve_pcd_dir(pcd_path)
        dirs.append(real)
        if real != os.path.abspath(pcd_path):
            dirs.append(pcd_path)
    extra = []
    for d in dirs:
        parent = os.path.dirname(os.path.abspath(d))
        if parent and parent not in dirs and parent not in extra:
            extra.append(parent)
    return dirs + extra


class TrajPoses(object):
    """激光里程计: 时间戳 + 平移 + 四元数 xyzw,可选帧序号。"""

    def __init__(self, ts, xyz, quat, index=None, *, has_timestamps=True):
        self.ts = np.asarray(ts, dtype=np.float64).reshape(-1)
        self.xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        self.quat = np.asarray(quat, dtype=np.float64).reshape(-1, 4)
        n = len(self.ts)
        if len(self.xyz) != n or len(self.quat) != n:
            raise RuntimeError("轨迹 ts/xyz/quat 长度不一致")
        self.index = None if index is None else np.asarray(index, dtype=np.int64).reshape(-1)
        self.has_timestamps = has_timestamps

    def __len__(self):
        return len(self.ts)


def _int_col(rows, i):
    return eval_map._looks_like_int_cols(rows, i, 1)


def _read_numeric_rows(path):
    rows = []
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if not s or s[0] in "#%":
                continue
            try:
                rows.append([float(v) for v in eval_map._split_fields(s)])
            except ValueError:
                if not rows:
                    continue
                break
    return rows


def load_lidar_traj(path, log=print):
    """读激光里程计，直接识别 idx+TUM、TUM 和 optimized_poses，其余走 eval_map。"""
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        src = eval_map.resolve_source(path)
        path = src.file
        log("轨迹目录 → %s" % path)
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到轨迹: %s" % path)

    rows = _read_numeric_rows(path)
    if rows:
        ncol = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
        same = [r for r in rows if len(r) == ncol]
        if (ncol == 9 and _int_col(same, 0)
                and eval_map._looks_like_quat(same, 5)):
            log("轨迹: 序号+TUM (idx ts tx ty tz qx qy qz qw)  %d 条  %s"
                % (len(same), path))
            idx = [int(round(r[0])) for r in same]
            ts = [eval_map._as_seconds(r[1]) for r in same]
            return TrajPoses(ts, [r[2:5] for r in same], [r[5:9] for r in same], idx)
        if ncol == 8 and eval_map._looks_like_quat(same, 4):
            if (os.path.basename(path).lower() == "optimized_poses.txt"
                    and all(np.isfinite(r[0]) for r in same) and _int_col(same, 0)):
                idx = [int(round(r[0])) for r in same]
                log("轨迹: 关键帧序号 + 位姿  %d 条  %s" % (len(same), path))
                return TrajPoses(idx, [r[1:4] for r in same], [r[4:8] for r in same],
                                 idx, has_timestamps=False)
            log("轨迹: TUM (ts tx ty tz qx qy qz qw)  %d 条  %s" % (len(same), path))
            ts = [eval_map._as_seconds(r[0]) for r in same]
            return TrajPoses(ts, [r[1:4] for r in same], [r[4:8] for r in same])

    log("轨迹: 交给 eval_map 识别  %s" % path)
    with tempfile.TemporaryDirectory() as tmp:
        src = eval_map._prepare_tum(path, tmp, log)
        ts, t, q = eval_map.load_tum(src.est)
        return TrajPoses(ts.copy(), t.copy(), q.copy())


def _pose_index_map(traj):
    """关键帧序号 -> 平移 xyz。回环 factor 里的 id 用这个查位置。"""
    out = {}
    if traj.index is not None:
        for i, idx in enumerate(traj.index):
            out[int(idx)] = traj.xyz[i]
    else:
        for i in range(len(traj)):
            out[i] = traj.xyz[i]
            ts = float(traj.ts[i])
            if abs(ts - round(ts)) < 1e-3:
                out[int(round(ts))] = traj.xyz[i]
    return out


def _read_loop_pairs_text(path):
    """文本回环: 每行 id_from id_to (可带注释 #)。"""
    pairs = []
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if not s or s[0] in "#%":
                continue
            toks = eval_map._split_fields(s)
            if len(toks) < 2:
                continue
            try:
                pairs.append((int(float(toks[0])), int(float(toks[1]))))
            except ValueError:
                if not pairs:
                    continue
                break
    return pairs


def _read_loop_pairs_factor(path, log=print):
    """wuba 地图 factor 文件 -> (id_from, id_to) 列表。"""
    if subprocess.call([_FLATC, "--version"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        raise RuntimeError("找不到 flatc: %s" % _FLATC)
    with tempfile.TemporaryDirectory() as tmp:
        fbs = os.path.join(tmp, "factor_graph.fbs")
        with open(fbs, "w") as f:
            f.write(FACTOR_FBS)
        log("回环: flatc 解 factor  %s" % path)
        try:
            subprocess.check_call([_FLATC, "--json", "--strict-json", "--raw-binary", "-o", tmp, fbs, "--",
                                   os.path.abspath(path)])
        except subprocess.CalledProcessError:
            raise RuntimeError("flatc 解 factor 失败: %s" % path)
        js = [f for f in os.listdir(tmp) if f.endswith(".json")]
        if len(js) != 1:
            raise RuntimeError("flatc 输出异常,tmp 里有 %d 个 json" % len(js))
        with open(os.path.join(tmp, js[0])) as f:
            data = json.load(f)
    loops = data.get("loop_factor_vector") or []
    return [(int(lf["id_from"]), int(lf["id_to"])) for lf in loops]


def load_loop_pairs(path, log=print):
    """读回环约束,返回 [(id_from, id_to), ...]。"""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("找不到回环文件: %s" % path)
    base = os.path.basename(path).lower()
    if base == "factor" or not eval_map._is_probably_text(path):
        return _read_loop_pairs_factor(path, log=log)
    pairs = _read_loop_pairs_text(path)
    if pairs:
        log("回环: 文本 id_from id_to  %d 条  %s" % (len(pairs), path))
        return pairs
    raise RuntimeError("回环文件里没有有效约束: %s" % path)


def loop_segments(pairs, traj):
    """把回环 id 对变成 Nx2x3 线段(世界系位姿位置连线)。"""
    if not pairs or traj is None or len(traj) < 1:
        return np.empty((0, 2, 3), np.float32)
    idx_map = _pose_index_map(traj)
    segs = []
    for a, b in pairs:
        pa, pb = idx_map.get(int(a)), idx_map.get(int(b))
        if pa is None or pb is None:
            continue
        segs.append([pa, pb])
    if not segs:
        return np.empty((0, 2, 3), np.float32)
    return np.asarray(segs, dtype=np.float32)


def load_loop_edges(path, traj, log=print):
    """读回环文件并按轨迹位姿生成可视化线段。"""
    pairs = load_loop_pairs(path, log=log)
    segs = loop_segments(pairs, traj)
    miss = len(pairs) - len(segs)
    if miss:
        log("[WARN] %d 条回环因找不到关键帧位姿被跳过" % miss)
    log("回环: 显示 %d / %d 条" % (len(segs), len(pairs)))
    return segs


def keyframe_label_data(traj):
    """轨迹 -> (关键帧编号, 位置)。无轨迹时返回 (None, None)。"""
    if traj is None or len(traj) < 1:
        return None, None
    ids = []
    for i in range(len(traj)):
        if traj.index is not None:
            ids.append(int(traj.index[i]))
        else:
            ts = float(traj.ts[i])
            if abs(ts - round(ts)) < 1e-3:
                ids.append(int(round(ts)))
            else:
                ids.append(i)
    return (np.asarray(ids, dtype=np.int64),
            np.asarray(traj.xyz, dtype=np.float32))


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def _is_int_stem(s):
    return bool(_STEM_INT.match(s))


def match_pcd_poses(paths, traj, log=print):
    """给每个 pcd 配一条位姿下标。返回 (indices | None, 说明)。

    顺序: 文件名序号 → 文件名时间戳 → 条数相同按顺序。
    """
    n = len(paths)
    stems = [_stem(p) for p in paths]
    if traj.index is not None and all(_is_int_stem(s) for s in stems):
        imap = {}
        for i, idx in enumerate(traj.index):
            imap[int(idx)] = i
        hit = []
        ok = True
        for s in stems:
            k = int(round(float(s)))
            if k not in imap:
                ok = False
                break
            hit.append(imap[k])
        if ok:
            log("对齐: 按文件名序号配了 %d 帧" % n)
            return np.asarray(hit, dtype=np.int64), "index"
    try:
        file_ts = np.array([float(s) for s in stems], dtype=np.float64)
    except ValueError:
        file_ts = None
    if file_ts is not None:
        tmap = {}
        for i, t in enumerate(traj.ts):
            tmap[round(float(t), 6)] = i
        hit, miss = [], 0
        for t in file_ts:
            j = tmap.get(round(float(t), 6))
            if j is None:
                miss += 1
                hit.append(-1)
            else:
                hit.append(j)
        if miss == 0:
            log("对齐: 按文件名时间戳精确配了 %d 帧" % n)
            return np.asarray(hit, dtype=np.int64), "timestamp"
        # 最近邻,中位误差够小才认
        order = np.argsort(traj.ts)
        ts_s = traj.ts[order]
        nn = []
        for t in file_ts:
            k = int(np.searchsorted(ts_s, t))
            cands = []
            if k < len(ts_s):
                cands.append(k)
            if k > 0:
                cands.append(k - 1)
            best = min(cands, key=lambda i: abs(ts_s[i] - t))
            nn.append((order[best], abs(ts_s[best] - t)))
        dts = np.array([d for _, d in nn])
        med = float(np.median(dts)) if len(dts) else 1e9
        if med <= 0.05:
            log("对齐: 按时间戳最近邻配了 %d 帧 (中位 |Δt|=%.4f s)" % (n, med))
            return np.asarray([i for i, _ in nn], dtype=np.int64), "nearest"
        log("时间戳对不齐 (中位 |Δt|=%.3f s),不按最近邻硬配" % med)
    if n == len(traj):
        log("对齐: 文件数=位姿数=%d,按排序后的顺序配对" % n)
        return np.arange(n, dtype=np.int64), "order"
    return None, "none"


def _vp_identity(vp):
    tx, ty, tz, qw, qx, qy, qz = vp
    return (abs(tx) + abs(ty) + abs(tz) < 1e-9
            and abs(qw - 1.0) < 1e-5 and abs(qx) + abs(qy) + abs(qz) < 1e-5)


def transform_xyz(xyz, t, q_xyzw):
    """p' = R p + t, q 是 TUM 的 (x,y,z,w)。"""
    R = eval_map.q2R(q_xyzw)
    return np.asarray(xyz, dtype=np.float32) @ R.T.astype(np.float32) + np.asarray(t, dtype=np.float32)


def apply_viewpoint(xyz, vp):
    if _vp_identity(vp):
        return xyz
    tx, ty, tz, qw, qx, qy, qz = vp
    return transform_xyz(xyz, (tx, ty, tz), (qx, qy, qz, qw))


def voxel_downsample(xyz, fields, voxel):
    if voxel <= 0 or len(xyz) == 0:
        return xyz, fields
    q = np.floor(np.asarray(xyz, dtype=np.float64) / float(voxel)).astype(np.int64)
    q -= q.min(axis=0)
    dt = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    keys = np.empty(len(q), dtype=dt)
    keys["x"], keys["y"], keys["z"] = q[:, 0], q[:, 1], q[:, 2]
    _, idx = np.unique(keys, return_index=True)
    idx.sort()
    xyz = xyz[idx]
    fields = {k: v[idx] for k, v in fields.items()}
    return xyz, fields


def _cap_points(xyz, fields, max_points):
    n = len(xyz)
    if max_points <= 0 or n <= max_points:
        return xyz, fields
    step = int(np.ceil(n / float(max_points)))
    return xyz[::step], {k: v[::step] for k, v in fields.items()}


# ────────────────────────── 拼接 ──────────────────────────

class PcdResult(object):
    def __init__(self):
        self.xyz = np.empty((0, 3), np.float32)
        self.fields = {}
        self.traj_xyz = None
        self.replay = None
        self.replay_hint = LOAD_HINT
        self.kf_ids = None
        self.kf_xyz = None
        self.loop_segments = None
        self.n_loops = 0
        self.n_files = 0
        self.n_ok = 0
        self.n_raw = 0
        self.src = ""
        self.traj_path = ""
        self.loop_path = ""
        self.transformed = False
        self.match = ""


def stitch_pcds(paths, traj=None, do_xform=False, voxel=0.0, max_points=2_000_000,
                log=print, progress=None, aborted=None):
    """读一组 PCD 拼成一朵云。traj+do_xform 时按配对位姿变到世界系。"""
    if aborted is None:
        aborted = lambda: False
    if progress is None:
        progress = lambda i, n: None

    res = PcdResult()
    res.n_files = len(paths)
    if traj is not None:
        res.traj_xyz = np.asarray(traj.xyz, dtype=np.float32)
        res.kf_ids, res.kf_xyz = keyframe_label_data(traj)

    pose_i = None
    if do_xform:
        if traj is None:
            raise RuntimeError("勾了「用轨迹变换」但没有轨迹")
        pose_i, tag = match_pcd_poses(paths, traj, log=log)
        if pose_i is None:
            raise RuntimeError(
                "无法把 %d 个 PCD 对上 %d 条位姿。文件名需是序号(0.pcd)或时间戳"
                "(1661….pcd),或两者条数相同。不对齐时请取消勾选变换,只叠画轨迹。"
                % (len(paths), len(traj)))
        res.match = tag
        res.transformed = True

    xyz_parts, field_parts = [], []
    common = None
    n_vp = 0
    for i, path in enumerate(paths):
        if aborted():
            raise _Aborted()
        progress(i, len(paths))
        try:
            xyz, fields, vp = read_pcd(path)
        except Exception as e:
            log("[WARN] 读失败,跳过 %s: %s" % (os.path.basename(path), e))
            continue
        if do_xform:
            j = int(pose_i[i])
            xyz = transform_xyz(xyz, traj.xyz[j], traj.quat[j])
        elif not _vp_identity(vp):
            xyz = apply_viewpoint(xyz, vp)
            n_vp += 1
        if voxel > 0:
            xyz, fields = voxel_downsample(xyz, fields, voxel)
        res.n_raw += len(xyz)
        res.n_ok += 1
        xyz_parts.append(xyz)
        field_parts.append(fields)
        common = set(fields) if common is None else (common & set(fields))
        if (i + 1) % 50 == 0 or i + 1 == len(paths):
            log("  已读 %d / %d  累计 %d 点" % (i + 1, len(paths), res.n_raw))

    progress(len(paths), len(paths))
    if not xyz_parts:
        raise RuntimeError("没有读到任何有效点云")
    if n_vp:
        log("有 %d 个文件按 PCD VIEWPOINT 变换(未用轨迹)" % n_vp)

    xyz = np.concatenate(xyz_parts, axis=0) if len(xyz_parts) > 1 else xyz_parts[0]
    fields = {}
    if common:
        for k in common:
            fields[k] = np.concatenate([fp[k] for fp in field_parts], axis=0) \
                if len(field_parts) > 1 else field_parts[0][k]
    del xyz_parts, field_parts

    if voxel > 0 and res.n_ok > 1:
        before = len(xyz)
        xyz, fields = voxel_downsample(xyz, fields, voxel)
        if len(xyz) != before:
            log("全局体素 %.3f m: %d → %d 点" % (voxel, before, len(xyz)))
    before = len(xyz)
    xyz, fields = _cap_points(xyz, fields, max_points)
    if len(xyz) != before:
        log("超过上限 %d,均匀抽稀 %d → %d 点" % (max_points, before, len(xyz)))
    res.xyz, res.fields = xyz, fields
    return res


# ────────────────────────── 后台线程 ──────────────────────────

class PcdLoadThread(QThread):
    sig_log = pyqtSignal(str)
    sig_prog = pyqtSignal(int, int)
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)

    def __init__(self, paths, src, traj_path, do_xform, voxel, max_points):
        super(PcdLoadThread, self).__init__()
        self.paths = list(paths)
        self.src = src
        self.traj_path = (traj_path or "").strip()
        self.do_xform = bool(do_xform)
        self.voxel = float(voxel)
        self.max_points = int(max_points)
        self.cancelled = False

    def abort(self):
        self.cancelled = True

    def run(self):
        try:
            log = lambda s: self.sig_log.emit(str(s))
            traj = None
            if self.traj_path:
                if not os.path.exists(os.path.expanduser(self.traj_path)):
                    raise FileNotFoundError("轨迹不存在: %s" % self.traj_path)
                traj = load_lidar_traj(self.traj_path, log=log)
                log("轨迹位姿 %d  平移跨度 [%.1f, %.1f, %.1f] m"
                    % (len(traj),
                       float(np.ptp(traj.xyz[:, 0])),
                       float(np.ptp(traj.xyz[:, 1])),
                       float(np.ptp(traj.xyz[:, 2]))))
            elif not self.traj_path:
                guess = guess_traj_path(self.src)
                if guess:
                    traj = load_lidar_traj(guess, log=log)
                    log("未选手动轨迹，自动读取 %s" % guess)
            do_xform = self.do_xform and traj is not None and len(self.paths) >= 1
            # 单个已是地图的 PCD 通常已在世界系: 对不上位姿就只叠轨迹、不变点
            if do_xform and len(self.paths) == 1:
                idx, tag = match_pcd_poses(self.paths, traj, log=lambda *_: None)
                if idx is None:
                    log("单个 PCD 对不上轨迹,只叠画路径,不变换点云")
                    do_xform = False
                else:
                    log("单个 PCD 对齐方式: %s" % tag)
            log("读取 %d 个 PCD%s"
                % (len(self.paths), " ,用轨迹变换后拼接" if do_xform else " ,原坐标系拼接"))
            res = stitch_pcds(
                self.paths, traj=traj, do_xform=do_xform,
                voxel=self.voxel, max_points=self.max_points,
                log=log, progress=lambda i, n: self.sig_prog.emit(i, n),
                aborted=lambda: self.cancelled)
            res.src = self.src
            res.traj_path = self.traj_path
            loop_path = guess_loop_path(self.src)
            if loop_path:
                if traj is None:
                    log("[WARN] 找到回环文件但没轨迹,无法叠画: %s" % loop_path)
                else:
                    res.loop_path = loop_path
                    res.loop_segments = load_loop_edges(loop_path, traj, log=log)
                    res.n_loops = len(res.loop_segments)
            if traj is not None and res.kf_ids is None:
                res.kf_ids, res.kf_xyz = keyframe_label_data(traj)
            if self.cancelled:
                raise _Aborted()
            if traj is not None and len(traj) > 0 and len(res.xyz) > 0:
                try:
                    res.replay = PcdReplayData(res.xyz, traj)
                except ValueError as ex:
                    res.replay_hint = "无法回放：%s" % ex
                    log("[WARN] %s" % res.replay_hint)
                if res.replay is not None and not self.cancelled:
                    log("从地图点云提取回放平面…")
                    try:
                        res.replay.mesh = planar_mesh(res.xyz, traj.xyz, lambda: self.cancelled)
                    except (ValueError, np.linalg.LinAlgError) as ex:
                        log("[WARN] 回放平面提取失败：%s" % ex)
                    if res.replay.mesh is not None:
                        log("回放平面：%d 个三角面片" % len(res.replay.mesh[1]))
            if self.cancelled:
                raise _Aborted()
            log("完成: %d 个文件  显示 %d 点%s"
                % (res.n_ok, len(res.xyz),
                   "  (已变换)" if res.transformed else ""))
            self.sig_done.emit(res)
        except _Aborted:
            self.sig_fail.emit("已取消")
        except Exception as ex:
            self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


# ────────────────────────── 页签 ──────────────────────────

class PcdPanel(QWidget):
    """单个 PCD / 文件夹拼接 + 可选激光里程计轨迹。"""

    def __init__(self):
        super(PcdPanel, self).__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.res = None
        self._tmp = None
        self._build_ui()
        self._restore()

    def _build_ui(self):
        root = QVBoxLayout(self)

        box = QGroupBox("输入")
        g = QGridLayout(box)
        g.addWidget(QLabel("来源:"), 0, 0)
        src_row = QHBoxLayout()
        self.rb_file = QRadioButton("单个 PCD")
        self.rb_dir = QRadioButton("PCD 文件夹(拼成一朵云)")
        self.rb_file.setChecked(True)
        self.grp_src = QButtonGroup(self)
        self.grp_src.addButton(self.rb_file, 0)
        self.grp_src.addButton(self.rb_dir, 1)
        src_row.addWidget(self.rb_file)
        src_row.addWidget(self.rb_dir)
        src_row.addStretch(1)
        g.addLayout(src_row, 0, 1, 1, 3)
        self.rb_file.toggled.connect(self._sync_mode)

        g.addWidget(QLabel("点云:"), 1, 0)
        self.ed_pcd = QLineEdit()
        self.ed_pcd.setPlaceholderText("一个 .pcd,或装了很多 .pcd 的目录")
        g.addWidget(self.ed_pcd, 1, 1)
        self.b_pcd = QPushButton("浏览…")
        self.b_pcd.clicked.connect(self._pick_pcd)
        g.addWidget(self.b_pcd, 1, 2, 1, 2)

        g.addWidget(QLabel("轨迹(可选):"), 2, 0)
        self.ed_traj = QLineEdit()
        self.ed_traj.setPlaceholderText(
            "激光里程计: TUM / idx+TUM(poses.txt) / KITTI / VINS csv / 地图目录。可留空")
        self.ed_traj.setToolTip(
            "有轨迹就在点云上叠路径;文件夹+勾选变换时,按文件名(序号或时间戳)对齐后变到世界系再拼")
        g.addWidget(self.ed_traj, 2, 1)
        b_traj = QPushButton("选轨迹…")
        b_traj.clicked.connect(self._pick_traj)
        g.addWidget(b_traj, 2, 2)
        b_clr = QPushButton("清空")
        b_clr.clicked.connect(self.ed_traj.clear)
        g.addWidget(b_clr, 2, 3)
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        row = QHBoxLayout()
        pbox = QGroupBox("拼接参数")
        pl = QHBoxLayout(pbox)
        self.ck_xform = QCheckBox("用轨迹位姿变换点云")
        self.ck_xform.setChecked(True)
        self.ck_xform.setToolTip(
            "文件夹里是雷达系逐帧扫描时勾上,按轨迹拼到世界系;"
            "已经是世界系的分块地图请取消,只叠画路径")
        pl.addWidget(self.ck_xform)
        pl.addWidget(QLabel("体素(m):"))
        self.sp_voxel = QDoubleSpinBox()
        self.sp_voxel.setRange(0.0, 10.0)
        self.sp_voxel.setDecimals(3)
        self.sp_voxel.setSingleStep(0.05)
        self.sp_voxel.setValue(0.10)
        self.sp_voxel.setSpecialValueText("关")
        self.sp_voxel.setToolTip("0=不下采样。文件夹很大时建议 0.05~0.2,不然几千万点会卡")
        pl.addWidget(self.sp_voxel)
        pl.addWidget(QLabel("抽帧:"))
        self.sp_stride = QSpinBox()
        self.sp_stride.setRange(1, 1000)
        self.sp_stride.setValue(1)
        self.sp_stride.setToolTip("每隔 N 个 PCD 取 1 个,文件夹太大可先抽着看")
        pl.addWidget(self.sp_stride)
        pl.addWidget(QLabel("最大点数:"))
        self.sp_max = QSpinBox()
        self.sp_max.setRange(10000, 20000000)
        self.sp_max.setSingleStep(100000)
        self.sp_max.setValue(2000000)
        pl.addWidget(self.sp_max)
        pl.addStretch(1)
        row.addWidget(pbox, 1)

        self.b_run = QPushButton("▶  加载 / 拼接")
        self.b_run.setMinimumHeight(46)
        self.b_run.setMinimumWidth(140)
        f = QFont(); f.setPointSize(11); f.setBold(True)
        self.b_run.setFont(f)
        self.b_run.clicked.connect(self.start)
        row.addWidget(self.b_run)

        self.b_stop = QPushButton("停止")
        self.b_stop.setMinimumHeight(46)
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        row.addWidget(self.b_stop)

        self.b_save = QPushButton("保存拼接 PCD")
        self.b_save.setMinimumHeight(46)
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self.save_pcd)
        row.addWidget(self.b_save)

        self.b_pcl = QPushButton("用 pcl_viewer 打开")
        self.b_pcl.setMinimumHeight(46)
        self.b_pcl.setEnabled(False)
        self.b_pcl.clicked.connect(self.open_pcl)
        row.addWidget(self.b_pcl)

        self.b_open = QPushButton("打开所在目录")
        self.b_open.setMinimumHeight(46)
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self.open_dir)
        row.addWidget(self.b_open)
        root.addLayout(row)

        self.lbl_stat = QLabel("选一个 PCD 或文件夹,轨迹可选。点「加载 / 拼接」")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        self._stat_normal()
        sf = QFont(); sf.setPointSize(12); sf.setBold(True)
        self.lbl_stat.setFont(sf)
        root.addWidget(self.lbl_stat)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(True)
        self.bar.setFormat("%p%")
        self.bar.setVisible(False)
        root.addWidget(self.bar)

        sp = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setLineWrapMode(QTextEdit.NoWrap)
        self.console.setFont(QFont("Monospace", 9))
        self.console.setMinimumWidth(320)
        sp.addWidget(self.console)

        self.view_tabs = QTabWidget()
        overview = QWidget()
        rv = QVBoxLayout(overview)
        rv.setContentsMargins(0, 0, 0, 0)
        tb = QHBoxLayout()
        tb.addWidget(QLabel("着色:"))
        self.combo_color = QComboBox()
        self.combo_color.addItem(cloud_view.COLOR_Z)
        self.combo_color.currentTextChanged.connect(self._recolor)
        tb.addWidget(self.combo_color)
        tb.addWidget(QLabel("点大小:"))
        self.sp_size = QSpinBox()
        self.sp_size.setRange(1, 10)
        self.sp_size.setValue(1)
        self.sp_size.valueChanged.connect(lambda v: self.canvas.set_point_size(v))
        tb.addWidget(self.sp_size)
        self.ck_axes = QCheckBox("显示坐标轴")
        self.ck_axes.setChecked(True)
        self.ck_axes.toggled.connect(lambda v: self.canvas.set_axes_visible(v))
        tb.addWidget(self.ck_axes)
        self.ck_traj = QCheckBox("显示轨迹")
        self.ck_traj.setChecked(True)
        self.ck_traj.toggled.connect(lambda v: self.canvas.set_traj_visible(v))
        tb.addWidget(self.ck_traj)
        self.ck_loop = QCheckBox("显示回环")
        self.ck_loop.setChecked(True)
        self.ck_loop.setToolTip("自动读地图目录里的 factor / loop_*.txt,在点云上叠青色回环边")
        self.ck_loop.toggled.connect(lambda v: self.canvas.set_loops_visible(v))
        tb.addWidget(self.ck_loop)
        self.ck_kf = QCheckBox("显示关键帧编号")
        self.ck_kf.setChecked(False)
        self.ck_kf.setToolTip("在轨迹位姿处标关键帧序号(idx 或 optimized_poses 首列)")
        self.ck_kf.toggled.connect(lambda v: self.canvas.set_kf_labels_visible(v))
        tb.addWidget(self.ck_kf)
        b_rst = QPushButton("重置视角")
        b_rst.clicked.connect(lambda: self.canvas.reset_view())
        tb.addWidget(b_rst)
        tb.addStretch(1)
        rv.addLayout(tb)

        self.canvas = cloud_view.CloudCanvas()
        self.canvas.setMinimumSize(320, 240)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        rv.addWidget(self.canvas, 1)
        self.view_tabs.addTab(overview, "点云总览")
        self.replay = PcdReplayPanel()
        self.view_tabs.addTab(self.replay, "第一人称回放")
        sp.addWidget(self.view_tabs)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([380, 1200])
        root.addWidget(sp, 1)
        self._sync_mode()

    def _sync_mode(self, *_):
        folder = self.rb_dir.isChecked()
        self.sp_stride.setEnabled(folder)
        self.b_pcd.setText("选文件夹…" if folder else "选 PCD…")
        if folder:
            self.ed_pcd.setPlaceholderText("里面是很多 .pcd;也可选上一级(自动进 pcds/)")
        else:
            self.ed_pcd.setPlaceholderText("一个 .pcd 文件")

    def _last_dir(self, key="dir/pcd"):
        d = self.st.value(key, "")
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _pick_pcd(self):
        if self.rb_dir.isChecked():
            d = QFileDialog.getExistingDirectory(
                self, "选择含 PCD 的文件夹", self._last_dir())
            if not d:
                return
            real, files = resolve_pcd_dir(d)
            if not files:
                return self._warn("这个目录里没有 .pcd:\n%s" % d)
            self.ed_pcd.setText(real)
            self.st.setValue("dir/pcd", real)
            guess = guess_traj_path(real)
            if guess:
                self.ed_traj.setText(guess)
            self._log("文件夹 %s  找到 %d 个 pcd%s"
                      % (real, len(files),
                         ("\n自动填了轨迹: %s" % guess) if guess else ""))
        else:
            f, _ = QFileDialog.getOpenFileName(
                self, "选择 PCD", self._last_dir(),
                "PCD (*.pcd);;所有文件 (*)")
            if not f:
                return
            self.ed_pcd.setText(f)
            self.st.setValue("dir/pcd", os.path.dirname(f))
            guess = guess_traj_path(f)
            if guess:
                self.ed_traj.setText(guess)

    def _pick_traj(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择激光里程计轨迹", self._last_dir("dir/pcd_traj"),
            "轨迹 (*.txt *.tum *.csv poses.txt lidar_poses.txt traj);;所有文件 (*)")
        if f:
            self.ed_traj.setText(f)
            self.st.setValue("dir/pcd_traj", os.path.dirname(f))

    def _restore(self):
        mode = self.st.value("last/pcd_mode", "file")
        (self.rb_dir if mode == "dir" else self.rb_file).setChecked(True)
        self.ed_pcd.setText(self.st.value("last/pcd_path", ""))
        self.ed_traj.setText(self.st.value("last/pcd_traj", ""))
        self.ck_xform.setChecked(self.st.value("last/pcd_xform", "true") == "true")
        try:
            self.sp_voxel.setValue(float(self.st.value("last/pcd_voxel", 0.10)))
            self.sp_stride.setValue(int(self.st.value("last/pcd_stride", 1)))
            self.sp_max.setValue(int(self.st.value("last/pcd_max", 2000000)))
        except (TypeError, ValueError):
            pass
        self._sync_mode()

    def start(self):
        pcd = self.ed_pcd.text().strip()
        traj = self.ed_traj.text().strip()
        if not pcd:
            return self._warn("请先选择 PCD 文件或文件夹")
        pcd = os.path.expanduser(pcd)
        folder = self.rb_dir.isChecked()
        if folder:
            if not os.path.isdir(pcd):
                return self._warn("不是文件夹:\n%s" % pcd)
            real, files = resolve_pcd_dir(pcd)
            if not files:
                return self._warn("文件夹里没有 .pcd:\n%s" % pcd)
            pcd = real
            self.ed_pcd.setText(real)
            stride = max(1, int(self.sp_stride.value()))
            if stride > 1:
                files = files[::stride]
        else:
            if not os.path.isfile(pcd):
                return self._warn("PCD 文件不存在:\n%s" % pcd)
            files = [pcd]
        if traj and not os.path.exists(os.path.expanduser(traj)):
            return self._warn("轨迹不存在:\n%s" % traj)
        if self.ck_xform.isChecked() and folder and not traj:
            return self._warn("勾了「用轨迹位姿变换点云」但没选轨迹。"
                              "分块地图已在世界系的话,请取消勾选再加载。")

        self.st.setValue("last/pcd_mode", "dir" if folder else "file")
        self.st.setValue("last/pcd_path", pcd)
        self.st.setValue("last/pcd_traj", traj)
        self.st.setValue("last/pcd_xform", "true" if self.ck_xform.isChecked() else "false")
        self.st.setValue("last/pcd_voxel", self.sp_voxel.value())
        self.st.setValue("last/pcd_stride", self.sp_stride.value())
        self.st.setValue("last/pcd_max", self.sp_max.value())

        self.console.clear()
        self.res = None
        self.replay.set_data(None, hint="正在加载点云和轨迹…")
        self.canvas.arm_reset()
        self.canvas.clear()
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.b_save.setEnabled(False)
        self.b_pcl.setEnabled(False)
        self.b_open.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self._stat_normal()
        self.lbl_stat.setText("加载中,请稍候…")
        self._log("点云: %s  (%d 个文件)\n轨迹: %s\n变换: %s   体素 %.3f m   抽帧 %d   上限 %d\n"
                  % (pcd, len(files), traj or "(无)",
                     "是" if self.ck_xform.isChecked() else "否",
                     self.sp_voxel.value(), self.sp_stride.value(), self.sp_max.value()))

        self.th = PcdLoadThread(
            files, pcd, traj, self.ck_xform.isChecked(),
            self.sp_voxel.value(), self.sp_max.value())
        self.th.sig_log.connect(self._log)
        self.th.sig_prog.connect(self._prog)
        self.th.sig_done.connect(self._done)
        self.th.sig_fail.connect(self._fail)
        self.th.finished.connect(self._finished)
        self.th.start()

    def stop(self):
        if self.th is not None:
            self.th.abort()
            self.lbl_stat.setText("正在停止…")

    def _finished(self):
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.bar.setVisible(False)
        self.th = None

    def _prog(self, i, n):
        if n <= 0:
            return
        self.bar.setValue(int(100.0 * i / float(n)))
        if i < n:
            self.lbl_stat.setText("加载中  %d / %d" % (i, n))

    def _done(self, res):
        if self.th is not None and self.th.cancelled:
            self._fail("已取消")
            return
        self.b_stop.setEnabled(False)
        self.res = res
        self._sync_color_modes(res.fields)
        scalars, srange = cloud_view.pick_scalars(
            res.xyz, res.fields, self.combo_color.currentText())
        self.canvas.set_point_size(self.sp_size.value())
        self.canvas.set_axes_visible(self.ck_axes.isChecked())
        self.canvas.set_traj_visible(self.ck_traj.isChecked())
        self.canvas.set_loops_visible(self.ck_loop.isChecked())
        self.canvas.set_kf_labels_visible(self.ck_kf.isChecked())
        self.canvas.show_cloud(res.xyz, scalars, srange)
        if res.traj_xyz is not None and len(res.traj_xyz) >= 2:
            self.canvas.show_traj(res.traj_xyz)
        else:
            self.canvas.clear_traj()
        if res.loop_segments is not None and len(res.loop_segments) >= 1:
            self.canvas.show_loops(res.loop_segments)
        else:
            self.canvas.clear_loops()
        if res.kf_ids is not None and len(res.kf_ids) >= 1:
            self.canvas.show_kf_labels(res.kf_ids, res.kf_xyz)
        else:
            self.canvas.clear_kf_labels()
        extra = ""
        if res.transformed:
            extra = "  │  已用轨迹变换 (%s)" % (res.match or "ok")
        elif res.traj_xyz is not None:
            extra = "  │  轨迹 %d 帧(仅叠画)" % len(res.traj_xyz)
        if res.n_loops:
            extra += "  │  回环 %d 条" % res.n_loops
        self.lbl_stat.setText(
            "%d 个 PCD   │   显示 %d 点   │   读入累计 %d 点%s"
            % (res.n_ok, len(res.xyz), res.n_raw, extra))
        self._stat_normal()
        self.b_save.setEnabled(len(res.xyz) > 0)
        self.b_pcl.setEnabled(len(res.xyz) > 0)
        self.b_open.setEnabled(True)
        self.replay.set_data(res.replay, scalars, srange, hint=res.replay_hint)

    def _fail(self, msg):
        if self.th is not None and self.th.cancelled:
            msg = "已取消"
        self.b_stop.setEnabled(False)
        self.lbl_stat.setText("加载失败" if not msg.startswith("已取消") else "已取消")
        self._stat_normal()
        self.replay.set_data(None)
        self._log("\n[ERR] %s\n" % msg)
        if not msg.startswith("已取消"):
            self._warn("加载失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    def _sync_color_modes(self, fields):
        modes = cloud_view.available_color_modes(fields)
        cur = [self.combo_color.itemText(i) for i in range(self.combo_color.count())]
        if cur == modes:
            return
        keep = self.combo_color.currentText()
        self.combo_color.blockSignals(True)
        self.combo_color.clear()
        self.combo_color.addItems(modes)
        if keep in modes:
            self.combo_color.setCurrentText(keep)
        elif cloud_view.COLOR_RGB in modes:
            self.combo_color.setCurrentText(cloud_view.COLOR_RGB)
        self.combo_color.blockSignals(False)

    def _recolor(self, *_):
        if not self.res:
            return
        scalars, srange = cloud_view.pick_scalars(
            self.res.xyz, self.res.fields, self.combo_color.currentText())
        self.canvas.show_cloud(self.res.xyz, scalars, srange)
        self.replay.set_colors(scalars, srange)

    def _intensity(self):
        if not self.res:
            return None
        for key in ("intensity", "reflectivity"):
            if key in self.res.fields:
                return self.res.fields[key]
        return None

    def save_pcd(self):
        if not (self.res and len(self.res.xyz)):
            return
        hint = os.path.join(
            os.path.dirname(os.path.abspath(self.res.src)) or os.path.expanduser("~"),
            "stitched.pcd")
        f, _ = QFileDialog.getSaveFileName(
            self, "保存拼接 PCD", hint, "PCD (*.pcd);;所有文件 (*)")
        if not f:
            return
        if not f.lower().endswith(".pcd"):
            f += ".pcd"
        cloud_view.write_pcd(f, self.res.xyz, self._intensity())
        self._log("已保存: %s  (%d 点)\n" % (f, len(self.res.xyz)))
        QMessageBox.information(self, "已保存", f)

    def open_pcl(self):
        if not (self.res and len(self.res.xyz)):
            return
        import subprocess
        if self._tmp is None:
            self._tmp = tempfile.mkdtemp(prefix="analysis_pcd_")
        path = os.path.join(self._tmp, "view.pcd")
        try:
            cloud_view.write_pcd(path, self.res.xyz, self._intensity())
            subprocess.Popen(["pcl_viewer", path])
        except Exception as e:
            QMessageBox.warning(self, "pcl_viewer 打开失败", str(e))

    def open_dir(self):
        src = (self.res.src if self.res else self.ed_pcd.text()).strip()
        if not src:
            return
        d = src if os.path.isdir(src) else os.path.dirname(os.path.abspath(src))
        os.system("xdg-open %s >/dev/null 2>&1 &" % d.replace(" ", r"\ "))

    def shutdown(self):
        if self.th is not None:
            self.th.abort()
            self.th.wait(5000)
            self.th = None
        if self.canvas is not None:
            self.canvas.shutdown()
        self.replay.shutdown()
        if self._tmp:
            import shutil
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None

    def _stat_normal(self):
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")

    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "提示", msg)

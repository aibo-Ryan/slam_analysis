#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_map.py —— 建图轨迹精度评测 vs GT。既可命令行跑,也可被 UI import。

命令行:
    ./eval_map.py <轨迹(地图目录 或 轨迹文件)> [GT路径(TUM)] [--show] [--rot90|--no-rot90]
(eval_map.sh 是它的薄壳,用 PYTHON 或 python3 启动)

UI 里用:
    import eval_map
    res = eval_map.run(traj_path, gt_path, rot="auto", log=console.append)
    figs = eval_map.make_figures(res)          # [(名字, matplotlib Figure), ...]
    canvas = FigureCanvasQTAgg(figs[0][1])     # 直接嵌进 tab,原生可缩放平移
    cmp = eval_map.run_compare([t1, t2], gt_path, rot="auto", log=...)
    figs = eval_map.make_compare_figures(cmp)  # 多条轨迹 x-y / 高度叠加
本模块不调用 matplotlib.use(),不碰 pyplot,只用裸 Figure,
所以 import 它不会抢宿主程序的 backend。

流程:
 1) 取带真实时间戳的 TUM 轨迹 (optimized_poses.txt 首列是关键帧序号不是时间戳,
    不能直接喂 evo)。轨迹参数可以是:
      - 地图目录: 自动找 traj(FlatBuffers) -> trajectory.tum -> trajectory.txt -> poses.txt;
      - 轨迹文件: traj 这种 FlatBuffers 二进制, 或 TUM / KITTI / VINS csv 文本。
    文本格式按内容自动识别,不看文件名(见 sniff_format):
      TUM   8 列  timestamp tx ty tz qx qy qz qw   (空格或逗号分隔都认)
      KITTI 12 列 3x4 位姿矩阵行主序(还认首列带时间戳的 13 列、4x4 拍平的 16/17 列)
      VINS  csv  ts,x,y,z,qw,qx,qy,qz[,vx,vy,vz]  (VINS-Mono / VINS-Fusion 默认 vio.csv)
    KITTI 不带时间戳,取时间戳的顺序是: 首列自带 -> 同目录 times.txt -> 按 10 Hz
    造一列。造出来的时间戳只够画轨迹图,和 GT 匹配会失败,这时会明确告警。
    纳秒/微秒/毫秒时间戳会收成秒。干净的 TUM 文本直接读原文件; 只有 traj 要解码、
    KITTI / VINS 要转换、或文本不规范要清洗时,才写一份中间 TUM 到临时目录,
    跑完即删,数据目录里只会多出几张 png。
 2) evo APE: 全局绝对精度(Umeyama 对齐,可信的主指标)。
 3) RPE: est 与 GT 的 body 系可能有固定旋转偏置(wuba_slam 是 IMU 系,常见 Rz90°;
    ultrafusion 输出已在 GT 系,偏置≈0),raw RPE 会被姿态偏置严重污染(可达上百米
    假象),故先自动估计并扣除该 body 外参再算。
 4) 出图: 未对齐 x-y / 对齐 x-y / 逐帧 APE / 姿态漂移 / 高度着色轨迹。

对齐方式由 rot 参数控制:
    "auto"  (默认) 固定首帧 + body 外参: 纯偏航靠近 90° 倍数则吸附,否则用实测旋转
              (ORB 相机系这种带大俯仰的,吸附成 Rz(90) 会让俯视转歪);
    "rot90"        固定首帧,强制 Rz(90)   (wuba_slam IMU 系轨迹);
    "none"         固定首帧,强制不旋转 (ultrafusion 这类已在 GT 系的轨迹);
    "evo"          Umeyama SE3 刚体对齐后再算 APE,与 `evo ape -a` 同类(全局精度)。

GT 可选,格式与估计轨迹相同(TUM / KITTI / VINS csv,按内容识别)。TUM 变体
(逗号分隔、纳秒时间戳、末尾多余列,如 MetaCam 的 odom-realtime.csv)会自动清洗。
未提供时仅画估计轨迹。多次对比的高度图用共同时间零点(最早首帧=0); 无 GT 时
俯视按重叠段绕竖直轴对齐(只估计 yaw 和平移),原点取最晚起步,避免 ORB-SLAM
晚初始化叠不上。不估计俯仰/横滚,否则水平位移会被旋进高度,把 z 曲线拉变形。
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLATC = shutil.which("flatc") or "/usr/local/bin/flatc"

# traj 用的精简 FlatBuffers schema(只声明评测要用到的字段)
TRAJ_FBS = """namespace Traj;
struct Pose { qx:float; qy:float; qz:float; qw:float; x:float; y:float; z:float; }
table KeyFrameData { trajectory_id:int; kf_id:int; timestamp:double; pose:Pose; }
table TrajectoryData { trajectory_id:int; trajectory_state:int; keyframes:[KeyFrameData]; }
root_type TrajectoryData;
"""

MAX_DT = 0.02      # 关联阈值下限 [秒]; 实际阈值按采样周期放大,见 _assoc_max_dt
RPE_SEG = 100      # RPE 分段长度 [帧]
# auto 外参: 俯仰/滚转和「测到的 3D 角 vs 吸附偏航」都小于这个,才当成纯偏航去吸附 90°
_YAW_ONLY_DEG = 15.0


# ────────────────────────── 1. 取轨迹 -> TUM ──────────────────────────

# 文本轨迹按内容判断,不看文件名:
#   TUM   : timestamp tx ty tz qx qy qz qw                  (8 列, 空格或逗号)
#   KITTI : r00 r01 r02 tx r10 r11 r12 ty r20 r21 r22 tz    (12 列, 3x4 行主序)
#   VINS  : ts,x,y,z,qw,qx,qy,qz[,vx,vy,vz]                 (逗号, 四元数 wxyz)
# KITTI 再兼容两种常见变体: 首列多一个时间戳(13 列), 以及把 4x4 拍平(16/17 列,
# 末行 0 0 0 1 直接丢掉)。列数 -> 位姿前面的时间戳列数:
KITTI_NCOL = {12: 0, 13: 1, 16: 0, 17: 1}
KITTI_FPS = 10.0                       # KITTI 没时间戳又找不到 times.txt 时的兜底帧率
TIMES_NAMES = ("times.txt", "timestamps.txt", "times", "timestamp.txt")


def _split_fields(s):
    """空白或逗号分隔,尾逗号产生的空字段丢掉。"""
    return s.replace(",", " ").split()


def _as_seconds(t):
    """Unix 秒 ~1e9; 更大的当 ns / us / ms 收成秒。"""
    t = float(t)
    if t >= 1e16:
        return t * 1e-9
    if t >= 1e14:
        return t * 1e-6
    if t >= 1e12:
        return t * 1e-3
    return t


def _sample_rows(path, limit=20):
    """取开头最多 limit 个数据行(跳空行/注释/表头)并全部按浮点解析,用来嗅格式。
    返回 (rows, used_comma, header)。header 是第一条带字母的注释/表头,没有则为 ""。
    一个数据行都解析不了 => 不是文本轨迹, rows 为空。"""
    rows, used_comma, header = [], False, ""
    try:
        with open(path, "rb") as f:
            for raw in f:
                s = raw.decode("utf-8", "ignore").strip()
                if not s:
                    continue
                if s[0] in "#%":
                    if not rows and not header and any(c.isalpha() for c in s):
                        header = s.lstrip("#%").strip()
                    continue
                try:
                    vals = [float(v) for v in _split_fields(s)]
                except ValueError:
                    if not rows:
                        if not header and any(c.isalpha() for c in s):
                            header = s
                        continue         # 表头,继续往后找
                    break                # 开头正常、后面有脏行: 用已取到的行判断即可
                if "," in s:
                    used_comma = True
                rows.append(vals)
                if len(rows) >= limit:
                    break
    except OSError:
        pass
    return rows, used_comma, header


def _quat_order_from_header(header):
    """从表头字段名判断四元数顺序,返回 'xyzw' / 'wxyz' / None。"""
    if not header:
        return None
    names = []
    for tok in header.lower().replace(";", ",").replace(" ", "").split(","):
        tok = tok.strip().strip("\"'")
        if tok in ("qx", "q_x", "q-x"):
            names.append("x")
        elif tok in ("qy", "q_y", "q-y"):
            names.append("y")
        elif tok in ("qz", "q_z", "q-z"):
            names.append("z")
        elif tok in ("qw", "q_w", "q-w"):
            names.append("w")
    if len(names) < 4:
        return None
    seq = "".join(names[:4])
    if seq == "xyzw":
        return "xyzw"
    if seq == "wxyz":
        return "wxyz"
    return None


def _looks_like_int_cols(rows, off, n=3):
    """从 off 起 n 列是不是整数标志位(0/1/计数),不像 VINS 的速度。"""
    if not rows:
        return False
    for r in rows:
        if len(r) < off + n:
            return False
        for v in r[off:off + n]:
            if abs(v - round(v)) > 1e-6:
                return False
    return True


def _looks_like_rot(rows, off):
    """rows 每行从第 off 列起当 3x4 行主序位姿,其 3x3 块是不是正交旋转阵。
    这是 KITTI 和"TUM 后面多挂了几列"的分水岭 —— 四元数落到这些位置
    几乎不可能凑出正交阵。容差放到 1e-2,兼容只打印 4 位小数的文件。"""
    for r in rows:
        if len(r) < off + 11:
            return False
        M = np.array([r[off:off + 3], r[off + 4:off + 7], r[off + 8:off + 11]])
        if abs(np.linalg.det(M) - 1.0) > 1e-2:
            return False
        if not np.allclose(M @ M.T, np.eye(3), atol=1e-2):
            return False
    return True


def _looks_like_quat(rows, off):
    """rows 每行从第 off 列起 4 个数是不是单位四元数。"""
    for r in rows:
        if len(r) < off + 4:
            return False
        n2 = r[off] ** 2 + r[off + 1] ** 2 + r[off + 2] ** 2 + r[off + 3] ** 2
        if abs(n2 - 1.0) > 0.2:          # 5 位小数打印仍远小于这个容差
            return False
    return True


def _looks_like_wxyz(rows, off):
    """四元数是 (w,x,y,z) 而不是 TUM 的 (x,y,z,w)。
    |w| 通常接近 1、明显大于另外三个分量; 用前/末分量的平均绝对值区分。
    这是 VINS csv(wxyz) 和 TUM csv(xyzw, 常带多余列) 的分水岭 —— 两者都是
    逗号分隔、11 列、offset 4 处是单位四元数,单看 _looks_like_quat 分不开。"""
    if not _looks_like_quat(rows, off):
        return False
    n = float(len(rows))
    aw = sum(abs(r[off]) for r in rows) / n
    az = sum(abs(r[off + 3]) for r in rows) / n
    return aw > az


def sniff_format(path):
    """按内容嗅轨迹格式,返回 (fmt, nts):
        ("tum",   1)  时间戳 + 平移 + 四元数 (xyzw)
        ("kitti", n)  3x4 位姿矩阵, n 是矩阵前面的时间戳列数(0=纯 KITTI)
        ("vins",  1)  VINS csv: ts,x,y,z,qw,qx,qy,qz[,vx,vy,vz]
        (None,    0)  不是文本 -> 当 traj 那种 FlatBuffers 二进制
    """
    rows, used_comma, header = _sample_rows(path)
    if not rows:
        return None, 0
    ncol = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    if ncol < 8:
        return None, 0
    nts = KITTI_NCOL.get(ncol)
    if nts is not None and _looks_like_rot([r for r in rows if len(r) == ncol], nts):
        return "kitti", nts
    # VINS-Mono / VINS-Fusion 默认 vio.csv: 逗号分隔, 四元数 wxyz, 常带速度 3 列。
    # 不能只看「offset 4 是单位四元数」: TUM csv 带多余列(odom-realtime.csv:
    # ts,x,y,z,qx,qy,qz,qw,pts,...) 也会命中。也不能只看 |w| 大小: 大姿态时
    # VINS 的 w 也会接近 0。表头字段名最可靠,其次看末列是速度还是整数标志。
    same = [r for r in rows if len(r) == ncol]
    order = _quat_order_from_header(header)
    if used_comma and ncol >= 8 and _looks_like_quat(same, 4):
        if order == "xyzw":
            return "tum", 1
        if order == "wxyz":
            return "vins", 1
        extra = ncol - 8
        if extra >= 3 and not _looks_like_int_cols(same, 8, 3):
            return "vins", 1
        if _looks_like_wxyz(same, 4):
            return "vins", 1
    return "tum", 1


@dataclass
class Source:
    """解析出来的轨迹来源与输出位置。"""
    file: str           # 真正的轨迹文件
    kind: str           # "traj"(FlatBuffers) / "tum" / "kitti" / "vins"
    est: str            # 下游读的 TUM 路径, 由 extract_tum 填: 干净的文本输入就是
                        # file 本身, 需要解码/清洗/转格式时才是临时文件
    out: str            # 图片前缀, 出 <out>xy.png / diag.png / height.png
    nts: int = 0        # kind=="kitti" 时矩阵前面的时间戳列数 (0=没带时间戳)
    ts_src: str = ""    # 时间戳来源: "" 原文件自带 / times 文件路径 / "synthetic"


def resolve_source(path):
    """path 可以是地图目录或轨迹文件,统一解析成 Source。格式一律嗅内容。"""
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        d = path.rstrip("/")
        for name in ("traj", "trajectory.tum", "trajectory.txt", "poses.txt"):
            f = os.path.join(d, name)
            if os.path.isfile(f):
                fmt, nts = sniff_format(f)
                # 图片名仍是 traj_xy.png 等,保持老用法不变
                return Source(f, fmt or "traj", "", os.path.join(d, "traj_"), nts)
        raise FileNotFoundError(
            "目录 %s 下没找到轨迹 (traj / trajectory.tum / trajectory.txt / poses.txt)" % d)
    if os.path.isfile(path):
        d = os.path.dirname(os.path.abspath(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        fmt, nts = sniff_format(path)
        if fmt is None and _is_probably_text(path):
            raise RuntimeError(
                "%s 是文本,但不是已知轨迹格式。支持:\n"
                "  TUM  8 列  ts tx ty tz qx qy qz qw (空格或逗号)\n"
                "  KITTI 12 列 3x4 位姿矩阵\n"
                "  VINS csv  ts,x,y,z,qw,qx,qy,qz[,vx,vy,vz]  (VINS-Fusion vio.csv)"
                % path)
        # 图片按文件名加前缀,同目录多条轨迹不打架
        return Source(path, fmt or "traj", "", os.path.join(d, stem + "_"), nts)
    raise FileNotFoundError("找不到轨迹(既不是目录也不是文件): %s" % path)


def _is_probably_text(path):
    """有 NUL 就当二进制; 否则看前 1KB 是不是大部分可打印字符。"""
    try:
        with open(path, "rb") as f:
            chunk = f.read(1024)
    except OSError:
        return False
    if not chunk:
        return True
    if b"\x00" in chunk:
        return False
    s = chunk.decode("utf-8", "ignore")
    ok = sum(1 for c in s if c.isprintable() or c in "\n\r\t")
    return ok / max(len(s), 1) > 0.85


def _traj_to_tum(src_file, est, log):
    """flatc 把 traj 解成 json,再写成 TUM。"""
    if subprocess.call([FLATC, "--version"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
        raise RuntimeError("找不到 flatc: %s" % FLATC)
    with tempfile.TemporaryDirectory() as tmp:
        fbs = os.path.join(tmp, "traj_lite.fbs")
        with open(fbs, "w") as f:
            f.write(TRAJ_FBS)
        log("[1/3] flatc: %s -> json" % src_file)
        try:
            subprocess.check_call([FLATC, "--json", "--strict-json", "--raw-binary",
                                   "-o", tmp, fbs, "--", os.path.abspath(src_file)])
        except subprocess.CalledProcessError:
            raise RuntimeError(
                "flatc 解 traj 失败,这个文件可能不是 FlatBuffers 轨迹: %s" % src_file)
        # 不猜 flatc 的输出名(它按传入路径去扩展名,路径里有 "." 就会跑偏),
        # 直接取 tmp 里唯一的 .json
        js = [f for f in os.listdir(tmp) if f.endswith(".json")]
        if len(js) != 1:
            raise RuntimeError("flatc 输出异常,tmp 里有 %d 个 json: %s" % (len(js), js))
        import json
        with open(os.path.join(tmp, js[0])) as f:
            kfs = json.load(f).get("keyframes", [])
    if not kfs:
        raise RuntimeError("%s 里没有关键帧" % src_file)
    log("[2/3] json -> TUM: %s" % est)
    with open(est, "w") as f:
        for kf in kfs:
            p = kf.get("pose", {})
            g = lambda k: float(p.get(k, 0.0))
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n" % (
                kf["timestamp"], g("x"), g("y"), g("z"),
                g("qx"), g("qy"), g("qz"), g("qw")))
    log("    关键帧 %d  时间 %.1f -> %.1f"
        % (len(kfs), kfs[0]["timestamp"], kfs[-1]["timestamp"]))
    return len(kfs)


def _tum_to_tum(src_file, tmpdir, log):
    """已经是 TUM 文本: 干净就原地用,不落盘;脏了才去注释、丢坏行、取前 8 列、
    按时间戳排序,写一份临时文件。返回 (下游要读的路径, 位姿条数)。"""
    log("[1/3] 轨迹已是 TUM 文本: %s" % src_file)
    rows, dirty = [], False
    with open(src_file) as f:
        for ln in f:
            raw = ln.rstrip("\r\n")
            ln = raw.strip()
            if not ln or ln[0] in "#%":          # 空行/注释头, np.loadtxt 认不了 %
                dirty = True
                continue
            c = _split_fields(ln)
            if len(c) < 8:                       # 残缺行丢掉
                dirty = True
                continue
            if len(c) > 8 or raw != ln or "," in raw:  # 多余的列/空白/逗号, evo 会报错
                dirty = True
            try:
                r = [float(v) for v in c[:8]]
            except ValueError:
                dirty = True
                continue
            ts = _as_seconds(r[0])
            if ts != r[0]:
                dirty = True
            r[0] = ts
            rows.append(r)
    if not rows:
        raise RuntimeError("%s 里没有有效的 TUM 行 (需要 8 列: ts tx ty tz qx qy qz qw)"
                           % src_file)
    ts = [r[0] for r in rows]
    if any(b <= a for a, b in zip(ts, ts[1:])):  # 乱序会让分段 RPE 和连线画图出错
        rows.sort(key=lambda r: r[0])
        dirty = True
    if dirty:
        est = os.path.join(tmpdir, "est_tum.txt")
        log("[2/3] 原文件不规范,清洗到临时文件: %s" % est)
        with open(est, "w") as f:
            for r in rows:
                f.write(" ".join("%.6f" % v for v in r) + "\n")
    else:
        est = src_file
        log("[2/3] 格式已规范,直接读原文件,不落中间文件")
    log("    位姿 %d  时间 %.1f -> %.1f" % (len(rows), rows[0][0], rows[-1][0]))
    return est, len(rows)


def _vins_to_tum(src_file, est, log):
    """VINS-Mono / VINS-Fusion vio.csv -> TUM。
    输入: ts, x, y, z, qw, qx, qy, qz[, vx, vy, vz]
    输出: ts x y z qx qy qz qw (秒, 空格分隔)。"""
    log("[1/3] 轨迹是 VINS csv (ts,x,y,z,qw,qx,qy,qz[,vx,vy,vz]): %s" % src_file)
    rows, bad = [], 0
    with open(src_file) as f:
        for ln in f:
            s = ln.strip()
            if not s or s[0] in "#%":
                continue
            c = _split_fields(s)
            if len(c) < 8:
                bad += 1
                continue
            try:
                r = [float(v) for v in c[:8]]
            except ValueError:
                bad += 1
                continue
            # VINS 四元数是 wxyz, TUM 要 xyzw
            ts, x, y, z, qw, qx, qy, qz = r
            rows.append([_as_seconds(ts), x, y, z, qx, qy, qz, qw])
    if not rows:
        raise RuntimeError("%s 里没有有效的 VINS 行 (需要 ts,x,y,z,qw,qx,qy,qz)"
                           % src_file)
    if bad:
        log("    跳过 %d 个坏行" % bad)
    ts = [r[0] for r in rows]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        rows.sort(key=lambda r: r[0])
        log("    时间戳乱序,已按时间排序")
    log("[2/3] VINS csv -> TUM: %s" % est)
    with open(est, "w") as f:
        for r in rows:
            f.write(" ".join("%.6f" % v for v in r) + "\n")
    log("    位姿 %d  时间 %.1f -> %.1f" % (len(rows), rows[0][0], rows[-1][0]))
    return len(rows)


def R2q(M):
    """旋转矩阵 -> 四元数 (x, y, z, w)。分支取最大的对角项,避免接近 180° 时开根号丢精度。"""
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, 0.25 * s]
    elif M[0, 0] >= M[1, 1] and M[0, 0] >= M[2, 2]:
        s = np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2
        q = [0.25 * s, (M[0, 1] + M[1, 0]) / s, (M[0, 2] + M[2, 0]) / s, (M[2, 1] - M[1, 2]) / s]
    elif M[1, 1] >= M[2, 2]:
        s = np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2
        q = [(M[0, 1] + M[1, 0]) / s, 0.25 * s, (M[1, 2] + M[2, 1]) / s, (M[0, 2] - M[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2
        q = [(M[0, 2] + M[2, 0]) / s, (M[1, 2] + M[2, 1]) / s, 0.25 * s, (M[1, 0] - M[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _proj_rot(M):
    """把打印精度不够、不严格正交的 3x3 投影回最近的旋转阵(SVD)。"""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _find_times(src_file, n, log):
    """KITTI 位姿不带时间戳,按 KITTI odometry 的惯例找同目录的 times 文件。
    行数必须和位姿数一致才敢用。返回 (时间戳数组 或 None, 用到的文件路径)。"""
    d = os.path.dirname(os.path.abspath(src_file))
    stem = os.path.splitext(os.path.basename(src_file))[0]
    cands = [os.path.join(d, stem + "_times.txt"), os.path.join(d, stem + ".times")]
    cands += [os.path.join(d, nm) for nm in TIMES_NAMES]
    for p in cands:
        if not os.path.isfile(p):
            continue
        try:
            ts = np.atleast_1d(np.loadtxt(p, usecols=0, comments=["#", "%"]))
        except Exception as ex:
            log("    [WARN] 时间戳文件读不动,跳过: %s (%s)" % (p, ex))
            continue
        if len(ts) != n:
            log("    [WARN] %s 有 %d 行,位姿有 %d 个,对不上,不用它" % (p, len(ts), n))
            continue
        return ts, p
    return None, ""


def _kitti_to_tum(src, est, log):
    """KITTI 3x4 位姿矩阵(行主序) -> TUM 文本。时间戳按这个顺序找:
    首列自带 -> 同目录 times.txt -> 兜底按 KITTI_FPS 造一列(只够画图,
    和 GT 做时间戳匹配必然对不上,这时会明确告警)。"""
    nts, need = src.nts, src.nts + 12
    log("[1/3] 轨迹是 KITTI 文本 (3x4 位姿矩阵%s): %s"
        % ("，首列带时间戳" if nts else "", src.file))
    rows, bad = [], 0
    with open(src.file) as f:
        for ln in f:
            s = ln.strip()
            if not s or s[0] in "#%":
                continue
            c = _split_fields(s)
            if len(c) < need:
                bad += 1
                continue
            try:
                rows.append([float(v) for v in c[:need]])
            except ValueError:
                bad += 1
    if not rows:
        raise RuntimeError("%s 里没有有效的 KITTI 行 (需要 12 列的 3x4 位姿矩阵)" % src.file)
    if bad:
        log("    跳过 %d 个坏行" % bad)
    arr = np.array(rows)

    if nts:
        ts = arr[:, 0]
        src.ts_src = ""
        log("    时间戳取自首列")
    else:
        ts, p = _find_times(src.file, len(arr), log)
        if ts is None:
            ts = np.arange(len(arr)) / KITTI_FPS
            src.ts_src = "synthetic"
            log("    [WARN] KITTI 位姿没有时间戳、同目录也没有可用的 times 文件,"
                "按 %g Hz 造了一列" % KITTI_FPS)
        else:
            src.ts_src = p
            log("    时间戳取自 %s" % p)
    if np.any(np.diff(ts) <= 0):                      # 乱序会让分段 RPE 和连线画图出错
        order = np.argsort(ts, kind="stable")
        ts, arr = ts[order], arr[order]
        log("    时间戳乱序,已按时间排序")

    M = arr[:, nts:nts + 12].reshape(-1, 3, 4)          # 4x4 拍平的多余末行已在取列时丢掉
    log("[2/3] KITTI -> TUM: %s" % est)
    worst = 0.0
    with open(est, "w") as f:
        for t, m in zip(ts, M):
            R = m[:, :3]
            # 只打了几位小数的文件, 旋转阵会有微小非正交, 投影回最近的旋转阵再转四元数
            dev = max(abs(np.linalg.det(R) - 1.0), np.abs(R @ R.T - np.eye(3)).max())
            if dev > 1e-6:
                R = _proj_rot(R)
            worst = max(worst, dev)
            q = R2q(R)
            f.write("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n"
                    % (t, m[0, 3], m[1, 3], m[2, 3], q[0], q[1], q[2], q[3]))
    if worst > 1e-4:      # 小于这个量级就是打印精度, 没必要刷屏
        log("    [WARN] 旋转阵最大非正交量 %.2e,已投影回最近的旋转阵" % worst)
    log("    位姿 %d  时间 %.1f -> %.1f" % (len(M), ts[0], ts[-1]))
    return len(M)


def extract_tum(src, tmpdir, log=print):
    """准备好下游能直接读的 TUM,填 src.est,返回位姿条数。
    中间文件(如果需要)只写进 tmpdir,不往数据目录里留东西。"""
    if src.kind == "traj":
        src.est = os.path.join(tmpdir, "est_tum.txt")
        return _traj_to_tum(src.file, src.est, log)
    if src.kind == "kitti":
        src.est = os.path.join(tmpdir, "est_tum.txt")
        return _kitti_to_tum(src, src.est, log)
    if src.kind == "vins":
        src.est = os.path.join(tmpdir, "est_tum.txt")
        return _vins_to_tum(src.file, src.est, log)
    src.est, n = _tum_to_tum(src.file, tmpdir, log)
    return n


# ────────────────────────── 2. 指标计算 ──────────────────────────

def load_tum(fn):
    d = np.atleast_2d(np.loadtxt(fn))
    if d.shape[1] < 8:
        raise RuntimeError("%s 不是有效的 TUM 轨迹（需要至少 8 列）" % fn)
    return d[:, 0], d[:, 1:4], d[:, 4:8]


def q2R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def Rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _eul(R):
    """ZYX -> roll, pitch, yaw [度]"""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    return (np.degrees(np.arctan2(R[2, 1], R[2, 2])),
            np.degrees(np.arctan2(-R[2, 0], sy)),
            np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def _median_period(ts):
    """已排序时间戳的中位采样间隔 [秒]; 不够 2 帧则 None。"""
    ts = np.asarray(ts)
    if len(ts) < 2:
        return None
    d = np.diff(ts)
    d = d[d > 0]
    if len(d) == 0:
        return None
    return float(np.median(d))


def _assoc_max_dt(es_ts, gt_ts, floor=None):
    """时间戳关联阈值。
    固定 20ms 对 ~10 Hz 轨迹过紧: 两条 10 Hz 若相位差 ~30ms,只会配上开头一小段,
    高度/APE 时间轴就被截成几十秒。阈值至少覆盖较疏一侧的半个采样周期 + 10ms 抖动。"""
    if floor is None:
        floor = MAX_DT
    periods = [p for p in (_median_period(es_ts), _median_period(gt_ts)) if p is not None]
    if not periods:
        return float(floor)
    return float(max(floor, 0.5 * max(periods) + 0.01))


def _associate_times(es_ts, gt_ts, max_dt):
    """每个 est 时间戳在 GT 里的最近邻; 返回 (ei, gi), 已丢掉超过 max_dt 的。
    GT 不必预先排序。"""
    es_ts = np.asarray(es_ts)
    gt_ts = np.asarray(gt_ts)
    order = np.argsort(gt_ts, kind="mergesort")
    gi = order[_nearest_idx(es_ts, gt_ts[order])]
    ok = np.abs(gt_ts[gi] - es_ts) < max_dt
    ei = np.flatnonzero(ok)
    return ei, gi[ok]


def evo_ape(gt_path, est_path, max_dt=None):
    """evo 的 APE(translation, Umeyama 对齐)—— 全局精度主指标,返回统计字典。"""
    from evo.core import metrics, sync
    from evo.tools import file_interface
    traj_ref = file_interface.read_tum_trajectory_file(gt_path)
    traj_est = file_interface.read_tum_trajectory_file(est_path)
    if max_dt is None:
        max_dt = _assoc_max_dt(traj_est.timestamps, traj_ref.timestamps)
    traj_ref, traj_est = sync.associate_trajectories(
        traj_ref, traj_est, max_diff=max_dt)
    traj_est.align(traj_ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((traj_ref, traj_est))
    return ape.get_all_statistics()


@dataclass
class Result:
    """一次评测的全部结果:指标 + 画图要用的数组。UI 直接读这些字段即可。"""
    src: Source
    gt_path: str
    rot: str = "auto"            # auto / rot90 / none / evo
    # 轨迹
    gt_t: np.ndarray = None          # GT 全部位置
    es_t: np.ndarray = None          # est 全部位置(原始坐标系)
    es_al: np.ndarray = None         # est 全部位置(固定首帧对齐后)
    Q: np.ndarray = None             # 匹配帧的 GT 位置
    Pal: np.ndarray = None           # 匹配帧的 est 位置(对齐后)
    tt: np.ndarray = None            # 匹配帧相对时间 [秒](共同零点=est/GT 较早首帧)
    es_tt: np.ndarray = None         # 估计轨迹全部帧相对时间 [秒](与 es_t/es_al 等长)
    es_ts: np.ndarray = None         # 估计轨迹绝对时间戳 [秒](与 es_t 等长)
    gt_tt: np.ndarray = None         # GT 全部帧相对时间 [秒](与 gt_t 等长,同一零点)
    assoc_dt: float = MAX_DT         # 实际使用的时间戳关联阈值 [秒]
    # 固定首帧对齐的误差
    e: np.ndarray = None             # 逐帧 x/y/z 残差
    ape: np.ndarray = None           # 逐帧 APE
    ape_rmse: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    WEd: np.ndarray = None           # 世界系变换姿态漂移(相对首帧)
    # body 外参
    B: np.ndarray = None
    btag: str = ""
    off: float = 0.0                 # 实测 body 偏置 [度]
    warn: str = ""                   # 自动吸附可疑时的提示
    # 局部精度
    n_match: int = 0
    att_rmse: float = 0.0
    att_max: float = 0.0
    rpe_rmse: float = 0.0
    rpe_mean: float = 0.0
    rpe_max: float = 0.0
    # evo 全局精度
    evo: dict = field(default_factory=dict)
    # 图例名(空则用默认)
    est_label: str = ""
    gt_label: str = ""

    def est_legend(self):
        s = (self.est_label or "").strip()
        if s:
            return s
        return "估计 est" if self.gt_t is not None else "估计轨迹"

    def gt_legend(self):
        return (self.gt_label or "").strip() or "真值 GT"

    def summary(self):
        """给 UI / 命令行用的多行文字摘要。"""
        if self.gt_t is None:
            return ("未提供 GT，仅生成估计轨迹可视化\n"
                    "  轨迹位姿          %d\n"
                    "  时长              %.1f 秒"
                    % (len(self.es_t), self.tt[-1] if len(self.tt) else 0.0))
        L = []
        if self.evo:
            L.append("APE (translation, Umeyama 对齐)  —— 全局精度主指标")
            for k in ("max", "mean", "median", "min", "rmse", "std"):
                if k in self.evo:
                    L.append("  %-8s %.6f" % (k, self.evo[k]))
        L.append("")
        L.append("  匹配帧            %d / %d  覆盖 %.1f 秒  阈值 %.3f s"
                 % (self.n_match, len(self.es_t) if self.es_t is not None else 0,
                    (self.tt[-1] - self.tt[0]) if self.tt is not None and len(self.tt) else 0.0,
                    self.assoc_dt))
        L.append("  est/GT body 偏置  %.2f deg  (通常≈90°=IMU系vs GT系)" % self.off)
        L.append("  残余姿态误差 rmse %.2f deg   max %.2f" % (self.att_rmse, self.att_max))
        L.append("  RPE(%d帧/段) rmse %.3f m   mean %.3f   max %.3f"
                 % (RPE_SEG, self.rpe_rmse, self.rpe_mean, self.rpe_max))
        if self.warn:
            L.append("  ! %s" % self.warn)
        if self.rot == "evo":
            L.append("  对齐方式          evo Umeyama (SE3, 与 evo ape -a 同类)")
        else:
            L.append("  对齐方式          固定首帧 %s, 无 Umeyama (漂移计入)" % self.btag)
        L.append("  APE rmse          %.3f m   轴残差 x=%.2f y=%.2f z=%.2f"
                 % (self.ape_rmse, self.rx, self.ry, self.rz))
        L.append("  姿态漂移(末-首)   yaw=%+.2f  pitch=%+.2f  roll=%+.2f deg"
                 % (self.WEd[-1, 2], self.WEd[-1, 1], self.WEd[-1, 0]))
        return "\n".join(L)


def analyze(gt_path, est_path, rot="auto", src=None, log=print):
    """核心计算: 匹配 -> body 外参 -> RPE -> 对齐(固定首帧 或 evo Umeyama) -> 残差。"""
    res = Result(src=src, gt_path=gt_path, rot=rot)
    gt_ts, gt_t, gt_q = load_tum(gt_path)
    es_ts, es_t, es_q = load_tum(est_path)

    assoc_dt = _assoc_max_dt(es_ts, gt_ts)
    ei, gi = _associate_times(es_ts, gt_ts, assoc_dt)
    res.assoc_dt = assoc_dt
    if len(ei) < RPE_SEG + 1:
        tip = ""
        if src is not None and src.ts_src == "synthetic":
            tip = ("；本条是 KITTI 位姿且没有时间戳,现在用的是按 %g Hz 造的假时间戳,"
                   "没法和 GT 对齐。请给同目录放一份 times.txt(每行一个时间戳,"
                   "行数与位姿一致),或改用带时间戳的格式" % KITTI_FPS)
        raise RuntimeError("est 与 GT 只匹配上 %d 帧(阈值 %.3f s),时间戳可能对不上%s"
                           % (len(ei), assoc_dt, tip))
    match_span = float(es_ts[ei[-1]] - es_ts[ei[0]])
    est_span = float(es_ts[-1] - es_ts[0])
    log("    关联阈值 %.3f s, 匹配 %d / %d 帧, 覆盖 %.1f s / 估计时长 %.1f s"
        % (assoc_dt, len(ei), len(es_ts), match_span, est_span))
    if est_span > 1.0 and match_span < 0.5 * est_span:
        log("[WARN] 匹配只覆盖 %.1f / %.1f 秒,两条轨迹时钟可能仍对不齐"
            % (match_span, est_span))
    Res = [q2R(es_q[i]) for i in ei]
    Rgt = [q2R(gt_q[i]) for i in gi]

    # 世界系旋转(位置 Umeyama)
    P, Q = es_t[ei], gt_t[gi]
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    SR = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    # body 外参 E_R (旋转平均)
    M = sum((SR @ Re).T @ Rg for Re, Rg in zip(Res, Rgt))
    U2, _, V2t = np.linalg.svd(M)
    ER = U2 @ V2t
    if np.linalg.det(ER) < 0:
        U2[:, -1] *= -1
        ER = U2 @ V2t
    off = np.degrees(np.arccos(np.clip((np.trace(ER) - 1) / 2, -1, 1)))
    # 残余姿态误差
    ang = np.array([np.degrees(np.arccos(np.clip((np.trace((SR @ Re @ ER).T @ Rg) - 1) / 2, -1, 1)))
                    for Re, Rg in zip(Res, Rgt)])

    # body 校正后的 RPE, RPE_SEG 帧一段
    def T(tt_, RR):
        m = np.eye(4)
        m[:3, :3] = RR
        m[:3, 3] = tt_
        return m
    use_er = np.eye(3) if rot == "evo" else ER   # evo 模式不做 body 外参补偿
    errs = []
    for i in range(0, len(ei) - RPE_SEG, RPE_SEG):
        rp = np.linalg.inv(T(es_t[ei[i]], Res[i] @ use_er)) @ T(
            es_t[ei[i + RPE_SEG]], Res[i + RPE_SEG] @ use_er)
        rq = np.linalg.inv(T(gt_t[gi[i]], Rgt[i])) @ T(gt_t[gi[i + RPE_SEG]], Rgt[i + RPE_SEG])
        errs.append(np.linalg.norm((np.linalg.inv(rq) @ rp)[:3, 3]))
    errs = np.array(errs)

    res.n_match = len(ei)
    res.off = off
    res.att_rmse = float(np.sqrt((ang ** 2).mean()))
    res.att_max = float(ang.max())
    res.rpe_rmse = float(np.sqrt((errs ** 2).mean()))
    res.rpe_mean = float(errs.mean())
    res.rpe_max = float(errs.max())

    # ---- 对齐: evo=Umeyama SE3; 其余=固定首帧(B 为 body 外参,漂移如实计入) ----
    if rot == "evo":
        t_u = Q.mean(0) - SR @ P.mean(0)
        B, btag = np.eye(3), "evo Umeyama"
        es_al = (SR @ es_t.T).T + t_u
        Pal = (SR @ P.T).T + t_u
        WE = np.array([_eul(Rg @ (SR @ Re).T) for Re, Rg in zip(Res, Rgt)])
        log("    对齐 evo Umeyama (SE3)")
    else:
        if rot == "rot90":
            B, btag = Rz(90), "Rz(90)"
        elif rot in ("none", "start"):
            B, btag = np.eye(3), ("起点对齐" if rot == "start" else "不旋转")
        else:   # auto: 纯偏航且靠近 90° 倍数 → 吸附; 否则用完整实测 ER
            yaw = np.degrees(np.arctan2(ER[1, 0], ER[0, 0]))
            snap = round(yaw / 90.0) * 90.0
            roll, pitch, _ = _eul(ER)
            if (abs(off - abs(snap)) <= _YAW_ONLY_DEG
                    and abs(pitch) <= _YAW_ONLY_DEG and abs(roll) <= _YAW_ONLY_DEG):
                B, btag = Rz(snap), (
                    ("不旋转" if snap % 360 == 0 else "Rz(%+.0f)" % snap)
                    + " [自动,实测偏置 %.1f°]" % off)
            else:
                B, btag = ER, "实测外参 [%.1f°, yaw %+.0f° pitch %+.0f°]" % (
                    off, yaw, pitch)
        W0 = Rgt[0] @ B.T @ Res[0].T             # 首帧锁定的世界系旋转
        tt0 = Q[0] - W0 @ P[0]
        es_al = (W0 @ es_t.T).T + tt0
        Pal = (W0 @ P.T).T + tt0
        WE = np.array([_eul(Rg @ B.T @ Re.T) for Re, Rg in zip(Res, Rgt)])
    res.B, res.btag = B, btag
    e = Pal - Q
    ape = np.linalg.norm(e, axis=1)
    res.gt_t, res.es_t, res.es_al = gt_t, es_t, es_al
    res.Q, res.Pal, res.e, res.ape = Q, Pal, e, ape
    t0 = min(float(gt_ts[0]), float(es_ts[0]))   # 共同零点,高度图才不会只剩匹配段
    res.tt = es_ts[ei] - t0
    res.es_ts = es_ts
    res.es_tt = es_ts - t0
    res.gt_tt = gt_ts - t0
    res.ape_rmse = float(np.sqrt((ape ** 2).mean()))
    res.rx = float(np.sqrt((e[:, 0] ** 2).mean()))
    res.ry = float(np.sqrt((e[:, 1] ** 2).mean()))
    res.rz = float(np.sqrt((e[:, 2] ** 2).mean()))
    res.WEd = WE - WE[0]                         # 相对首帧的姿态漂移
    return res


# ────────────────────────── 3. 出图 ──────────────────────────

_FONT_DONE = False


def setup_cn_font():
    """让中文和负号正常显示(只做一次)。"""
    global _FONT_DONE
    if _FONT_DONE:
        return
    import matplotlib
    from matplotlib import font_manager as fm
    for f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        try:
            fm.fontManager.addfont(f)
        except Exception:
            pass
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "sans-serif"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    _FONT_DONE = True


def make_figures(res):
    """返回 [(标题, Figure), ...]。用裸 Figure,既能 savefig 也能塞进 FigureCanvas。"""
    setup_cn_font()
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    if res.gt_t is None:
        es_t, tt = res.es_t, res.tt

        fig1 = Figure(figsize=(14, 6.5)); ax = fig1.subplots(1, 2)
        es_lab = res.est_legend()
        ax[0].plot(es_t[:, 0], es_t[:, 1], '-', color='crimson', lw=1.5,
                   label='%s (%d)' % (es_lab, len(es_t)))
        step = max(1, len(es_t) // 100)
        ax[0].plot(es_t[::step, 0], es_t[::step, 1], 'o',
                   color='crimson', ms=2.5)
        ax[0].plot(es_t[0, 0], es_t[0, 1], '^', color='blue', ms=9,
                   label='起点', zorder=5)
        ax[0].set_xlabel('x [米]'); ax[0].set_ylabel('y [米]')
        ax[0].axis('equal'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=9)
        ax[0].set_title('估计轨迹俯视图（未对齐）')

        ax[1].plot(tt, es_t[:, 2], '-', color='tab:blue', lw=1.2)
        ax[1].set_xlabel('时间 [秒]'); ax[1].set_ylabel('高度 z [米]')
        ax[1].grid(alpha=.3); ax[1].set_title('高度 z 随时间')
        fig1.tight_layout()

        fig2 = Figure(figsize=(12, 7)); bx = fig2.subplots(1, 1)
        if len(es_t) > 1:
            pts = es_t[:, :2].reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap='viridis', zorder=3)
            lc.set_array(es_t[:-1, 2]); lc.set_linewidth(2.5)
            bx.add_collection(lc)
            cb = fig2.colorbar(lc, ax=bx, pad=0.02)
            cb.set_label('高度 z [米]', fontsize=11)
        else:
            bx.plot(es_t[:, 0], es_t[:, 1], 'o', color='crimson')
        bx.plot(es_t[0, 0], es_t[0, 1], '^', color='red', ms=11,
                label='起点', zorder=5)
        bx.set_xlabel('x [米]'); bx.set_ylabel('y [米]'); bx.grid(alpha=.3)
        bx.legend(loc='best', fontsize=9); bx.set_aspect('equal'); bx.autoscale()
        bx.set_title('估计轨迹俯视图（颜色=高度 z）')
        fig2.tight_layout()
        return [("1. 估计轨迹", fig1), ("2. 高度着色轨迹", fig2)]

    gt_t, es_t, es_al = res.gt_t, res.es_t, res.es_al
    tt, ape, Q, Pal, e, WEd = res.tt, res.ape, res.Q, res.Pal, res.e, res.WEd

    es_lab, gt_lab = res.est_legend(), res.gt_legend()

    def draw_xy(a, est_xy, title):
        a.plot(gt_t[:, 0], gt_t[:, 1], '-', color='0.55', lw=4, alpha=0.7,
               label='%s (%d)' % (gt_lab, len(gt_t)), zorder=1)
        a.plot(est_xy[:, 0], est_xy[:, 1], '--', color='crimson', lw=1.2,
               label='%s (%d)' % (es_lab, len(es_t)), zorder=3)
        a.plot(est_xy[::40, 0], est_xy[::40, 1], 'o', color='crimson', ms=3, zorder=4)
        a.plot(gt_t[0, 0], gt_t[0, 1], 's', color='green', ms=9,
               label='%s 起点' % gt_lab, zorder=5)
        a.plot(est_xy[0, 0], est_xy[0, 1], '^', color='blue', ms=8,
               label='%s 起点' % es_lab, zorder=5)
        a.set_xlabel('x [米]'); a.set_ylabel('y [米]'); a.axis('equal'); a.grid(alpha=.3)
        a.legend(loc='best', fontsize=9); a.set_title(title)

    # ===== 图 1: 轨迹 + APE + 高度 =====
    fig1 = Figure(figsize=(15, 11)); ax = fig1.subplots(2, 2)
    draw_xy(ax[0, 0], es_t, '原始(未对齐,坐标系不同)')
    if res.rot == "evo":
        draw_xy(ax[0, 1], es_al, 'evo Umeyama 对齐 APE 均方根=%.2f 米' % res.ape_rmse)
        ape_title = '逐帧 APE 误差(Umeyama)'
    else:
        draw_xy(ax[0, 1], es_al, '固定首帧对齐 APE 均方根=%.2f 米' % res.ape_rmse)
        ape_title = '逐帧 APE 误差(固定变换)'
    ax[1, 0].plot(tt, ape, '-', color='tab:blue', lw=1)
    ax[1, 0].axhline(res.ape_rmse, ls='--', color='red', lw=1,
                     label='均方根=%.2f 米' % res.ape_rmse)
    ax[1, 0].set_xlabel('时间 [秒]'); ax[1, 0].set_ylabel('APE [米]'); ax[1, 0].grid(alpha=.3)
    ax[1, 0].legend(fontsize=9); ax[1, 0].set_title(ape_title)
    gt_tt = res.gt_tt if res.gt_tt is not None else tt
    es_tt = res.es_tt if res.es_tt is not None else tt
    ax[1, 1].plot(gt_tt, gt_t[:, 2], '-', color='0.55', lw=3, alpha=0.85,
                  label='%s z' % gt_lab)
    ax[1, 1].plot(es_tt, es_al[:, 2], '--', color='crimson', lw=1.2,
                  label='%s z' % es_lab)
    ax[1, 1].set_xlabel('时间 [秒]'); ax[1, 1].set_ylabel('高度 z [米]'); ax[1, 1].grid(alpha=.3)
    ax[1, 1].legend(loc='upper left', fontsize=9); ax[1, 1].set_title('高度 z 随时间')
    fig1.tight_layout()

    # ===== 图 2: 姿态漂移 + x/y/z 残差 =====
    fig2 = Figure(figsize=(13, 10)); bx = fig2.subplots(2, 1)
    for k, c, lb in [(2, 'tab:blue', '偏航 yaw'), (1, 'tab:green', '俯仰 pitch'),
                     (0, 'tab:red', '横滚 roll')]:
        bx[0].plot(tt, WEd[:, k], '-', color=c, lw=1,
                   label='%s 漂移 (标准差 %.2f°)' % (lb, WEd[:, k].std()))
    bx[0].axhline(0, color='0.6', lw=.8); bx[0].set_ylabel('姿态漂移 [度]'); bx[0].grid(alpha=.3)
    bx[0].legend(fontsize=9)
    bx[0].set_title('姿态漂移')
    for k, c, lb, rr in [(0, 'tab:red', 'x', res.rx), (1, 'tab:green', 'y', res.ry),
                         (2, 'tab:blue', 'z', res.rz)]:
        bx[1].plot(tt, e[:, k], '-', color=c, lw=1,
                   label='%s 残差 (均方根 %.2f 米)' % (lb, rr))
    bx[1].axhline(0, color='0.6', lw=.8)
    bx[1].set_xlabel('时间 [秒]'); bx[1].set_ylabel('位置残差 [米]')
    bx[1].grid(alpha=.3); bx[1].legend(fontsize=9)
    bx[1].set_title('x/y/z 残差随时间  (APE 均方根=%.2f 米)' % res.ape_rmse)
    fig2.tight_layout()

    # ===== 图 3: x-y 俯视轨迹, 按高度 z 上色 + 右侧色条 =====
    fig3 = Figure(figsize=(16, 6.5)); cx = fig3.subplots(1, 1)
    cx.plot(gt_t[:, 0], gt_t[:, 1], '-', color='0.7', lw=5, alpha=0.5,
            label=gt_lab, zorder=1)                       # 灰色参考
    pts = es_al[:, :2].reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap='viridis', zorder=3)
    lc.set_array(es_al[:-1, 2]); lc.set_linewidth(2.5)
    cx.add_collection(lc)
    cx.plot(es_al[0, 0], es_al[0, 1], '^', color='red', ms=11, label='起点', zorder=5)
    cb = fig3.colorbar(lc, ax=cx, pad=0.02); cb.set_label('高度 z [米]', fontsize=11)
    cx.set_xlabel('x [米]'); cx.set_ylabel('y [米]'); cx.grid(alpha=.3)
    cx.legend(loc='best', fontsize=9)
    cx.set_aspect('equal'); cx.autoscale()
    cx.set_title('估计轨迹俯视图(颜色=高度 z),灰线为真值 GT')
    fig3.tight_layout()

    return [("1. 轨迹 / APE", fig1), ("2. 姿态漂移 / 残差", fig2), ("3. 高度着色轨迹", fig3)]


def save_figures(figs, out_prefix, dpi=130):
    """保存图；无 GT 时输出 xy/height，有 GT 时另输出 diag。"""
    paths = []
    names = ("xy.png", "height.png") if len(figs) == 2 else (
        "xy.png", "diag.png", "height.png")
    for (_, fig), name in zip(figs, names):
        p = out_prefix + name
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    return paths


def show_window(figs, title="eval_map: 估计 vs 真值"):
    """弹一个带 tab 的 Qt 窗口(每个 tab 一张图 + 导航工具栏,可缩放平移)。"""
    from matplotlib.backends.backend_qt5agg import (FigureCanvasQTAgg as FC,
                                                    NavigationToolbar2QT as NavTB)
    from matplotlib.backends.qt_compat import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = QtWidgets.QTabWidget()
    w.setWindowTitle(title)
    for name, fig in figs:
        c = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(c)
        canvas = FC(fig)
        v.addWidget(NavTB(canvas, c))
        v.addWidget(canvas)
        w.addTab(c, name)
    w.resize(1500, 950)
    w.show()
    app.exec_()


# ────────────────────────── 3b. 多次建图轨迹对比 ──────────────────────────

@dataclass
class CompareItem:
    """单条参与对比的轨迹(已按有无 GT 处理好坐标系)。"""
    label: str
    path: str
    xyz: np.ndarray          # Nx3 画图用位置
    tt: np.ndarray           # 相对时间 [秒]
    ape_rmse: float = None   # 有 GT 时: 当前对齐方式的 APE rmse
    evo_rmse: float = None   # 有 GT 时: evo Umeyama APE rmse(evo 库或内置同类)
    src: Source = None
    t_abs: np.ndarray = None # 绝对时间戳 [秒]
    t_off: float = 0.0       # 相对共同零点的起步延迟 [秒]
    yaw_off: float = 0.0     # 无 GT 时相对参考轨迹的 yaw [度]


@dataclass
class CompareResult:
    """多次建图对比结果: 叠画用的数组 + 摘要指标。"""
    items: list              # [CompareItem, ...]
    gt_t: np.ndarray = None  # GT 全部位置; 无 GT 时为 None
    out: str = ""            # 图片前缀, 如 .../compare_
    rot: str = "auto"        # 与 run() 相同: auto / rot90 / none / evo
    gt_label: str = "真值 GT"

    def gt_legend(self):
        return (self.gt_label or "").strip() or "真值 GT"

    def summary(self):
        L = ["对比轨迹 %d 条%s" % (
            len(self.items), " (含 GT)" if self.gt_t is not None else " (无 GT)")]
        for it in self.items:
            dur = (it.tt[-1] - it.tt[0]) if len(it.tt) else 0.0
            line = "  %-24s  %5d 帧  时长 %.1f 秒" % (it.label, len(it.xyz), dur)
            if it.t_off > 0.05:
                line += "  起步 +%.1f s" % it.t_off
            if abs(it.yaw_off) > 1.0:
                line += "  旋转 %+.1f°" % it.yaw_off
            if it.ape_rmse is not None:
                if self.rot == "evo":
                    line += "  evo APE rmse %.3f m" % it.ape_rmse
                else:
                    evo = ("%.3f" % it.evo_rmse) if it.evo_rmse is not None else "—"
                    line += "  固定首帧 APE rmse %.3f m  evo %s m" % (it.ape_rmse, evo)
            L.append(line)
        return "\n".join(L)


def _compare_label(path):
    """列表/图例用短名: 目录取末级名; 通用文件名 traj/trajectory 则用父目录名。"""
    path = os.path.expanduser(path).rstrip("/")
    if os.path.isdir(path):
        return os.path.basename(path) or path
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem in ("traj", "trajectory", "poses"):
        parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
        return parent or stem
    return stem


# 首帧时间相差超过这个值,判定各条不在同一时钟,不再强行对齐
_COMPARE_CLOCK_MAX = 3600.0
_COMPARE_ASSOC_DT = (0.2, 0.5, 1.0)   # 重叠配对时间阈值,由紧到松
_COMPARE_MIN_PAIRS = 10


def _nearest_idx(ts_src, ts_dst):
    """每个 src 时间戳在已排序的 dst 里的最近邻下标。"""
    ts_src = np.asarray(ts_src)
    ts_dst = np.asarray(ts_dst)
    if len(ts_dst) == 1:
        return np.zeros(len(ts_src), dtype=int)
    idx = np.clip(np.searchsorted(ts_dst, ts_src, side="left"), 1, len(ts_dst) - 1)
    left = idx - 1
    return np.where(np.abs(ts_dst[idx] - ts_src) < np.abs(ts_dst[left] - ts_src),
                    idx, left)


def _associate_xyz(ts_a, xyz_a, ts_b, xyz_b, max_dt):
    """时间戳最近邻配对,从较疏的一侧发起,返回 (Pa, Pb)。"""
    if len(ts_a) == 0 or len(ts_b) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    if len(ts_a) <= len(ts_b):
        ib = _nearest_idx(ts_a, ts_b)
        ok = np.abs(ts_b[ib] - ts_a) < max_dt
        return xyz_a[ok], xyz_b[ib[ok]]
    ia = _nearest_idx(ts_b, ts_a)
    ok = np.abs(ts_a[ia] - ts_b) < max_dt
    return xyz_a[ia[ok]], xyz_b[ok]


def _umeyama_yaw(P, Q):
    """绕竖直轴把 P 对齐到 Q,返回 (R 3x3, t 3,)。
    只估计 yaw 和三维平移。俯仰/横滚会把水平位移旋进 z,高度图就不能再当各条自己的高度。"""
    Pc = P[:, :2] - P[:, :2].mean(0)
    Qc = Q[:, :2] - Q[:, :2].mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    if d == 0:
        d = 1.0
    R2 = Vt.T @ np.diag([1.0, d]) @ U.T
    yaw = np.arctan2(R2[1, 0], R2[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0],
                  [s,  c, 0.0],
                  [0.0, 0.0, 1.0]])
    return R, Q.mean(0) - R @ P.mean(0)


def _sync_compare_clock(items, has_gt, mode="auto", log=print):
    """多次对比: 高度图用共同时间零点; 无 GT 时俯视对齐由 mode 决定:

    mode="auto"  (默认) 重叠段绕竖直轴对齐 (Umeyama yaw) + 原点=最晚起步.
                         ORB/VINS 坐标系常差一个偏航,自动纠正.
    mode="start"         仅平移 (无旋转), 每条轨迹起点移到共同原点.
                         不做姿态对齐,原始坐标长什么样就长什么样.
    """
    if not items or any(it.t_abs is None or len(it.t_abs) == 0 for it in items):
        return
    starts = [float(it.t_abs[0]) for it in items]
    t0, t_align = min(starts), max(starts)
    span = t_align - t0
    if span > _COMPARE_CLOCK_MAX:
        log("[WARN] 各条轨迹首帧时间相差 %.0f 秒,不像同一时钟,"
            "高度图仍各自从 0 起" % span)
        return
    for it in items:
        it.tt = it.t_abs - t0
        it.t_off = float(it.t_abs[0] - t0)
    if span > 0.5:
        late = ", ".join("%s +%.1fs" % (it.label, it.t_off)
                         for it in items if it.t_off > 0.5)
        log("共同时间零点取最早首帧; 最晚起步 +%.1f 秒 (%s)" % (span, late))
    if has_gt:
        return

    # ---- 起点对齐: 仅平移, 各条轨迹各自从自己的起点归零 ----
    if mode == "start":
        log("俯视起点对齐: 各轨迹仅做平移 (无旋转), 起点统一归零")
        for it in items:
            it.xyz = it.xyz - it.xyz[0]
            it.yaw_off = 0.0
        return

    # ---- 自动对齐 (默认): 重叠段绕竖轴对齐 ----
    ref = min(items, key=lambda it: float(it.t_abs[0]))
    t_lo = max(float(it.t_abs[0]) for it in items)
    t_hi = min(float(it.t_abs[-1]) for it in items)
    if t_hi - t_lo < 1.0:
        log("[WARN] 重叠时段只有 %.1f 秒,俯视只把最晚起步挪到原点" % (t_hi - t_lo))
        for it in items:
            i = int(np.argmin(np.abs(it.t_abs - t_align)))
            it.xyz = it.xyz - it.xyz[i]
        return

    log("俯视参考 %s, 重叠 %.1f -> %.1f 秒,绕竖直轴对齐后原点取最晚起步"
        % (ref.label, t_lo - t0, t_hi - t0))
    aligned_ids = set()
    for it in items:
        if it is ref:
            aligned_ids.add(id(it))
            continue
        ma = (it.t_abs >= t_lo) & (it.t_abs <= t_hi)
        mb = (ref.t_abs >= t_lo) & (ref.t_abs <= t_hi)
        P = Q = None
        for max_dt in _COMPARE_ASSOC_DT:
            P, Q = _associate_xyz(it.t_abs[ma], it.xyz[ma],
                                  ref.t_abs[mb], ref.xyz[mb], max_dt)
            if len(P) >= _COMPARE_MIN_PAIRS:
                break
        n = 0 if P is None else len(P)
        if n < _COMPARE_MIN_PAIRS:
            log("[WARN] %s 与 %s 重叠只配上 %d 对,这条只做平移"
                % (it.label, ref.label, n))
            continue
        R, tvec = _umeyama_yaw(P, Q)
        it.xyz = (R @ it.xyz.T).T + tvec
        it.yaw_off = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        aligned_ids.add(id(it))
        Pal = (R @ P.T).T + tvec
        rmse_xy = float(np.sqrt(((Pal[:, :2] - Q[:, :2]) ** 2).sum(1).mean()))
        log("  %s -> %s  %d 对  yaw %+.1f°  平面 rmse %.3f m (高度只平移)"
            % (it.label, ref.label, n, it.yaw_off, rmse_xy))

    origin = ref.xyz[int(np.argmin(np.abs(ref.t_abs - t_align)))].copy()
    for it in items:
        if id(it) in aligned_ids:
            it.xyz = it.xyz - origin
        else:
            i = int(np.argmin(np.abs(it.t_abs - t_align)))
            it.xyz = it.xyz - it.xyz[i]


def run_compare(trajs, gt=None, rot="auto", log=print, labels=None, gt_label=""):
    """多条估计轨迹对比: 复用 run(), 整理成 CompareResult。至少 2 条。
    labels 与 trajs 等长,非空项作为图例名; 空则仍按文件名取。
    时间轴用共同零点(最早首帧); 无 GT 时俯视按重叠段绕竖直轴对齐到最早那条,
    原点取最晚起步时刻,避免 ORB 晚初始化导致叠不上。高度不做俯仰对齐。"""
    trajs = [os.path.expanduser(t) for t in trajs]
    if len(trajs) < 2:
        raise ValueError("对比至少需要 2 条估计轨迹")
    gt = os.path.expanduser(gt) if gt else ""
    if gt and not os.path.isfile(gt) and not os.path.isdir(gt):
        raise FileNotFoundError("找不到 GT: %s" % gt)
    if labels is None:
        labels = []

    items = []
    gt_t = None
    labels_seen = {}
    for i, traj in enumerate(trajs):
        log("\n===== [%d/%d] %s =====" % (i + 1, len(trajs), traj))
        res = run(traj, gt or None, rot=rot, log=log)
        custom = str(labels[i]).strip() if i < len(labels) and labels[i] else ""
        label = custom or _compare_label(traj)
        # 自动名重名时加序号; 用户指定的图例名原样用
        if not custom:
            n = labels_seen.get(label, 0) + 1
            labels_seen[label] = n
            if n > 1:
                label = "%s (#%d)" % (label, n)
        else:
            labels_seen[label] = labels_seen.get(label, 0) + 1

        if gt:
            xyz = res.es_al
            if gt_t is None:
                gt_t = res.gt_t
            ape_rmse = res.ape_rmse
            evo_rmse = res.evo.get("rmse") if res.evo else None
        else:
            # 先保留原坐标,后面按共同时刻再平移(不再各自首帧归零)
            xyz = res.es_t.copy()
            ape_rmse = evo_rmse = None
        # 与 xyz 等长的相对时间(有 GT 时 tt 是匹配帧,不能直接用)
        tt = res.es_tt if res.es_tt is not None else res.tt

        items.append(CompareItem(
            label=label, path=traj, xyz=xyz, tt=tt,
            ape_rmse=ape_rmse, evo_rmse=evo_rmse, src=res.src,
            t_abs=res.es_ts))

    # 多次对比无 GT 时的对齐模式: start 表示纯平移起点对齐; 其余走默认绕竖轴对齐
    align_mode = "start" if rot == "start" else "auto"
    _sync_compare_clock(items, has_gt=bool(gt), mode=align_mode, log=log)

    out_dir = os.path.dirname(os.path.abspath(items[0].src.out))
    out = os.path.join(out_dir, "compare_")
    cmp = CompareResult(items=items, gt_t=gt_t, out=out, rot=rot,
                        gt_label=(gt_label or "").strip() or "真值 GT")
    log("\n" + cmp.summary())
    return cmp


def _mark_start_end(ax, xyz, color, ms=8, tt=None, z=None):
    """在轨迹(或 z–t 曲线)的起点/终点画小三角和方块,黑边保证叠在同色线上也能看见。"""
    kw = dict(color=color, ms=ms, markeredgecolor='k', markeredgewidth=0.5, zorder=6)
    if tt is None:
        ax.plot(xyz[0, 0], xyz[0, 1], '^', **kw)
        ax.plot(xyz[-1, 0], xyz[-1, 1], 's', **kw)
    else:
        ax.plot(tt[0], z[0], '^', **kw)
        ax.plot(tt[-1], z[-1], 's', **kw)


def _legend_with_ends(ax, fontsize=8, loc='best'):
    """在已有图例后追加「△起点 □终点」,避免每条轨迹各标一次刷屏。"""
    from matplotlib.lines import Line2D
    h, lab = ax.get_legend_handles_labels()
    h += [
        Line2D([0], [0], marker='^', color='k', linestyle='None', ms=7, label='起点'),
        Line2D([0], [0], marker='s', color='k', linestyle='None', ms=7, label='终点'),
    ]
    lab += ['起点', '终点']
    ax.legend(h, lab, loc=loc, fontsize=fontsize)


def make_compare_figures(cmp):
    """多次对比出图: 叠加 x-y + z–时间, 以及一张俯视大图。起终点用 △ / □ 标出。"""
    setup_cn_font()
    from matplotlib.figure import Figure

    items = cmp.items
    gt_t = cmp.gt_t
    gt_lab = cmp.gt_legend()

    fig1 = Figure(figsize=(14, 6.5))
    ax = fig1.subplots(1, 2)
    if gt_t is not None:
        ax[0].plot(gt_t[:, 0], gt_t[:, 1], '-', color='0.55', lw=4, alpha=0.7,
                   label='%s (%d)' % (gt_lab, len(gt_t)), zorder=1)
        _mark_start_end(ax[0], gt_t, '0.35', ms=8)
    for i, it in enumerate(items):
        c = "C%d" % (i % 10)
        ax[0].plot(it.xyz[:, 0], it.xyz[:, 1], '-', color=c, lw=1.4,
                   label='%s (%d)' % (it.label, len(it.xyz)), zorder=3)
        _mark_start_end(ax[0], it.xyz, c, ms=8)
        ax[1].plot(it.tt, it.xyz[:, 2], '-', color=c, lw=1.2,
                   label=it.label)
        _mark_start_end(ax[1], it.xyz, c, ms=7, tt=it.tt, z=it.xyz[:, 2])
    ax[0].set_xlabel('x [米]'); ax[0].set_ylabel('y [米]')
    ax[0].axis('equal'); ax[0].grid(alpha=.3)
    _legend_with_ends(ax[0], fontsize=8)
    align_title = (
        '起点对齐, 无旋转' if (gt_t is None and cmp.rot == "start") else
        '绕竖直轴对齐, 原点=最晚起步' if gt_t is None else
        'evo Umeyama 对齐' if (gt_t is not None and cmp.rot == "evo") else
        '固定首帧对齐')
    ax[0].set_title('轨迹俯视叠加' + (' (%s)' % align_title if align_title else ''))
    ax[1].set_xlabel('时间 [秒]'); ax[1].set_ylabel('高度 z [米]')
    ax[1].grid(alpha=.3)
    _legend_with_ends(ax[1], fontsize=8)
    ax[1].set_title('高度 z 随时间 (共同时间零点)')
    fig1.tight_layout()

    fig2 = Figure(figsize=(12, 9))
    bx = fig2.subplots(1, 1)
    if gt_t is not None:
        bx.plot(gt_t[:, 0], gt_t[:, 1], '-', color='0.7', lw=5, alpha=0.5,
                label=gt_lab, zorder=1)
        _mark_start_end(bx, gt_t, '0.35', ms=9)
    for i, it in enumerate(items):
        c = "C%d" % (i % 10)
        bx.plot(it.xyz[:, 0], it.xyz[:, 1], '-', color=c, lw=1.6,
                label=it.label, zorder=3)
        _mark_start_end(bx, it.xyz, c, ms=9)
    bx.set_xlabel('x [米]'); bx.set_ylabel('y [米]'); bx.grid(alpha=.3)
    _legend_with_ends(bx, fontsize=9)
    bx.set_aspect('equal'); bx.autoscale()
    align_title2 = (
        '起点对齐, 无旋转' if (gt_t is None and cmp.rot == "start") else
        '绕竖直轴对齐, 原点=最晚起步' if gt_t is None else
        'evo Umeyama 对齐' if (gt_t is not None and cmp.rot == "evo") else
        '灰线为 GT')
    bx.set_title('轨迹俯视叠加(大图) · ' + align_title2)
    fig2.tight_layout()

    return [("1. 叠加轨迹", fig1), ("2. 俯视大图", fig2)]


def save_compare_figures(figs, out_prefix, dpi=130):
    """保存对比图: <out_prefix>overlay.png / xy.png。"""
    paths = []
    names = ("overlay.png", "xy.png")
    for (_, fig), name in zip(figs, names):
        p = out_prefix + name
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    return paths


# ────────────────────────── 4. 一站式入口 ──────────────────────────

def _prepare_tum(path, tmpdir, log=print):
    """把任意支持的轨迹洗成 evo 能读的干净 TUM,返回 Source(est 已填)。
    中间文件写进 tmpdir,不往数据目录落盘。"""
    src = resolve_source(path)
    extract_tum(src, tmpdir, log)
    return src


def run(traj, gt=None, rot="auto", log=print, est_label="", gt_label=""):
    """UI 调这个: 轨迹路径 + 可选 GT -> Result。不出图不存盘。
    est_label / gt_label 是图例名,空则用默认「估计 est」「真值 GT」。"""
    gt = os.path.expanduser(gt) if gt else ""
    if gt and not os.path.isfile(gt) and not os.path.isdir(gt):
        raise FileNotFoundError("找不到 GT: %s" % gt)
    src = resolve_source(traj)
    with tempfile.TemporaryDirectory() as tmp:   # 中间 TUM 只活在这里, 退出即清掉
        extract_tum(src, tmp, log)
        if gt and src.ts_src == "synthetic":
            log("[WARN] 估计轨迹的时间戳是造出来的,和 GT 按时间戳匹配几乎必然失败;"
                "要评精度请补一份 times.txt")
        if not gt:
            log("[3/3] 未提供 GT，跳过精度评测，仅生成轨迹图")
            es_ts, es_t, _ = load_tum(src.est)
            res = Result(src=src, gt_path="", es_t=es_t, es_al=es_t, rot=rot)
            res.tt = es_ts - es_ts[0]
            res.es_tt = res.tt
            res.es_ts = es_ts
            res.est_label = (est_label or "").strip()
            res.gt_label = (gt_label or "").strip()
            return res
        # GT 与估计轨迹走同一套识别/清洗: 逗号 csv、纳秒时间戳、多余列、KITTI/VINS
        log("[GT] 准备真值轨迹: %s" % gt)
        gt_dir = os.path.join(tmp, "gt")
        os.makedirs(gt_dir)
        gt_src = _prepare_tum(gt, gt_dir, log)
        if gt_src.ts_src == "synthetic":
            log("[WARN] GT 的时间戳是造出来的,和估计轨迹按时间戳匹配几乎必然失败")
        gt_clean = gt_src.est
        if rot == "evo":
            log("[3/3] 对齐: evo Umeyama (SE3, 与 evo ape -a 同类)")
        else:
            log("[3/3] 对齐: 固定首帧 (%s)" % rot)
        res = analyze(gt_clean, src.est, rot=rot, src=src, log=log)
        res.gt_path = gt                       # 给 UI 看原始路径,临时文件马上就删
        try:
            res.evo = evo_ape(gt_clean, src.est, max_dt=res.assoc_dt)
        except Exception as ex:                  # 没装 evo 也不该挡住其余指标
            log("[WARN] evo 库不可用: %s" % ex)
            if rot == "evo" and res.ape is not None and len(res.ape):
                a = res.ape
                res.evo = {
                    "max": float(a.max()), "mean": float(a.mean()),
                    "median": float(np.median(a)), "min": float(a.min()),
                    "rmse": res.ape_rmse, "std": float(a.std()),
                }
                log("    改用内置 Umeyama APE 统计(与 evo ape -a 同类)")
        res.est_label = (est_label or "").strip()
        res.gt_label = (gt_label or "").strip()
    return res


class _CnParser(argparse.ArgumentParser):
    """参数出错时给中文提示 + 完整用法,而不是干巴巴一行英文。"""

    def error(self, message):
        sys.stderr.write("参数有误: %s\n\n" % message)
        self.print_help(sys.stderr)
        sys.exit(2)


def main(argv=None):
    # 通过 eval_map.sh 调进来时显示 .sh 的名字,直接跑 .py 就显示 .py
    prog = os.path.basename(os.environ.get("EVAL_MAP_PROG") or sys.argv[0] or "eval_map.py")
    ap = _CnParser(
        prog=prog,
        description="建图轨迹精度评测 vs GT（GT 可省略，仅画估计轨迹）",
        usage="%(prog)s <轨迹(地图目录 或 轨迹文件)> [GT路径] [--show] [--rot90|--no-rot90|--evo]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="对齐方式:\n"
               "  默认自动    固定首帧; 纯偏航靠近 90° 倍数则吸附,否则用实测旋转(ORB 相机系)\n"
               "  --rot90     固定首帧,强制 Rz(90),wuba_slam 的 IMU 系轨迹\n"
               "  --no-rot90  固定首帧,强制不旋转,ultrafusion 这类已在 GT 系的轨迹\n"
               "  --evo       Umeyama SE3 对齐后再算 APE,与 evo ape -a 同类(全局精度)\n"
               "\n例:\n"
               "  %(prog)s ~/wuba_robot/maps/map_seq06_backpack \\\n"
               "      ~/slam_dataset/backpack2025/gt/seq06/gt/GT_pose.txt --show\n"
               "  %(prog)s ~/ros_workspace/ultrafusion/uf_output/backpack_seq06/trajectory.tum \\\n"
               "      ~/slam_dataset/backpack2025/gt/seq06/gt/GT_pose.txt --show --no-rot90")
    ap.add_argument("traj", help="地图目录(自动找 traj -> trajectory.tum -> trajectory.txt"
                                 " -> poses.txt) 或 轨迹文件(traj 二进制 / TUM / KITTI / "
                                 "VINS csv,格式按内容自动识别)")
    ap.add_argument("gt", nargs="?", default=None,
                    help="可选 GT (TUM / KITTI / VINS csv,与估计轨迹同样按内容识别;"
                         "支持逗号分隔、纳秒时间戳、末尾多余列)")
    ap.add_argument("--show", action="store_true", help="弹出可交互窗口(可缩放平移)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--rot90", dest="rot", action="store_const", const="rot90",
                   help="强制 body 外参 Rz(90) (wuba_slam IMU 系轨迹)")
    g.add_argument("--no-rot90", "--norot", dest="rot", action="store_const", const="none",
                   help="强制不旋转 (ultrafusion 这类已在 GT 系的轨迹)")
    g.add_argument("--evo", dest="rot", action="store_const", const="evo",
                   help="evo 风格 Umeyama 刚体对齐后再算 APE (全局精度)")
    ap.set_defaults(rot="auto")

    if argv is None:
        argv = sys.argv[1:]
    if not argv:                       # 裸跑: 直接给完整中文用法,不报错刷屏
        ap.print_help()
        return 1
    a = ap.parse_args(argv)

    if a.show:
        os.environ.setdefault("DISPLAY", ":1")
    try:
        res = run(a.traj, a.gt, rot=a.rot)
    except Exception as ex:
        sys.exit("[ERR] %s" % ex)

    print()
    print("===== %s =====" % (
        "RPE (扣除 body 系固定偏置后, translation) + 图"
        if a.gt else "估计轨迹可视化"))
    print(res.summary())
    figs = make_figures(res)
    for p in save_figures(figs, res.src.out):
        print("  图已存            %s" % p)
    if a.show:
        show_window(figs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

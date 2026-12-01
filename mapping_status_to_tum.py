#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把前端 mapping_status.txt 转成 TUM 轨迹（供 degeneracy_eval.py 的 --est 用）。

mapping_status.txt 每条记录形如：
    [Mapping] timestamp 1750129250.999791, p: 77.02 332.36 -19.26
    rot: 2.007550 1.220435 -95.234933      # 欧拉角(度) roll pitch yaw (绕 X,Y,Z)
    vel: ...
输出 TUM 8 列: timestamp tx ty tz qx qy qz qw

命令行用法:
    python3 mapping_status_to_tum.py <mapping_status.txt> <out.tum>

也可被 degeneracy_eval.py 直接 import parse_mapping_status()。
"""
import re
import sys

import numpy as np


def euler_deg_to_quat(r, p, y):
    r, p, y = np.radians([r, p, y])
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yq = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, yq, z, w


def parse_mapping_status(path):
    """解析 mapping_status.txt，返回记录列表 [(t,tx,ty,tz,qx,qy,qz,qw), ...]。"""
    recs = []
    t = p = None
    with open(path) as f:
        for line in f:
            m = re.search(r"timestamp\s+([\d.]+),\s*p:\s*"
                          r"([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)", line)
            if m:
                t = float(m.group(1))
                p = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
                continue
            m = re.match(r"\s*rot:\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)", line)
            if m and t is not None:
                qx, qy, qz, qw = euler_deg_to_quat(
                    float(m.group(1)), float(m.group(2)), float(m.group(3)))
                recs.append((t, p[0], p[1], p[2], qx, qy, qz, qw))
                t = p = None
    return recs


def main():
    if len(sys.argv) != 3:
        sys.exit("用法: mapping_status_to_tum.py <mapping_status.txt> <out.tum>")
    src, dst = sys.argv[1], sys.argv[2]
    recs = parse_mapping_status(src)
    if not recs:
        sys.exit("[ERR] 未解析到任何 [Mapping] 记录: %s" % src)
    with open(dst, "w") as f:
        for r in recs:
            f.write("%.6f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n" % r)
    print("[OK] 写出 %d 帧 -> %s" % (len(recs), dst))


if __name__ == "__main__":
    main()

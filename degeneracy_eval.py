#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DCReg 退化检测离线可视化脚本。

用途
----
把前端每帧输出的退化指标（degeneracy.csv 或录制 bag 里的 /slam_degeneracy）
画成逐轴时间线，用于肉眼核对检测时间窗/轴与阈值：

  逐轴条件数 axis_cond（蓝，hi=deg）
  + 归一化最小特征值 abs_lambda（橙，lo=deg）
  + 退化 flag 阴影带（红，=CSV 的 mask 列）
  + 可选阈值参考线：相对条件数阈值 / 平移·旋转绝对可观测度阈值

输入
----
--deg  degeneracy.csv       前端落盘的退化指标（列顺序见下 COLS；首行元信息行会被跳过）
       或用 --bag 从录制 bag 的 /slam_degeneracy 提取（需要 rosbag python 环境）
       或用 --log-dir 自动发现并按时间合并多段 *_slam_degeneracy.csv

示例
----
  python3 degeneracy_eval.py --deg ~/.ros/log/.../degeneracy.csv \
      --cond-th 20 --out ./deg_report
"""
import argparse
import os
import sys

import numpy as np

# degeneracy.csv 列顺序（与 evaluator.cc::DcRegWriteCsv 一致，0 基）
AXES = ["x", "y", "z", "roll", "pitch", "yaw"]
COLS = {
    "timestamp": 0,
    "is_degenerate": 1,
    "is_degenerate_raw": 2,
    "cond_full": 3,
    "cond_schur_rot": 4,
    "cond_schur_trans": 5,
    "axis_cond": slice(6, 12),
    "abs_lambda": slice(12, 18),
    "axis_cond_smoothed": slice(18, 24),
    "abs_lambda_smoothed": slice(24, 30),
    "superloc": slice(30, 36),
    "mask": slice(36, 42),
    "raw_mask": slice(42, 48),
}
N_COLS = 48


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def load_degeneracy_csv(path):
    """读 degeneracy.csv，跳过无法解析为 48 列浮点的行（含日志系统首行元信息）。"""
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < N_COLS:
                continue
            try:
                vals = [float(p) for p in parts[:N_COLS]]
            except ValueError:
                continue  # 元信息行 / 表头
            rows.append(vals)
    if not rows:
        sys.exit("[ERR] degeneracy.csv 未解析到有效数据行: %s" % path)
    return np.asarray(rows)


def load_degeneracy_bag(bag_path, topic="/slam_degeneracy"):
    """从 bag 提取 /slam_degeneracy（Float64MultiArray）为同 CSV 的矩阵。"""
    try:
        import rosbag
    except ImportError:
        sys.exit("[ERR] 需要 rosbag python 环境才能用 --bag，或改用 --deg CSV")
    rows = []
    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[topic]):
            d = list(msg.data)
            if len(d) >= N_COLS:
                rows.append(d[:N_COLS])
    if not rows:
        sys.exit("[ERR] bag 中未找到 %s 消息" % topic)
    return np.asarray(rows)


def _discover(dirs, pattern):
    """在给定目录(可多个)下递归匹配 pattern，按文件名排序去重返回。"""
    import glob
    files = []
    for d in dirs:
        files += glob.glob(os.path.join(d, "**", pattern), recursive=True)
    return sorted(set(files))


def load_degeneracy_dirs(dirs):
    """自动发现并按时间戳合并多段 *_slam_degeneracy.csv（如 log2 前半段 + log3 后半段）。"""
    files = _discover(dirs, "*_slam_degeneracy.csv")
    if not files:
        sys.exit("[ERR] --log-dir 下未找到 *_slam_degeneracy.csv: %s" % dirs)
    mats = [load_degeneracy_csv(fp) for fp in files]
    arr = np.vstack(mats)
    arr = arr[np.argsort(arr[:, COLS["timestamp"]])]  # 跨段按时间排序
    print("[log-dir] 合并 %d 帧退化指标，来自 %d 个文件:" % (len(arr), len(files)))
    for fp in files:
        print("          %s" % fp)
    return arr


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="DCReg 退化检测离线可视化")
    ap.add_argument("--deg", help="degeneracy.csv 路径")
    ap.add_argument("--bag", help="录制 bag（含 /slam_degeneracy），与 --deg 二选一")
    ap.add_argument("--log-dir", nargs="+", dest="log_dir",
                    help="一个或多个 slam log 目录(可含子目录)，自动发现并按时间合并"
                         "多段 *_slam_degeneracy.csv")
    ap.add_argument("--out", default="./deg_report", help="输出目录")
    ap.add_argument("--use-smoothed", action="store_true",
                    help="曲线用 EMA 平滑后的 axis_cond/abs_lambda")
    ap.add_argument("--cond-th", type=float, default=20.0,
                    help="相对条件数阈值参考线（与 dcreg_condition_threshold 对应，"
                         "画在蓝色 axis_cond 轴上；0=不画）")
    ap.add_argument("--abs-th-trans", type=float, default=0.0,
                    help="在 x/y/z 面板画一条平移绝对可观测度阈值参考线(0=不画)")
    ap.add_argument("--abs-th-rot", type=float, default=0.0,
                    help="在 roll/pitch/yaw 面板画一条旋转绝对可观测度阈值参考线(0=不画)")
    args = ap.parse_args()

    if not (args.deg or args.bag or args.log_dir):
        sys.exit("[ERR] 需提供 --log-dir / --deg / --bag 之一")
    os.makedirs(args.out, exist_ok=True)

    if args.log_dir:
        deg = load_degeneracy_dirs(args.log_dir)
    elif args.bag:
        deg = load_degeneracy_bag(args.bag)
    else:
        deg = load_degeneracy_csv(args.deg)
    deg_t = deg[:, COLS["timestamp"]]
    cond_key = "axis_cond_smoothed" if args.use_smoothed else "axis_cond"
    abs_key = "abs_lambda_smoothed" if args.use_smoothed else "abs_lambda"
    axis_cond = deg[:, COLS[cond_key]]
    abs_lambda = deg[:, COLS[abs_key]]
    mask = deg[:, COLS["mask"]] > 0.5

    print("\n逐轴检测触发帧数（共 %d 帧）: %s"
          % (len(deg), dict(zip(AXES, mask.sum(0).astype(int)))))

    # 画图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] 无 matplotlib，跳过画图")
        return

    t0 = deg_t[0]
    xmax = (deg_t - t0).max()
    fig, axarr = plt.subplots(6, 1, figsize=(15, 16), sharex=True)
    for k, ax in enumerate(AXES):
        p = axarr[k]
        p.plot(deg_t - t0, axis_cond[:, k], color="tab:blue",
               label="axis_cond(%s)" % cond_key)
        # 退化 flag 阴影（=CSV mask 列）
        flag = mask[:, k]
        p.fill_between(deg_t - t0, 0, 1, where=flag, transform=p.get_xaxis_transform(),
                       color="red", alpha=0.12, step="pre", label="detect flag")
        # 相对条件数阈值参考线（画在蓝色 cond 轴上）
        if args.cond_th > 0:
            p.axhline(args.cond_th, color="tab:blue", ls="--", lw=2.0,
                      alpha=0.9, zorder=9, label="cond_th=%g" % args.cond_th)
            p.text(xmax, args.cond_th, " cond_th=%g" % args.cond_th,
                   ha="right", va="bottom", fontsize=8, color="tab:blue", zorder=11)
        p.set_ylabel("cond %s (hi=deg)" % ax, color="tab:blue")
        p.set_yscale("log")
        p.grid(True, alpha=0.3)
        # 右轴（外移）：abs_lambda 绝对可观测度（低=退化），log 刻度
        s = p.twinx()
        s.spines["right"].set_position(("axes", 1.075))
        s.plot(deg_t - t0, abs_lambda[:, k], color="tab:orange", alpha=0.8,
               label="abs_lambda(%s)" % abs_key)
        s.set_yscale("log")
        s.set_ylabel("abs_lambda (lo=deg)", color="tab:orange")
        abs_th = args.abs_th_trans if k < 3 else args.abs_th_rot
        if abs_th > 0:
            s.plot([0, xmax], [abs_th, abs_th], color="red", ls="--", lw=2.5,
                   alpha=0.95, zorder=10, label="abs_th=%g" % abs_th)
            s.text(xmax, abs_th, " abs_th=%g" % abs_th, ha="right", va="bottom",
                   fontsize=8, color="red", zorder=11)
        if k == 0:
            p.legend(loc="upper left", fontsize=8)
            s.legend(loc="upper right", fontsize=8)
    axarr[-1].set_xlabel("time (s)")
    fig.suptitle("DCReg degeneracy timeline  "
                 "(cond=blue hi=deg, abs_lambda=orange lo=deg, mask=red, cond_th=blue dashed)")
    out_png = os.path.join(args.out, "degeneracy_timeline.png")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_png, dpi=120)
    print("\n[OK] 图已保存: %s" % out_png)
    print("提示：蓝线 axis_cond 越过 cond_th 虚线且持续 dcreg_on_frames 帧即触发"
          "红色 flag；漏报→调小 dcreg_condition_threshold，误报→调大。")


if __name__ == "__main__":
    main()

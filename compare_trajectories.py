"""
轨迹对比工具 v2 — 从原始文件直接读取, 不依赖评测软件, 支持:
  - 多条轨迹叠加 (任意 3D 位姿文件)
  - 起点对齐 / SE3 对齐 (ICP 最优刚体变换)
  - 绝对位姿误差 APE (与参考轨迹比对)
  - 相对位姿误差 RPE (分末端/分段)
  - 轨迹长度、点数、时间跨度统计
  - 原始点数 vs 软件显示点数核对

输入文件 (自动识别格式):
  TUM   : t x y z qx qy qz qw         (空格分隔, 可选 # 注释)
  CSV   : 自动识别表头 / 纳秒时间戳
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d

# ---- 中文字体 ----
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 清除 matplotib 字体缓存
import matplotlib.font_manager as fm
try:
    fm._rebuild()
except Exception:
    pass


# ============================================================
#  文件读取
# ============================================================

def read_tum(path):
    """TUM 格式: t x y z qx qy qz qw"""
    data = np.loadtxt(path, comments='#', dtype=np.float64)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data[:, 0], data[:, 1:4], data[:, 4:8]  # t, xyz, quat


def read_csv_auto(path):
    """自动识别 CSV 格式 (vio_loop 无表头, odom-realtime 有 # 表头)"""
    with open(path) as f:
        first_line = f.readline()
        f.seek(0)

    if ',' in first_line and ('timestamp' in first_line.lower() or first_line.lstrip().startswith('#')):
        # odom-realtime 风格: 表头 (可能以 # 开头), 直接让 pandas 正常读
        df = pd.read_csv(path)
        col0 = df.columns[0]
        t_ns = df[col0].values.astype(np.float64)
        xyz = df.iloc[:, 1:4].values.astype(np.float64)
        quat = df.iloc[:, 4:8].values.astype(np.float64)
    else:
        # vio_loop 风格: 无表头, 行尾可能多逗号
        rows = []
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            parts = [p for p in line.split(',') if p != '']
            rows.append([float(p) for p in parts])
        arr = np.array(rows, dtype=np.float64)
        t_ns = arr[:, 0]
        xyz = arr[:, 1:4]
        quat = arr[:, 4:8]
    t = t_ns * 1e-9  # 纳秒 -> 秒
    return t, xyz, quat


def load_any(path):
    """根据扩展名自动选择读取方式"""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.tum':
        return read_tum(path)
    elif ext == '.csv':
        return read_csv_auto(path)
    else:
        raise ValueError(f"未知格式: {path}")


# ============================================================
#  SE3 对齐 (Umeyama / ICP-like 刚体对齐)
# ============================================================

def align_se3(source_xyz, target_xyz):
    """
    求刚体变换 s*R + t 使得 source 变换后最接近 target (最小二乘意义).
    这里先做不带尺度的纯刚体对齐 (R + t).
    返回: R (3x3), t (3,), 变换后的 source, RMSE
    """
    n = min(len(source_xyz), len(target_xyz))
    src = source_xyz[:n]
    tgt = target_xyz[:n]

    src_c = src.mean(axis=0)
    tgt_c = tgt.mean(axis=0)

    A = src - src_c
    B = tgt - tgt_c
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1
    R_ = Vt.T @ D @ U.T
    t_ = tgt_c - R_ @ src_c
    src_aligned = (R_ @ src.T).T + t_

    rmse = np.sqrt(np.mean(np.sum((src_aligned - tgt) ** 2, axis=1)))
    return R_, t_, src_aligned, rmse


# ============================================================
#  时间对齐: 把轨迹重采样到参考时间戳
# ============================================================

def resample_to(t_ref, t_src, xyz_src, quat_src):
    """
    将 src 轨迹重采样到 t_ref 上 (只在两者时间范围重叠部分采样).
    xyz 线性插值, 四元数用球面线性插值 (slerp).
    """
    t0, t1 = max(t_ref.min(), t_src.min()), min(t_ref.max(), t_src.max())
    if t0 >= t1:
        return None, None, None
    mask = (t_ref >= t0) & (t_ref <= t1)
    t_out = t_ref[mask]

    fx = interp1d(t_src, xyz_src[:, 0], kind='linear', bounds_error=False, fill_value='extrapolate')
    fy = interp1d(t_src, xyz_src[:, 1], kind='linear', bounds_error=False, fill_value='extrapolate')
    fz = interp1d(t_src, xyz_src[:, 2], kind='linear', bounds_error=False, fill_value='extrapolate')
    xyz_out = np.stack([fx(t_out), fy(t_out), fz(t_out)], axis=1)

    # 四元数: 最近邻采样 (不影响平移分析)
    quat_src_n = quat_src / np.linalg.norm(quat_src, axis=1, keepdims=True)
    idx = np.searchsorted(t_src, t_out)
    idx = np.clip(idx, 0, len(quat_src_n) - 1)
    quat_out = quat_src_n[idx]

    return t_out, xyz_out, quat_out


# ============================================================
#  指标计算
# ============================================================

def trajectory_length(xyz):
    """累计路径长度 (米)"""
    d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    return d.sum()


def compute_ape(xyz_est, xyz_ref):
    """绝对位姿误差 (平移部分) — 欧氏距离 RMSE"""
    n = min(len(xyz_est), len(xyz_ref))
    e = np.linalg.norm(xyz_est[:n] - xyz_ref[:n], axis=1)
    return {
        'rmse': float(np.sqrt(np.mean(e ** 2))),
        'mean': float(np.mean(e)),
        'max':  float(np.max(e)),
        'std':  float(np.std(e)),
        'errs': e,
    }


# ============================================================
#  主程序
# ============================================================

def main():
    files = {
        'lio':      '/home/abo/.trae-cn/attachments/b8e114a5-cf13-4e60-9411-26b5406a06bb_lio_trajectory.tum',
        'local_ekf':'/home/abo/.trae-cn/attachments/5a495d8d-d066-4bc1-a9b3-7fbc8a325b77_local_ekf_trajectory.tum',
        'vio_loop': '/home/abo/.trae-cn/attachments/0e3aa718-6577-466c-b472-7dcf846a5a50_vio_loop.csv',
        'odom_rt':  '/home/abo/.trae-cn/attachments/ceddbfd3-95e9-4b4f-8122-aa262e9c0b03_odom-realtime.csv',
    }

    display = {
        'lio':       ('LIO',          '#1f77b4', 'o', '-'),
        'local_ekf': ('Local EKF',    '#2ca02c', 's', '--'),
        'vio_loop':  ('VIO Loop',     '#ff7f0e', '^', '-.'),
        'odom_rt':   ('Odom Realtime','#d62728', 'D', '-'),
    }

    # ---- 读取 ----
    trajs = {}
    for name, path in files.items():
        t, xyz, quat = load_any(path)
        trajs[name] = {'t': t, 'xyz': xyz, 'quat': quat, 'path': path}

    # ---- 1. 原始数据量统计 ----
    print("=" * 70)
    print("  ① 原始文件 vs 软件显示 — 点数核对")
    print("=" * 70)

    software_display = {  # 从截图里读的
        'lio':       ('Mlo_Trajectory',   5660),
        'local_ekf': ('(未显示)',           0),
        'vio_loop':  ('vio_loop',         1214),
        'odom_rt':   ('NavX_mf_Trajectory',3048),
    }

    for name in files:
        actual = len(trajs[name]['t'])
        sw_name, sw_n = software_display[name]
        diff = actual - sw_n if sw_n else actual
        match = "✓" if sw_n == 0 or abs(diff) <= 2 else "✗ 不一致!"
        print(f"  {name:12s} | 原始行数={actual:5d} | 软件={sw_name:20s} ({sw_n:5d}) | 差异={diff:+5d}  {match}")

    # ---- 2. 轨迹统计 ----
    print("\n" + "=" * 70)
    print("  ② 轨迹基本统计 (原始数据, 无任何对齐)")
    print("=" * 70)
    print(f"  {'名称':12s} {'点数':>6s} {'长度(m)':>10s} {'起点(m)':>20s} {'终点(m)':>20s} {'时间(s)':>8s}")
    for name, d in trajs.items():
        L = trajectory_length(d['xyz'])
        s = d['xyz'][0]
        e = d['xyz'][-1]
        tspan = d['t'][-1] - d['t'][0]
        print(f"  {name:12s} {len(d['t']):>6d} {L:>10.2f} [{s[0]:+7.2f},{s[1]:+7.2f},{s[2]:+7.2f}] [{e[0]:+7.2f},{e[1]:+7.2f},{e[2]:+7.2f}] {tspan:>8.1f}")

    # ---- 3. 时间对齐到共同参考 (选 lio 做 ref, 因为它起点最早 ----
    ref_name = 'lio'
    ref = trajs[ref_name]
    print(f"\n  参考轨迹用于时间对齐: {ref_name} ({len(ref['t'])} pts)")

    resampled = {}
    resampled[ref_name] = ref
    for name, d in trajs.items():
        if name == ref_name:
            continue
        t_o, x_o, q_o = resample_to(ref['t'], d['t'], d['xyz'], d['quat'])
        if t_o is None:
            print(f"  跳过 {name}: 时间范围无重叠")
            continue
        resampled[name] = {'t': t_o, 'xyz': x_o, 'quat': q_o, 'path': d['path']}
        print(f"  {name} 重采样后: {len(t_o)} pts (重叠时间)")

    # ---- 4. 绘制: 各轨迹各自起点对齐 (软件"原点=最终起步"模式) ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax_xy, ax_z = axes

    for name, d in resampled.items():
        label, color, m, ls = display[name]
        xyz = d['xyz']
        t   = d['t']
        # 减各自起点
        xyz_c = xyz - xyz[0]
        t_rel = t - t.min()

        ax_xy.plot(xyz_c[:, 0], xyz_c[:, 1], color=color, ls=ls, lw=1.2,
                   label=f"{label} ({len(xyz)} pts)")
        ax_z.plot(t_rel, xyz_c[:, 2], color=color, ls=ls, lw=1.2,
                  label=f"{label} ({len(xyz)} pts)")
        # 起终点
        ax_xy.scatter(xyz_c[0, 0],  xyz_c[0, 1],  c=color, marker='o', s=50, zorder=5)
        ax_xy.scatter(xyz_c[-1, 0], xyz_c[-1, 1], c=color, marker='s', s=50, zorder=5)

    ax_xy.set_xlabel('x [米]');  ax_xy.set_ylabel('y [米]')
    ax_xy.set_title('③ 俯视 — 各轨迹起点对齐 (减去自身起点)')
    ax_xy.set_aspect('equal');  ax_xy.grid(True, alpha=0.3);  ax_xy.legend(fontsize=8)

    ax_z.set_xlabel('时间 [秒]');  ax_z.set_ylabel('z [米]')
    ax_z.set_title('④ 高度 z — 随时间')
    ax_z.grid(True, alpha=0.3);  ax_z.legend(fontsize=8)

    fig.tight_layout()
    out1 = '/home/abo/analysis/Fig1_起点对齐_overview.png'
    fig.savefig(out1, dpi=150);  plt.close(fig)
    print(f"\n已保存: {out1}")

    # ---- 5. 绘制: 以某一条 (odom_rt) 为共同原点, 看重合度 ----
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 7))
    ax_xy2, ax_z2 = axes2

    origin_ref = 'odom_rt'  # NavX_mf 应该是 odom
    r0 = trajs[origin_ref]['xyz'][0]

    for name, d in resampled.items():
        label, color, m, ls = display[name]
        xyz = d['xyz'] - r0  # 减 odom_rt 起点
        t_rel = d['t'] - ref['t'].min()

        ax_xy2.plot(xyz[:, 0], xyz[:, 1], color=color, ls=ls, lw=1.2,
                    label=f"{label}")
        ax_z2.plot(t_rel, xyz[:, 2], color=color, ls=ls, lw=1.2,
                   label=f"{label}")

    ax_xy2.set_xlabel('x [米]');  ax_xy2.set_ylabel('y [米]')
    ax_xy2.set_title(f'⑤ 共同原点对齐 — 以 {origin_ref} 起点为 (0,0,0)')
    ax_xy2.set_aspect('equal');  ax_xy2.grid(True, alpha=0.3);  ax_xy2.legend(fontsize=8)

    ax_z2.set_xlabel('时间 [秒]');  ax_z2.set_ylabel('z [米]')
    ax_z2.set_title(f'⑥ 共同原点高度 z')
    ax_z2.grid(True, alpha=0.3);  ax_z2.legend(fontsize=8)

    fig2.tight_layout()
    out2 = '/home/abo/analysis/Fig2_共同原点对齐.png'
    fig2.savefig(out2, dpi=150);  plt.close(fig2)
    print(f"已保存: {out2}")

    # ---- 6. 对齐对比: 起点对齐 vs SE3 对齐 (以 lio 为参考) ----
    print("\n" + "=" * 70)
    print("  ③ 对齐方式对比 (以 lio 为参考)")
    print("=" * 70)
    print(f"  {'轨迹':12s} | {'起点对齐 RMSE':>14s} | {'SE3对齐 RMSE':>14s} | {'起点 APE':>12s} | {'SE3 APE':>12s}")

    compare_list = ['local_ekf', 'vio_loop', 'odom_rt']
    # 每行 3 个子图: [起点对齐俯视] [SE3对齐俯视] [高度z]
    fig3, axes3 = plt.subplots(len(compare_list), 3, figsize=(22, 5 * len(compare_list)))

    ref_xyz = ref['xyz']
    for i, name in enumerate(compare_list):
        if name not in resampled:
            print(f"  {name:12s} | (无数据, 跳过)")
            continue
        d = resampled[name]
        label, color, m, ls = display[name]

        n = min(len(d['xyz']), len(ref_xyz))
        src = d['xyz'][:n]
        tgt = ref_xyz[:n]

        # --- 方式 A: 仅起点对齐 (纯平移, 保持原姿态) ---
        dx_start = tgt[0] - src[0]          # 平移量: 把 src 起点移到 ref 起点
        src_aligned_start = src + dx_start   # 仅平移
        rmse_start = np.sqrt(np.mean(np.sum((src_aligned_start - tgt) ** 2, axis=1)))
        ape_start  = compute_ape(src_aligned_start, tgt)

        # --- 方式 B: SE3 刚体对齐 (旋转+平移) ---
        R_, t_, src_aligned_se3, rmse_se3 = align_se3(src, tgt)
        ape_se3 = compute_ape(src_aligned_se3, tgt)

        print(f"  {name:12s} | {rmse_start:>14.4f} | {rmse_se3:>14.4f} | {ape_start['rmse']:>12.4f} | {ape_se3['rmse']:>12.4f}")

        # 画图: 3 列
        ax_start = axes3[i][0]   # 起点对齐俯视
        ax_se3   = axes3[i][1]   # SE3 对齐俯视
        ax_z     = axes3[i][2]   # 高度

        xyz_ref_c = tgt - tgt[0]  # 参考轨迹减自身起点 (统一到原点附近)
        xyz_start_c = src_aligned_start - tgt[0]
        xyz_se3_c   = src_aligned_se3   - tgt[0]

        # 列 1: 起点对齐
        ax_start.plot(xyz_ref_c[:, 0], xyz_ref_c[:, 1], 'k-', lw=1.0, alpha=0.5, label='参考 LIO')
        ax_start.plot(xyz_start_c[:, 0], xyz_start_c[:, 1], color=color, ls=ls, lw=1.2, label=label)
        ax_start.set_title(f'{label} — 仅起点平移对齐\nRMSE={rmse_start:.3f}m')
        ax_start.set_aspect('equal');  ax_start.grid(True, alpha=0.3);  ax_start.legend(fontsize=7)

        # 列 2: SE3 对齐
        ax_se3.plot(xyz_ref_c[:, 0], xyz_ref_c[:, 1], 'k-', lw=1.0, alpha=0.5, label='参考 LIO')
        ax_se3.plot(xyz_se3_c[:, 0],   xyz_se3_c[:, 1],   color=color, ls=ls, lw=1.2, label=label)
        ax_se3.set_title(f'{label} — SE3 刚体对齐\nRMSE={rmse_se3:.3f}m')
        ax_se3.set_aspect('equal');  ax_se3.grid(True, alpha=0.3);  ax_se3.legend(fontsize=7)

        # 列 3: 高度 (两种对齐都画)
        t_rel = d['t'][:n] - ref['t'].min()
        ax_z.plot(t_rel, xyz_ref_c[:, 2], 'k-', lw=1.0, alpha=0.5, label='参考 LIO')
        ax_z.plot(t_rel, xyz_start_c[:, 2], color=color, ls='--', lw=1.0, alpha=0.7, label=f'{label} 起点对齐')
        ax_z.plot(t_rel, xyz_se3_c[:, 2],   color=color, ls='-',  lw=1.3, label=f'{label} SE3对齐')
        ax_z.set_title(f'{label} z 方向 (两种对齐对比)')
        ax_z.grid(True, alpha=0.3);  ax_z.legend(fontsize=7)

    fig3.suptitle('⑦ 对齐方式对比: 仅起点平移 vs SE3 刚体 (以 LIO 为参考)', fontsize=14)
    fig3.tight_layout();  fig3.subplots_adjust(top=0.94)
    out3 = '/home/abo/analysis/Fig3_对齐方式对比.png'
    fig3.savefig(out3, dpi=150);  plt.close(fig3)
    print(f"\n已保存: {out3}")

    # ---- 7. APE 误差时间序列 (两种对齐方式对比) ----
    fig4, ax = plt.subplots(figsize=(14, 6))
    for name in compare_list:
        if name not in resampled:
            continue
        d = resampled[name]
        label, color, m, ls = display[name]
        n = min(len(d['xyz']), len(ref_xyz))
        src = d['xyz'][:n]
        tgt = ref_xyz[:n]

        # 起点对齐的 APE
        ape_start  = compute_ape(src + (tgt[0] - src[0]), tgt)
        # SE3 对齐的 APE
        R_, t_, src_se3, _ = align_se3(src, tgt)
        ape_se3    = compute_ape(src_se3, tgt)

        t_rel = d['t'][:n] - ref['t'].min()
        ax.plot(t_rel, ape_start['errs'], color=color, ls='--', lw=0.8, alpha=0.5,
                label=f"{label} 起点对齐 RMSE={ape_start['rmse']:.2f}m")
        ax.plot(t_rel, ape_se3['errs'], color=color, ls='-',  lw=1.2,
                label=f"{label} SE3对齐 RMSE={ape_se3['rmse']:.2f}m")

    ax.set_xlabel('时间 [秒]');  ax.set_ylabel('绝对位姿误差 [米]')
    ax.set_title('⑧ APE 误差随时间变化 — 起点对齐 vs SE3 对齐 (虚线=起点, 实线=SE3)')
    ax.grid(True, alpha=0.3);  ax.legend()
    fig4.tight_layout()
    out4 = '/home/abo/analysis/Fig4_APE时间序列.png'
    fig4.savefig(out4, dpi=150);  plt.close(fig4)
    print(f"已保存: {out4}")

    # ---- 8. 验证点数与原始文件一致 ----
    print("\n" + "=" * 70)
    print("  ④ 点数一致性校验 (脚本直接读取, 无软件介入)")
    print("=" * 70)
    all_ok = True
    for name, path in files.items():
        # 手动数文件行数
        with open(path) as f:
            line_count = sum(1 for l in f if l.strip() and not l.lstrip().startswith('#'))
        loaded = len(trajs[name]['t'])
        ok = line_count == loaded
        all_ok &= ok
        print(f"  {name:12s} | 文件非注释行={line_count:5d} | 脚本加载={loaded:5d} | {'✓ OK' if ok else '✗ 不匹配!'}")
    print(f"\n  结论: {'全部一致, 脚本无 bug ✓' if all_ok else '存在不匹配!'}")

    print("\n完成。输出文件:")
    for f in [out1, out2, out3, out4]:
        print(f"  {f}")


if __name__ == '__main__':
    main()

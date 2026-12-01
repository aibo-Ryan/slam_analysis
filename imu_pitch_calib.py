#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
imu_pitch_calib.py —— IMU 姿态(pitch)校正标定: 读 imu_pitch_stat.csv,统计 + 画图。

数据来自 wuba_slam 的 node_imu_pitch_stat.cc:
    imu_pitch_stat.csv   timestamp,pitch_rad,…   (逐帧时序)
    imu_pitch_stat.json  同目录,含当前生效的门控窗口(可选,有就自动读)

本模块只算不画窗口,和 eval_map.py 一样的用法:

    res  = imu_pitch_calib.analyze("…/imu_pitch_stat.csv")
    figs = imu_pitch_calib.make_figures(res)     # [(名字, matplotlib Figure), ...]
    imu_pitch_calib.save_figures(figs, res.out_prefix)

统计口径和 C++ 端保持一致(分位数线性插值、stddev 除以 N)。

命令行: ./imu_pitch_calib.py <csv> [--png]
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import numpy as np

REC_WINDOWS = {
    "p1/p99": (1, 99),
    "p5/p95": (5, 95),
    "p0.5/p99.5": (0.5, 99.5),
    "min/max": (None, None),
}

# 中文字体设置直接复用 eval_map 的,避免两处配置打架
try:
    from eval_map import setup_cn_font
except Exception:                                    # 单独拿出去用也不至于挂掉
    def setup_cn_font():
        import matplotlib
        from matplotlib import font_manager as fm
        try:
            fm.fontManager.addfont(
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        except Exception:
            pass
        matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "sans-serif"]
        matplotlib.rcParams["axes.unicode_minus"] = False


# ────────────────────────── 读数据 ──────────────────────────

def load_csv(path):
    """读 imu_pitch_stat.csv,返回 (t[秒], pitch_rad)。

    只认 timestamp / pitch_rad 两列，忽略其余冗余列。
    """
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        raise IOError("找不到 csv: %s" % path)

    with open(path, "r") as f:
        head = f.readline().strip()
    has_header = "timestamp" in head.lower() or "pitch" in head.lower()

    data = np.loadtxt(path, delimiter=",", skiprows=1 if has_header else 0, ndmin=2)
    if data.size == 0:
        raise ValueError("csv 是空的: %s" % path)
    if data.shape[1] < 2:
        raise ValueError("csv 至少要有 timestamp,pitch_rad 两列,实际 %d 列"
                         % data.shape[1])

    t = data[:, 0].astype(float)
    pitch = data[:, 1].astype(float)

    ok = np.isfinite(t) & np.isfinite(pitch)
    if not ok.all():
        t, pitch = t[ok], pitch[ok]
    if len(t) < 2:
        raise ValueError("有效样本太少: %d 行" % len(t))
    return t, pitch


def load_sibling_json(csv_path):
    """同目录的 imu_pitch_stat.json,拿当前生效窗口。没有就返回 {}。"""
    p = os.path.join(os.path.dirname(os.path.abspath(os.path.expanduser(csv_path))),
                     "imu_pitch_stat.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return {}


# ────────────────────────── 统计 ──────────────────────────

def _pct(sorted_x, q):
    """和 C++ Percentile() 一致: 已排序序列上线性插值,q 取 [0,1]。"""
    return float(np.interp(q * (len(sorted_x) - 1),
                           np.arange(len(sorted_x)), sorted_x))


@dataclass
class PitchResult:
    csv: str = ""
    t: np.ndarray = field(default_factory=lambda: np.empty(0))     # 相对秒
    pitch: np.ndarray = field(default_factory=lambda: np.empty(0))  # rad
    t0: float = 0.0                 # 原始首帧绝对时间戳
    n: int = 0
    duration: float = 0.0
    rate: float = 0.0
    mean: float = 0.0
    median: float = 0.0
    stddev: float = 0.0
    vmin: float = 0.0
    vmax: float = 0.0
    p: dict = field(default_factory=dict)      # {0.5:…, 1:…, 5:…, 50:…, 95:…, 99:…, 99.5:…}
    cur_down: float = None                     # 当前生效窗口(rad),没有就是 None
    cur_up: float = None
    cur_src: str = ""                          # 窗口来自 json 还是手填
    in_window_ratio: float = None
    gait_hz: float = None                      # 主频(步态周期),算不出就是 None
    clipped: str = ""                          # 裁剪说明
    warn: list = field(default_factory=list)
    rec_mode: str = "p1/p99"                  # 建议窗口的统计口径

    # ---- 供 UI / 落盘用的派生量 ----
    @property
    def out_prefix(self):
        d = os.path.dirname(os.path.abspath(self.csv))
        return os.path.join(d, "imu_pitch_")

    @property
    def bias(self):
        """建议的安装 pitch 偏置校正量(rad): 用中位数,比均值抗步态尖峰。"""
        return self.median

    @property
    def rec_down(self):
        q, _ = REC_WINDOWS[self.rec_mode]
        return self.vmin if q is None else self.p[q]

    @property
    def rec_up(self):
        _, q = REC_WINDOWS[self.rec_mode]
        return self.vmax if q is None else self.p[q]

    def summary(self):
        L = ["================ IMU 行走 pitch 统计 ================",
             "  csv              : %s" % self.csv,
             "  样本 / 时长 / 频率: %d 帧 / %.1f s / %.1f Hz"
             % (self.n, self.duration, self.rate)]
        if self.clipped:
            L.append("  裁剪             : %s" % self.clipped)
        L += ["  ---- pitch (rad) ----",
              "  mean / median    : %+.5f / %+.5f" % (self.mean, self.median),
              "  stddev           : %.5f" % self.stddev,
              "  min / max        : %+.5f / %+.5f" % (self.vmin, self.vmax),
              "  p0.5 / p1 / p5   : %+.5f / %+.5f / %+.5f"
              % (self.p[0.5], self.p[1], self.p[5]),
              "  p95 / p99 / p99.5: %+.5f / %+.5f / %+.5f"
              % (self.p[95], self.p[99], self.p[99.5])]
        if self.gait_hz:
            L.append("  步态主频         : %.2f Hz (周期 %.3f s)"
                     % (self.gait_hz, 1.0 / self.gait_hz))
        L.append("  ---- 标定结论 ----")
        L.append("  安装 pitch 偏置  : %+.5f rad (取中位数)" % self.bias)
        if self.cur_down is not None:
            L.append("  当前窗口         : (%+.5f, %+.5f) rad  [%s]"
                     % (self.cur_down, self.cur_up, self.cur_src))
            L.append("  落在当前窗口内   : %.2f %%" % (self.in_window_ratio * 100.0))
        elif self.cur_src == "已关闭":
            L.append("  当前窗口         : 已关闭")
        L.append("  建议窗口 (%s): imu_suppresses_pitch_down_thre = %+.5f"
                 % (self.rec_mode, self.rec_down))
        L.append("                     imu_suppresses_pitch_up_thre   = %+.5f" % self.rec_up)
        for w in self.warn:
            L.append("  [!] %s" % w)
        L.append("=====================================================")
        return "\n".join(L)


def _gait_freq(t, pitch, rate):
    """去均值后找主频,用来看步态周期。数据太短或谱太平就返回 None。"""
    n = len(pitch)
    if n < 256 or rate <= 0:
        return None
    x = pitch - pitch.mean()
    x = x * np.hanning(n)
    spec = np.abs(np.fft.rfft(x))
    freq = np.fft.rfftfreq(n, d=1.0 / rate)
    # 只在 0.3~5 Hz 找: 低于此是漂移/坡度,高于此是振动噪声
    band = (freq > 0.3) & (freq < 5.0)
    if not band.any():
        return None
    sub = spec[band]
    if sub.max() <= 3.0 * np.median(sub):     # 没有明显峰,说明不是周期步态
        return None
    return float(freq[band][int(np.argmax(sub))])


def analyze(csv, cur_down=None, cur_up=None, t_start=0.0, t_end=0.0,
            log=print, rec_mode="p1/p99", ignore_current=False):
    """读 csv → 统计。cur_down/cur_up 不给就去同目录 json 里找。

    t_start / t_end 是相对首帧的秒数,用来切掉起步前和收尾后的静止段;
    t_end <= 0 表示一直到末尾。
    """
    csv = os.path.expanduser(csv)
    if rec_mode not in REC_WINDOWS:
        raise ValueError("不支持的建议窗口: %s" % rec_mode)
    t_abs, pitch = load_csv(csv)
    t0 = float(t_abs[0])
    t = t_abs - t0

    res = PitchResult(csv=csv, rec_mode=rec_mode)

    # ---- 时间裁剪 ----
    lo = float(t_start) if t_start and t_start > 0 else 0.0
    hi = float(t_end) if t_end and t_end > 0 else float(t[-1])
    if lo > 0.0 or hi < t[-1]:
        m = (t >= lo) & (t <= hi)
        if m.sum() < 10:
            raise ValueError("裁剪后只剩 %d 帧,范围选错了" % int(m.sum()))
        res.clipped = "取 %.1f ~ %.1f s,%d → %d 帧" % (lo, hi, len(t), int(m.sum()))
        log("裁剪: %s" % res.clipped)
        t, pitch = t[m], pitch[m]

    res.t, res.pitch, res.t0 = t, pitch, t0
    res.n = len(pitch)
    res.duration = float(t[-1] - t[0])
    res.rate = (res.n - 1) / res.duration if res.duration > 1e-6 else 0.0

    res.mean = float(pitch.mean())
    res.stddev = float(pitch.std())            # ddof=0,和 C++ 一致
    res.vmin, res.vmax = float(pitch.min()), float(pitch.max())

    sp = np.sort(pitch)
    res.p = {q: _pct(sp, q / 100.0) for q in (0.5, 1, 5, 50, 95, 99, 99.5)}
    res.median = res.p[50]

    # ---- 当前生效窗口 ----
    if ignore_current:
        cur_down = cur_up = None
        res.cur_src = "已关闭"
        log("当前窗口已关闭，不读取 json 或手动阈值")
    elif cur_down is None or cur_up is None:
        j = load_sibling_json(csv)
        if "current_pitch_down_thre" in j and "current_pitch_up_thre" in j:
            cur_down = float(j["current_pitch_down_thre"])
            cur_up = float(j["current_pitch_up_thre"])
            res.cur_src = "imu_pitch_stat.json"
            if j.get("use_imu_suppresses_z_drift") is False:
                res.warn.append("config 里 use_imu_suppresses_z_drift = false,"
                                "窗口实际没生效")
            log("当前窗口取自同目录 imu_pitch_stat.json")
    else:
        res.cur_src = "手动填写"

    if not ignore_current and cur_down is not None and cur_up is not None:
        res.cur_down, res.cur_up = float(cur_down), float(cur_up)
        res.in_window_ratio = float(
            ((pitch > res.cur_down) & (pitch < res.cur_up)).mean())
        if res.in_window_ratio < 0.90:
            res.warn.append("只有 %.1f%% 的样本落在当前窗口内,平地行走会被误判成上下坡"
                            % (res.in_window_ratio * 100.0))

    res.gait_hz = _gait_freq(t, pitch, res.rate)

    # ---- 质量检查 ----
    if res.n < 3000:
        res.warn.append("样本 %d 帧,少于节点默认的 min_sample_num=3000,统计不稳" % res.n)
    if abs(res.median) > np.pi / 60.0:
        res.warn.append("pitch 中位数 %+.5f rad 偏离 0 较多,IMU 装歪或外参 pitch 没标准"
                        % res.median)
    dt = np.diff(t)
    if len(dt) and dt.max() > 10.0 / max(res.rate, 1.0):
        res.warn.append("时间戳有 %.3f s 的跳变,数据可能丢帧" % dt.max())

    log(res.summary())
    return res


# ────────────────────────── 画图 ──────────────────────────

def _headroom(ax, frac=0.35):
    """把 y 上限抬一截,给右上角图例腾地方。"""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * frac)


def make_figures(res):
    """返回 [(标题, Figure), ...]。裸 Figure,既能 savefig 也能塞进 FigureCanvas。"""
    setup_cn_font()
    from matplotlib.figure import Figure

    t, pr = res.t, res.pitch

    def mark_levels(a, horiz=True):
        """把选中的建议上下限、中位数、当前窗口画成参考线。"""
        line = a.axhline if horiz else a.axvline
        line(res.median, color='tab:blue', lw=1.4,
             label='中位数 %+.5f rad' % res.median)
        line(res.rec_down, color='tab:green', ls='--', lw=1.2,
             label='%s 下限 %+.5f rad' % (res.rec_mode, res.rec_down))
        line(res.rec_up, color='tab:green', ls='--', lw=1.2,
             label='%s 上限 %+.5f rad' % (res.rec_mode, res.rec_up))
        if res.cur_down is not None:
            line(res.cur_down, color='crimson', ls=':', lw=1.6,
                 label='当前窗口下限 %+.5f rad' % res.cur_down)
            line(res.cur_up, color='crimson', ls=':', lw=1.6,
                 label='当前窗口上限 %+.5f rad' % res.cur_up)

    # ---- 图 1: 时序 ----
    fig1 = Figure(figsize=(13, 8), tight_layout=True)
    ax = fig1.subplots(2, 1, sharex=True)

    a = ax[0]
    a.plot(t, pr, '-', color='0.35', lw=0.7, zorder=2)
    if res.cur_down is not None:
        out = (pr <= res.cur_down) | (pr >= res.cur_up)
        if out.any():
            a.plot(t[out], pr[out], '.', color='crimson', ms=2.5, zorder=3,
                   label='落在当前窗口外 %.2f%%' % ((1 - res.in_window_ratio) * 100.0))
        a.axhspan(res.cur_down, res.cur_up, color='crimson', alpha=0.07, zorder=1)
    a.axhspan(res.rec_down, res.rec_up, color='tab:green', alpha=0.10, zorder=1,
              label='建议窗口 %s' % res.rec_mode)
    mark_levels(a)
    a.set_ylabel('pitch [rad]')
    a.grid(alpha=.3)
    _headroom(a)                    # 图例条目多,给它腾出地方,别压在数据上
    a.legend(loc='upper right', fontsize=8, ncol=2, framealpha=0.9)
    a.set_title('pitch 时序  |  %d 帧 / %.1f s / %.1f Hz%s'
                % (res.n, res.duration, res.rate,
                   ('  |  步态 %.2f Hz' % res.gait_hz) if res.gait_hz else ''))

    # 下半张: 滑动均值 / 滑动标准差,看有没有慢漂移(地面坡度或零偏走了)
    b = ax[1]
    win = max(int(res.rate * 2.0), 5)          # 2 秒窗
    if res.n > win * 3:
        k = np.ones(win) / win
        mu = np.convolve(pr, k, mode='valid')
        sd = np.sqrt(np.maximum(np.convolve(pr ** 2, k, mode='valid') - mu ** 2, 0.0))
        tw = t[win - 1:]
        b.plot(tw, mu, '-', color='tab:blue', lw=1.2, label='滑动均值 (%.1fs 窗)' % (win / max(res.rate, 1)))
        b.fill_between(tw, mu - sd, mu + sd, color='tab:blue', alpha=0.18, label='±1σ')
        b.plot(tw, sd, '-', color='tab:orange', lw=1.0, label='滑动标准差')
        b.axhline(res.median, color='0.4', ls='--', lw=1.0)
        _headroom(b, 0.25)
        b.legend(loc='upper right', fontsize=8, ncol=2, framealpha=0.9)
    else:
        b.text(0.5, 0.5, '样本不足,画不了滑动统计', ha='center', va='center',
               transform=b.transAxes)
    b.set_xlabel('时间 [秒,相对首帧]')
    b.set_ylabel('pitch [rad]')
    b.grid(alpha=.3)
    b.set_title('慢变趋势: 均值漂移说明有坡度或零偏,标准差说明步态抖动幅度')

    # ---- 图 2: 分布 ----
    fig2 = Figure(figsize=(13, 8), tight_layout=True)
    cx = fig2.subplots(2, 1)

    c = cx[0]
    nb = int(np.clip(np.sqrt(res.n) * 1.5, 40, 300))
    c.hist(pr, bins=nb, color='0.6', edgecolor='none')
    if res.cur_down is not None:
        c.axvspan(res.cur_down, res.cur_up, color='crimson', alpha=0.07)
    c.axvspan(res.rec_down, res.rec_up, color='tab:green', alpha=0.10)
    mark_levels(c, horiz=False)
    c.set_xlabel('pitch [rad]')
    c.set_ylabel('样本数')
    c.grid(alpha=.3)
    _headroom(c, 0.28)
    c.legend(loc='upper right', fontsize=8, framealpha=0.9)
    c.set_title('pitch 直方图  |  mean %+.5f rad  median %+.5f rad  σ %.5f rad'
                % (res.mean, res.median, res.stddev))

    # 累积分布: 定阈值时最直观 —— 横着看某个阈值切掉多少样本
    e = cx[1]
    sp = np.sort(pr)
    cdf = np.arange(1, res.n + 1) / res.n * 100.0
    e.plot(sp, cdf, '-', color='tab:purple', lw=1.4)
    lo_q, hi_q = REC_WINDOWS[res.rec_mode]
    marks = ((0 if lo_q is None else lo_q, res.rec_down,
              'min' if lo_q is None else 'p%g' % lo_q, 'tab:green'),
             (100 if hi_q is None else hi_q, res.rec_up,
              'max' if hi_q is None else 'p%g' % hi_q, 'tab:green'),
             (50, res.median, 'p50', 'tab:blue'))
    for q, value, label, col in marks:
        e.plot(value, q, 'o', color=col, ms=6)
        e.annotate('%s %+.5f rad' % (label, value), (value, q),
                   textcoords='offset points', xytext=(6, -4), fontsize=9, color=col)
    if res.cur_down is not None:
        for v in (res.cur_down, res.cur_up):
            e.axvline(v, color='crimson', ls=':', lw=1.6)
        e.set_xlabel('pitch [rad]  (红点线 = 当前窗口)')
    else:
        e.set_xlabel('pitch [rad]')
    e.set_ylabel('累积占比 [%]')
    e.set_ylim(0, 100)
    e.grid(alpha=.3)
    e.set_title('累积分布')

    # ---- 图 3: 步态 / 频谱 ----
    fig3 = Figure(figsize=(13, 8), tight_layout=True)
    gx = fig3.subplots(2, 1)

    g = gx[0]
    x = pr - pr.mean()
    if res.n >= 256 and res.rate > 0:
        spec = np.abs(np.fft.rfft(x * np.hanning(res.n))) / res.n
        freq = np.fft.rfftfreq(res.n, d=1.0 / res.rate)
        g.semilogy(freq[1:], np.maximum(spec[1:], 1e-12), '-',
                   color='tab:orange', lw=0.9)
        if res.gait_hz:
            # 竖线画细一点、压在曲线下面,不然正好把峰给盖住
            g.axvline(res.gait_hz, color='crimson', ls='--', lw=1.0, alpha=0.6, zorder=1)
            k = int(np.argmin(np.abs(freq - res.gait_hz)))
            g.plot(freq[k], spec[k], 'v', color='crimson', ms=8, zorder=5,
                   label='主频 %.2f Hz (周期 %.3f s)' % (res.gait_hz, 1.0 / res.gait_hz))
            g.legend(loc='upper right', fontsize=9, framealpha=0.9)
        g.set_xlim(0, min(res.rate / 2.0, 20.0))
        g.set_xlabel('频率 [Hz]')
        g.set_ylabel('幅度 [rad]')
        g.grid(alpha=.3, which='both')
        g.set_title('pitch频谱')
    else:
        g.text(0.5, 0.5, '样本不足,画不了频谱', ha='center', va='center',
               transform=g.transAxes)

    # 放大一段原始波形,直接看步态周期的形状和单侧长尾
    h = gx[1]
    span = 10.0 if res.duration > 12.0 else res.duration
    mid = t[0] + (res.duration - span) / 2.0
    m = (t >= mid) & (t <= mid + span)
    h.plot(t[m], pr[m], '-', color='0.3', lw=1.0)
    h.plot(t[m], pr[m], '.', color='tab:blue', ms=2)
    h.axhline(res.median, color='tab:blue', lw=1.2, label='中位数')
    h.axhline(res.rec_down, color='tab:green', ls='--', lw=1.0,
              label=res.rec_mode)
    h.axhline(res.rec_up, color='tab:green', ls='--', lw=1.0)
    if res.cur_down is not None:
        h.axhline(res.cur_down, color='crimson', ls=':', lw=1.4, label='当前窗口')
        h.axhline(res.cur_up, color='crimson', ls=':', lw=1.4)
    h.set_xlabel('时间 [秒]')
    h.set_ylabel('pitch [rad]')
    h.grid(alpha=.3)
    _headroom(h, 0.3)
    h.legend(loc='upper right', fontsize=8, ncol=2, framealpha=0.9)
    h.set_title('中间 %.0f 秒波形放大: 看步态周期形状和是否单侧长尾' % span)

    return [("1. 时序 / 趋势", fig1), ("2. 分布 / CDF", fig2), ("3. 步态 / 频谱", fig3)]


def save_figures(figs, out_prefix, dpi=130):
    """存成 <out_prefix>series.png / dist.png / gait.png,返回路径列表。"""
    paths = []
    for (_, fig), name in zip(figs, ("series.png", "dist.png", "gait.png")):
        p = out_prefix + name
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    return paths


def run(csv, cur_down=None, cur_up=None, t_start=0.0, t_end=0.0,
        log=print, rec_mode="p1/p99", ignore_current=False):
    return analyze(csv, cur_down=cur_down, cur_up=cur_up,
                   t_start=t_start, t_end=t_end, rec_mode=rec_mode,
                   ignore_current=ignore_current, log=log)


# ────────────────────────── 命令行 ──────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description="IMU 姿态(pitch)校正标定: 读 csv,统计并画图")
    ap.add_argument("csv", help="imu_pitch_stat.csv 路径")
    ap.add_argument("--down", type=float, default=None, help="当前窗口下限(rad),缺省读同目录 json")
    ap.add_argument("--up", type=float, default=None, help="当前窗口上限(rad)")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒(相对首帧)")
    ap.add_argument("--end", type=float, default=0.0, help="结束秒,<=0 到末尾")
    ap.add_argument("--window", choices=tuple(REC_WINDOWS), default="p1/p99",
                    help="建议上下限的统计口径")
    ap.add_argument("--ignore-current", action="store_true",
                    help="关闭当前窗口，不读取 json 或手动阈值")
    ap.add_argument("--png", action="store_true", help="把图存到 csv 同目录")
    a = ap.parse_args(argv)

    res = analyze(a.csv, cur_down=a.down, cur_up=a.up, t_start=a.start,
                  t_end=a.end, rec_mode=a.window,
                  ignore_current=a.ignore_current)
    figs = make_figures(res)
    if a.png:
        for p in save_figures(figs, res.out_prefix):
            print("图已存: %s" % p)
    else:
        from eval_map import show_window       # 裸 Figure,得自己挂到 Qt 窗口上
        show_window(figs, title="imu_pitch_calib: %s" % os.path.basename(a.csv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

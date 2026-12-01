#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis_ui.py —— SLAM 分析工具箱,三个功能合到一个窗口,全程鼠标操作。

    页签 1  Bag 工具      —— 复用 bag_tool.BagTool(含点云投影、LiDAR叠画验证)
    页签 2  退化检测      —— 复用 degeneracy_gui.DegeneracyGui
    页签 3  地图评测      —— MapEvalTab(单次评测 / 多次对比),调 eval_map 模块
    页签 4  IMU 姿态标定  —— 本文件的 ImuPitchPanel,调 imu_pitch_calib 模块
    页签 5  PCD 点云      —— pcd_view.PcdPanel: 单个 / 文件夹拼接,可选激光里程计轨迹
    页签 6  LiDAR↔LiDAR   —— lidar2lidar_calib.Lidar2LidarPanel,手动叠画或 C++ 自动标定
    页签 7  相机内参标定  —— intrinsic_calib.IntrinsicsPanel(棋盘 / AprilGrid)
    页签 8  LiDAR-相机标定 —— fast_calib_panel.FastCalibPanel(FAST-Calib 圆孔靶标)
    页签 9  环视相机标定  —— 环视 bag 抽帧、估计并导出四相机外参
    页签 10 传感器 TF   —— 汇总平台各传感器外参、显示空间关系和有向矩阵
    页签 11 环视/雷视验证 —— 地面棋盘一致性与圆孔板投影验证
    页签 12 联合标定工作台 —— 集中输入、原始空间/时间/IMU求解、验证与交付

路径一律用「浏览…」按钮选,选过的会记住(QSettings),下次打开自动填上。
评测图直接嵌在界面里,带缩放/平移工具栏,不再另外弹窗。

运行: ./analysis_ui.sh   (薄壳,负责挑带 evo/rosbag 的 python 环境)
"""

import os
import sys
import traceback

from PyQt5.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QRadioButton,
    QSizePolicy, QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavToolbar

import eval_map
import imu_pitch_calib

HERE = os.path.dirname(os.path.abspath(__file__))
ORG, APP = "wuba", "analysis_ui"


# ────────────────────────── 评测后台线程 ──────────────────────────

class EvalThread(QThread):
    """在后台跑 eval_map.run,避免 flatc/evo 卡住界面。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)

    def __init__(self, traj, gt, rot, est_label="", gt_label=""):
        super().__init__()
        self.traj, self.gt, self.rot = traj, gt, rot
        self.est_label, self.gt_label = est_label, gt_label

    def run(self):
        try:
            res = eval_map.run(
                self.traj, self.gt, rot=self.rot,
                est_label=self.est_label, gt_label=self.gt_label,
                log=lambda s: self.sig_log.emit(str(s)))
            self.sig_done.emit(res)
        except Exception as ex:
            self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


# ────────────────────────── 页签 3: 地图评测 ──────────────────────────

class EvalMapPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.res = None
        self.figs = []
        self._build_ui()
        self._restore()

    # ---------- UI ----------
    def _build_ui(self):
        root = QVBoxLayout(self)

        # ---- 输入区 ----
        box = QGroupBox("输入")
        g = QGridLayout(box)

        g.addWidget(QLabel("估计轨迹:"), 0, 0)
        self.ed_traj = QLineEdit()
        self.ed_traj.setPlaceholderText("点右边按钮选:地图目录,或轨迹文件(traj / TUM / KITTI / VINS csv,自动识别)")
        g.addWidget(self.ed_traj, 0, 1)
        b_dir = QPushButton("选地图目录…")
        b_dir.clicked.connect(self._pick_traj_dir)
        b_file = QPushButton("选轨迹文件…")
        b_file.clicked.connect(self._pick_traj_file)
        g.addWidget(b_dir, 0, 2)
        g.addWidget(b_file, 0, 3)

        g.addWidget(QLabel("真值 GT（可选）:"), 1, 0)
        self.ed_gt = QLineEdit()
        self.ed_gt.setPlaceholderText("可留空，仅画估计轨迹；TUM / KITTI / VINS csv 均可（逗号、纳秒时间戳会自动处理）")
        g.addWidget(self.ed_gt, 1, 1)
        b_gt = QPushButton("选 GT 文件…")
        b_gt.clicked.connect(self._pick_gt)
        g.addWidget(b_gt, 1, 2)
        b_clear_gt = QPushButton("清空 GT")
        b_clear_gt.clicked.connect(self.ed_gt.clear)
        g.addWidget(b_clear_gt, 1, 3)
        g.addWidget(QLabel("图例名:"), 2, 0)
        leg = QHBoxLayout()
        self.ed_est_label = QLineEdit()
        self.ed_est_label.setPlaceholderText("估计（默认 估计 est）")
        self.ed_est_label.setToolTip("图例显示名，不改文件；留空用默认")
        self.ed_gt_label = QLineEdit()
        self.ed_gt_label.setPlaceholderText("GT（默认 真值 GT）")
        self.ed_gt_label.setToolTip("图例显示名，不改文件；留空用默认")
        leg.addWidget(QLabel("估计"))
        leg.addWidget(self.ed_est_label, 1)
        leg.addWidget(QLabel("GT"))
        leg.addWidget(self.ed_gt_label, 1)
        g.addLayout(leg, 2, 1, 1, 3)
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        # ---- 参数 + 运行 ----
        row = QHBoxLayout()
        rbox = QGroupBox("对齐方式")
        rl = QHBoxLayout(rbox)
        self.rb_auto = QRadioButton("自动判断")
        self.rb_auto.setToolTip("固定首帧。纯偏航且靠近 0°/90° 就吸附; 否则用实测三维外参(ORB 相机系不要强行 Rz90)")
        self.rb_90 = QRadioButton("强制 Rz(90)")
        self.rb_90.setToolTip("固定首帧。wuba_slam 的 IMU 系轨迹")
        self.rb_no = QRadioButton("强制不旋转")
        self.rb_no.setToolTip("固定首帧。ultrafusion 这类已经在 GT 系里的轨迹")
        self.rb_start = QRadioButton("起点对齐")
        self.rb_start.setToolTip("固定首帧。仅平移(无旋转), 把各轨迹起点移到共同原点; 多次对比无 GT 时也可选用")
        self.rb_evo = QRadioButton("evo Umeyama")
        self.rb_evo.setToolTip("evo ape -a: Umeyama 刚体对齐到 GT 再算 APE,论文常用的全局精度")
        self.rb_auto.setChecked(True)
        self.grp = QButtonGroup(self)
        for i, rb in enumerate((self.rb_auto, self.rb_90, self.rb_no, self.rb_start, self.rb_evo)):
            self.grp.addButton(rb, i)
            rl.addWidget(rb)
        row.addWidget(rbox, 1)

        self.b_run = QPushButton("▶  开始评测 / 绘图")
        self.b_run.setMinimumHeight(46)
        self.b_run.setMinimumWidth(150)
        f = QFont(); f.setPointSize(11); f.setBold(True)
        self.b_run.setFont(f)
        self.b_run.clicked.connect(self.start)
        row.addWidget(self.b_run)

        self.b_save = QPushButton("保存图片")
        self.b_save.setMinimumHeight(46)
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self.save_png)
        row.addWidget(self.b_save)

        self.b_open = QPushButton("打开所在目录")
        self.b_open.setMinimumHeight(46)
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self.open_dir)
        row.addWidget(self.b_open)
        root.addLayout(row)

        # ---- 关键指标一行大字 ----
        self.lbl_stat = QLabel("——")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")
        sf = QFont(); sf.setPointSize(12); sf.setBold(True)
        self.lbl_stat.setFont(sf)
        root.addWidget(self.lbl_stat)

        # ---- 结果区: 左日志 / 右图 ----
        sp = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setLineWrapMode(QTextEdit.NoWrap)
        self.console.setFont(QFont("Monospace", 9))
        self.console.setMinimumWidth(360)
        sp.addWidget(self.console)

        self.plots = QTabWidget()
        self.plots.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.addWidget(self.plots)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([420, 1200])
        root.addWidget(sp, 1)

    # ---------- 选路径 ----------
    def _last_dir(self, key):
        d = self.st.value(key, "")
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _pick_traj_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择地图目录", self._last_dir("dir/traj"))
        if d:
            self.ed_traj.setText(d)
            self.st.setValue("dir/traj", d)

    def _pick_traj_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择轨迹文件", self._last_dir("dir/traj"),
            "轨迹 (traj trajectory.tum poses.txt *.tum *.txt *.kitti *.csv);;所有文件 (*)")
        if f:
            self.ed_traj.setText(f)
            self.st.setValue("dir/traj", os.path.dirname(f))

    def _pick_gt(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择 GT 文件", self._last_dir("dir/gt"),
            "轨迹 (*.txt *.tum *.csv);;所有文件 (*)")
        if f:
            self.ed_gt.setText(f)
            self.st.setValue("dir/gt", os.path.dirname(f))

    # ---------- 记住上次 ----------
    def _restore(self):
        self.ed_traj.setText(self.st.value("last/traj", ""))
        self.ed_gt.setText(self.st.value("last/gt", ""))
        self.ed_est_label.setText(self.st.value("last/est_label", ""))
        self.ed_gt_label.setText(self.st.value("last/gt_label", ""))
        rot = self.st.value("last/rot", "auto")
        {"auto": self.rb_auto, "rot90": self.rb_90, "none": self.rb_no,
         "start": self.rb_start, "evo": self.rb_evo}.get(rot, self.rb_auto).setChecked(True)

    def _rot(self):
        if self.rb_evo.isChecked():
            return "evo"
        if self.rb_start.isChecked():
            return "start"
        return "rot90" if self.rb_90.isChecked() else "none" if self.rb_no.isChecked() else "auto"

    # ---------- 跑 ----------
    def start(self):
        traj, gt = self.ed_traj.text().strip(), self.ed_gt.text().strip()
        if not traj or not os.path.exists(os.path.expanduser(traj)):
            return self._warn("请先选择估计轨迹(地图目录或轨迹文件)")
        if gt and not os.path.isfile(os.path.expanduser(gt)):
            return self._warn("GT 文件不存在；如只需画轨迹，请清空 GT 输入框")
        self.st.setValue("last/traj", traj)
        self.st.setValue("last/gt", gt)
        self.st.setValue("last/rot", self._rot())
        est_lab = self.ed_est_label.text().strip()
        gt_lab = self.ed_gt_label.text().strip()
        self.st.setValue("last/est_label", est_lab)
        self.st.setValue("last/gt_label", gt_lab)

        self.console.clear()
        self.plots.clear()
        self.figs = []
        self.res = None
        self.b_run.setEnabled(False)
        self.b_save.setEnabled(False)
        self.b_open.setEnabled(False)
        self.lbl_stat.setText("处理中,请稍候…")
        self._log("轨迹: %s\nGT  : %s\n对齐方式: %s\n"
                  % (traj, gt or "未提供（仅画轨迹）", self._rot()))

        self.th = EvalThread(traj, gt, self._rot(), est_lab, gt_lab)
        self.th.sig_log.connect(self._log)
        self.th.sig_done.connect(self._done)
        self.th.sig_fail.connect(self._fail)
        self.th.finished.connect(lambda: self.b_run.setEnabled(True))
        self.th.start()

    def _done(self, res):
        self.res = res
        self._log("\n" + res.summary() + "\n")
        # Figure 在主线程建,canvas 才能安全挂上去
        try:
            self.figs = eval_map.make_figures(res)
            for name, fig in self.figs:
                page = QWidget()
                v = QVBoxLayout(page)
                canvas = FigureCanvas(fig)
                v.addWidget(NavToolbar(canvas, page))   # 缩放/平移/复位/存图
                v.addWidget(canvas)
                self.plots.addTab(page, name)
        except Exception as ex:
            self._log("[WARN] 画图失败: %s\n" % ex)

        if res.gt_t is None:
            duration = res.tt[-1] if len(res.tt) else 0.0
            self.lbl_stat.setText(
                "未提供 GT，仅轨迹可视化    │    位姿 %d 帧    │    时长 %.1f 秒"
                % (len(res.es_t), duration))
        else:
            if res.rot == "evo":
                self.lbl_stat.setText(
                    "evo Umeyama APE rmse %.3f m    │    RPE %.3f m    │    匹配 %d 帧"
                    % (res.ape_rmse, res.rpe_rmse, res.n_match))
            else:
                evo_rmse = res.evo.get("rmse")
                self.lbl_stat.setText(
                    "APE(Umeyama) rmse %s m    │    固定首帧(%s) APE rmse %.3f m    │    "
                    "RPE %.3f m    │    匹配 %d 帧"
                    % ("%.3f" % evo_rmse if evo_rmse is not None else "—",
                       res.btag.split(" [")[0], res.ape_rmse, res.rpe_rmse, res.n_match))
        if res.warn:
            self.lbl_stat.setStyleSheet(
                "QLabel{background:#6b4a00;color:#ffe8a3;padding:8px;border-radius:4px;}")
            self._log("[!] %s\n" % res.warn)
        else:
            self.lbl_stat.setStyleSheet(
                "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")
        self.b_save.setEnabled(bool(self.figs))
        self.b_open.setEnabled(True)

    def _fail(self, msg):
        self.lbl_stat.setText("评测失败")
        self._log("\n[ERR] %s\n" % msg)
        self._warn("评测失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    # ---------- 出图落盘 ----------
    def save_png(self):
        if not (self.figs and self.res):
            return
        paths = eval_map.save_figures(self.figs, self.res.src.out)
        self._log("\n图已存:\n" + "\n".join("  " + p for p in paths) + "\n")
        QMessageBox.information(self, "已保存", "\n".join(paths))

    def open_dir(self):
        if not self.res:
            return
        d = os.path.dirname(self.res.src.out) or "."
        os.system("xdg-open %s >/dev/null 2>&1 &" % d.replace(" ", r"\ "))

    # ---------- 小工具 ----------
    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "提示", msg)


# ────────────────────────── 多次建图对比 ──────────────────────────

class CompareThread(QThread):
    """后台跑 eval_map.run_compare。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)

    def __init__(self, trajs, gt, rot, labels=None, gt_label=""):
        super().__init__()
        self.trajs, self.gt, self.rot = trajs, gt, rot
        self.labels = labels or []
        self.gt_label = gt_label

    def run(self):
        try:
            cmp = eval_map.run_compare(
                self.trajs, self.gt or None, rot=self.rot,
                labels=self.labels, gt_label=self.gt_label,
                log=lambda s: self.sig_log.emit(str(s)))
            self.sig_done.emit(cmp)
        except Exception as ex:
            self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


class CompareMapPanel(QWidget):
    """多选估计轨迹,叠画 x-y / 高度; GT 可选。"""

    def __init__(self):
        super().__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.cmp = None
        self.figs = []
        self._build_ui()
        self._restore()

    def _build_ui(self):
        root = QVBoxLayout(self)

        box = QGroupBox("输入")
        g = QGridLayout(box)

        g.addWidget(QLabel("估计轨迹列表:\n(双击改图例名)"), 0, 0, Qt.AlignTop)
        self.lst = QListWidget()
        self.lst.setMinimumHeight(110)
        self.lst.setToolTip("列表显示的是图例名；双击或点「改图例名」可改，不改文件。悬停看路径。")
        self.lst.itemDoubleClicked.connect(self._rename_item)
        g.addWidget(self.lst, 0, 1, 1, 1)
        col = QVBoxLayout()
        b_dir = QPushButton("添加地图目录…")
        b_dir.clicked.connect(self._add_dir)
        b_file = QPushButton("添加轨迹文件…")
        b_file.clicked.connect(self._add_file)
        b_ren = QPushButton("改图例名…")
        b_ren.setToolTip("修改选中轨迹在图里的名字，不改文件")
        b_ren.clicked.connect(self._rename_sel)
        b_rm = QPushButton("移除选中")
        b_rm.clicked.connect(self._remove_sel)
        b_clr = QPushButton("清空列表")
        b_clr.clicked.connect(self.lst.clear)
        for b in (b_dir, b_file, b_ren, b_rm, b_clr):
            col.addWidget(b)
        col.addStretch(1)
        g.addLayout(col, 0, 2)

        g.addWidget(QLabel("真值 GT（可选）:"), 1, 0)
        self.ed_gt = QLineEdit()
        self.ed_gt.setPlaceholderText("可留空；有 GT 时固定首帧对齐。无 GT 时俯视按重叠段对齐（起步早晚不同也能叠）")
        g.addWidget(self.ed_gt, 1, 1)
        gt_btns = QHBoxLayout()
        b_gt = QPushButton("选 GT 文件…")
        b_gt.clicked.connect(self._pick_gt)
        b_clear_gt = QPushButton("清空 GT")
        b_clear_gt.clicked.connect(self.ed_gt.clear)
        gt_btns.addWidget(b_gt)
        gt_btns.addWidget(b_clear_gt)
        g.addLayout(gt_btns, 1, 2)

        g.addWidget(QLabel("GT 图例名:"), 2, 0)
        self.ed_gt_label = QLineEdit()
        self.ed_gt_label.setPlaceholderText("可空，默认「真值 GT」")
        self.ed_gt_label.setToolTip("图例显示名，不改文件")
        g.addWidget(self.ed_gt_label, 2, 1)
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        row = QHBoxLayout()
        rbox = QGroupBox("对齐方式")
        rl = QHBoxLayout(rbox)
        self.rb_auto = QRadioButton("自动判断")
        self.rb_auto.setToolTip("固定首帧。纯偏航且靠近 0°/90° 就吸附; 否则用实测三维外参(ORB 相机系不要强行 Rz90)")
        self.rb_90 = QRadioButton("强制 Rz(90)")
        self.rb_no = QRadioButton("强制不旋转")
        self.rb_start = QRadioButton("起点对齐")
        self.rb_start.setToolTip("固定首帧。仅平移(无旋转), 把各轨迹起点移到共同原点; 多次对比无 GT 时也可选用")
        self.rb_evo = QRadioButton("evo Umeyama")
        self.rb_evo.setToolTip("evo ape -a: Umeyama 刚体对齐到 GT 再算 APE,论文常用的全局精度")
        self.rb_auto.setChecked(True)
        self.grp = QButtonGroup(self)
        for i, rb in enumerate((self.rb_auto, self.rb_90, self.rb_no, self.rb_start, self.rb_evo)):
            self.grp.addButton(rb, i)
            rl.addWidget(rb)
        row.addWidget(rbox, 1)

        self.b_run = QPushButton("▶  开始对比 / 绘图")
        self.b_run.setMinimumHeight(46)
        self.b_run.setMinimumWidth(150)
        f = QFont(); f.setPointSize(11); f.setBold(True)
        self.b_run.setFont(f)
        self.b_run.clicked.connect(self.start)
        row.addWidget(self.b_run)

        self.b_save = QPushButton("保存图片")
        self.b_save.setMinimumHeight(46)
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self.save_png)
        row.addWidget(self.b_save)

        self.b_open = QPushButton("打开所在目录")
        self.b_open.setMinimumHeight(46)
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self.open_dir)
        row.addWidget(self.b_open)
        root.addLayout(row)

        self.lbl_stat = QLabel("——")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")
        sf = QFont(); sf.setPointSize(12); sf.setBold(True)
        self.lbl_stat.setFont(sf)
        root.addWidget(self.lbl_stat)

        sp = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setLineWrapMode(QTextEdit.NoWrap)
        self.console.setFont(QFont("Monospace", 9))
        self.console.setMinimumWidth(360)
        sp.addWidget(self.console)

        self.plots = QTabWidget()
        self.plots.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.addWidget(self.plots)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([420, 1200])
        root.addWidget(sp, 1)

    def _last_dir(self, key):
        d = self.st.value(key, "")
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _add_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, "添加地图目录", self._last_dir("compare/dir"))
        if d:
            self._add_path(d)
            self.st.setValue("compare/dir", d)

    def _add_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "添加轨迹文件", self._last_dir("compare/dir"),
            "轨迹 (traj trajectory.tum poses.txt *.tum *.txt *.kitti *.csv);;所有文件 (*)")
        if f:
            self._add_path(f)
            self.st.setValue("compare/dir", os.path.dirname(f))

    def _add_path(self, path, label=None):
        path = os.path.expanduser(path)
        for i in range(self.lst.count()):
            if self.lst.item(i).data(Qt.UserRole) == path:
                return
        if not (label and str(label).strip()):
            label = eval_map._compare_label(path)
        it = QListWidgetItem(str(label).strip())
        it.setData(Qt.UserRole, path)
        it.setToolTip(path + "\n双击可改图例名，不改文件")
        self.lst.addItem(it)

    def _rename_item(self, item):
        self._rename(item)

    def _rename_sel(self):
        it = self.lst.currentItem()
        if not it:
            return self._warn("请先选中一条轨迹")
        self._rename(it)

    def _rename(self, item):
        name, ok = QInputDialog.getText(
            self, "改图例名", "图例显示名（不改文件）:",
            QLineEdit.Normal, item.text())
        if not ok:
            return
        name = name.strip()
        if not name:
            return self._warn("图例名不能为空")
        item.setText(name)

    def _remove_sel(self):
        for it in self.lst.selectedItems():
            self.lst.takeItem(self.lst.row(it))

    def _pick_gt(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择 GT 文件", self._last_dir("compare/dir_gt"),
            "轨迹 (*.txt *.tum *.csv);;所有文件 (*)")
        if f:
            self.ed_gt.setText(f)
            self.st.setValue("compare/dir_gt", os.path.dirname(f))

    def _restore(self):
        self.ed_gt.setText(self.st.value("compare/last_gt", ""))
        self.ed_gt_label.setText(self.st.value("compare/last_gt_label", ""))
        rot = self.st.value("compare/last_rot", "auto")
        {"auto": self.rb_auto, "rot90": self.rb_90, "none": self.rb_no,
         "start": self.rb_start, "evo": self.rb_evo}.get(rot, self.rb_auto).setChecked(True)
        paths = self.st.value("compare/last_trajs", [])
        labels = self.st.value("compare/last_labels", [])
        if isinstance(paths, str):
            paths = [paths] if paths else []
        if isinstance(labels, str):
            labels = [labels] if labels else []
        for i, p in enumerate(paths or []):
            if p and os.path.exists(os.path.expanduser(p)):
                lab = labels[i] if i < len(labels) else ""
                self._add_path(p, lab)

    def _rot(self):
        if self.rb_evo.isChecked():
            return "evo"
        if self.rb_start.isChecked():
            return "start"
        return "rot90" if self.rb_90.isChecked() else "none" if self.rb_no.isChecked() else "auto"

    def _entries(self):
        """[(路径, 图例名), ...]。兼容旧会话里列表直接存路径的情况。"""
        out = []
        for i in range(self.lst.count()):
            it = self.lst.item(i)
            path = it.data(Qt.UserRole) or it.text()
            path = (path or "").strip()
            lab = it.text().strip()
            if path:
                out.append((path, lab))
        return out

    def _trajs(self):
        return [p for p, _ in self._entries()]

    def start(self):
        entries = [(p, lb) for p, lb in self._entries() if p]
        trajs = [p for p, _ in entries]
        labels = [lb for _, lb in entries]
        gt = self.ed_gt.text().strip()
        gt_lab = self.ed_gt_label.text().strip()
        if len(trajs) < 2:
            return self._warn("请至少添加 2 条估计轨迹再对比")
        for t in trajs:
            if not os.path.exists(os.path.expanduser(t)):
                return self._warn("轨迹不存在:\n%s" % t)
        if gt and not os.path.isfile(os.path.expanduser(gt)):
            return self._warn("GT 文件不存在；如只需叠画轨迹，请清空 GT")

        self.st.setValue("compare/last_trajs", trajs)
        self.st.setValue("compare/last_labels", labels)
        self.st.setValue("compare/last_gt", gt)
        self.st.setValue("compare/last_gt_label", gt_lab)
        self.st.setValue("compare/last_rot", self._rot())

        self.console.clear()
        self.plots.clear()
        self.figs = []
        self.cmp = None
        self.b_run.setEnabled(False)
        self.b_save.setEnabled(False)
        self.b_open.setEnabled(False)
        self.lbl_stat.setText("对比中,请稍候…")
        lines = ["%s  <-  %s" % (lb, p) if lb else p for p, lb in entries]
        self._log("轨迹 %d 条:\n  %s\nGT  : %s%s\n对齐方式: %s\n"
                  % (len(trajs), "\n  ".join(lines),
                     gt or "未提供（共同时间零点 / 俯视重叠段对齐）",
                     ("  图例 " + gt_lab) if (gt and gt_lab) else "",
                     self._rot()))

        self.th = CompareThread(trajs, gt, self._rot(), labels, gt_lab)
        self.th.sig_log.connect(self._log)
        self.th.sig_done.connect(self._done)
        self.th.sig_fail.connect(self._fail)
        self.th.finished.connect(lambda: self.b_run.setEnabled(True))
        self.th.start()

    def _done(self, cmp):
        self.cmp = cmp
        self._log("\n" + cmp.summary() + "\n")
        try:
            self.figs = eval_map.make_compare_figures(cmp)
            for name, fig in self.figs:
                page = QWidget()
                v = QVBoxLayout(page)
                canvas = FigureCanvas(fig)
                v.addWidget(NavToolbar(canvas, page))
                v.addWidget(canvas)
                self.plots.addTab(page, name)
        except Exception as ex:
            self._log("[WARN] 画图失败: %s\n" % ex)

        n = len(cmp.items)
        if cmp.gt_t is None:
            late = max((it.t_off for it in cmp.items), default=0.0)
            extra = " · 最晚起步 +%.1f s" % late if late > 0.5 else ""
            self.lbl_stat.setText(
                "无 GT · 共同时间零点 / 俯视重叠段对齐    │    %d 条轨迹%s" % (n, extra))
        else:
            parts = ["%s %.3f" % (it.label, it.ape_rmse)
                     for it in cmp.items if it.ape_rmse is not None]
            tag = "evo APE rmse (m):  " if cmp.rot == "evo" else "固定首帧 APE rmse (m):  "
            self.lbl_stat.setText(tag + "  ·  ".join(parts))
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")
        self.b_save.setEnabled(bool(self.figs))
        self.b_open.setEnabled(True)

    def _fail(self, msg):
        self.lbl_stat.setText("对比失败")
        self._log("\n[ERR] %s\n" % msg)
        self._warn("对比失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    def save_png(self):
        if not (self.figs and self.cmp):
            return
        paths = eval_map.save_compare_figures(self.figs, self.cmp.out)
        self._log("\n图已存:\n" + "\n".join("  " + p for p in paths) + "\n")
        QMessageBox.information(self, "已保存", "\n".join(paths))

    def open_dir(self):
        if not self.cmp:
            return
        d = os.path.dirname(self.cmp.out) or "."
        os.system("xdg-open %s >/dev/null 2>&1 &" % d.replace(" ", r"\ "))

    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "提示", msg)


class MapEvalTab(QWidget):
    """地图评测外壳: 单次评测 / 多次对比。"""

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        tabs.addTab(EvalMapPanel(), "单次评测")
        tabs.addTab(CompareMapPanel(), "多次对比")
        v.addWidget(tabs)


# ────────────────────────── 页签 4: IMU 姿态标定 ──────────────────────────

class PitchThread(QThread):
    """后台跑 imu_pitch_calib.analyze,大 csv(20 万帧)读起来要几秒。"""
    sig_log = pyqtSignal(str)
    sig_done = pyqtSignal(object)
    sig_fail = pyqtSignal(str)

    def __init__(self, csv, down, up, t0, t1, rec_mode, ignore_current):
        super().__init__()
        self.csv, self.down, self.up = csv, down, up
        self.t0, self.t1 = t0, t1
        self.rec_mode = rec_mode
        self.ignore_current = ignore_current

    def run(self):
        try:
            res = imu_pitch_calib.analyze(
                self.csv, cur_down=self.down, cur_up=self.up,
                t_start=self.t0, t_end=self.t1,
                rec_mode=self.rec_mode,
                ignore_current=self.ignore_current,
                log=lambda s: self.sig_log.emit(str(s)))
            self.sig_done.emit(res)
        except Exception as ex:
            self.sig_fail.emit("%s\n\n%s" % (ex, traceback.format_exc()))


class ImuPitchPanel(QWidget):
    """读 node_imu_pitch_stat 生成的 imu_pitch_stat.csv,统计 pitch 分布并画图。"""

    def __init__(self):
        super().__init__()
        self.st = QSettings(ORG, APP)
        self.th = None
        self.res = None
        self.figs = []
        self._build_ui()
        self._restore()

    # ---------- UI ----------
    def _build_ui(self):
        root = QVBoxLayout(self)

        # ---- 输入区 ----
        box = QGroupBox("输入")
        g = QGridLayout(box)
        g.addWidget(QLabel("pitch 数据:"), 0, 0)
        self.ed_csv = QLineEdit()
        self.ed_csv.setPlaceholderText(
            "node_imu_pitch_stat 输出的 imu_pitch_stat.csv(timestamp,pitch_rad,...)")
        g.addWidget(self.ed_csv, 0, 1)
        b_csv = QPushButton("选 csv 文件…")
        b_csv.clicked.connect(self._pick_csv)
        g.addWidget(b_csv, 0, 2)
        b_dir = QPushButton("选日志目录…")
        b_dir.setToolTip("选目录会自动找里面的 imu_pitch_stat.csv")
        b_dir.clicked.connect(self._pick_dir)
        g.addWidget(b_dir, 0, 3)
        g.setColumnStretch(1, 1)
        root.addWidget(box)

        # ---- 参数区 ----
        row = QHBoxLayout()

        wbox = QGroupBox("pitch 门控窗口(弧度)")
        wl = QGridLayout(wbox)
        self.ck_auto = QCheckBox("自动读同目录 imu_pitch_stat.json")
        self.ck_auto.setChecked(True)
        self.ck_auto.setToolTip("json 里有 current_pitch_down/up_thre,勾上就不用手填")
        self.ck_auto.toggled.connect(self._sync_window_enable)
        wl.addWidget(self.ck_auto, 0, 0, 1, 3)
        self.ck_ignore_current = QCheckBox("关闭当前窗口")
        self.ck_ignore_current.setToolTip("不读取 json 或手动阈值，也不在图中显示当前窗口")
        self.ck_ignore_current.toggled.connect(self._sync_window_enable)
        wl.addWidget(self.ck_ignore_current, 0, 3)
        wl.addWidget(QLabel("下限 down:"), 1, 0)
        self.sp_down = self._dspin(-1.0, 1.0, -0.05)
        wl.addWidget(self.sp_down, 1, 1)
        wl.addWidget(QLabel("上限 up:"), 1, 2)
        self.sp_up = self._dspin(-1.0, 1.0, 0.05)
        wl.addWidget(self.sp_up, 1, 3)
        wl.addWidget(QLabel("建议上下限:"), 2, 0)
        self.cb_rec = QComboBox()
        for mode in ("p1/p99", "p5/p95", "p0.5/p99.5", "min/max"):
            self.cb_rec.addItem(mode, mode)
        self.cb_rec.setToolTip("选择推荐门控窗口的统计上下限")
        wl.addWidget(self.cb_rec, 2, 1, 1, 3)
        row.addWidget(wbox, 2)

        tbox = QGroupBox("时间裁剪(秒,切掉起步前/收尾后的静止段)")
        tl = QGridLayout(tbox)
        tl.addWidget(QLabel("起:"), 0, 0)
        self.sp_t0 = self._dspin(0.0, 1e6, 0.0, dec=1, step=1.0)
        tl.addWidget(self.sp_t0, 0, 1)
        tl.addWidget(QLabel("止:"), 0, 2)
        self.sp_t1 = self._dspin(0.0, 1e6, 0.0, dec=1, step=1.0)
        self.sp_t1.setToolTip("0 表示一直到末尾")
        tl.addWidget(self.sp_t1, 0, 3)
        row.addWidget(tbox, 1)

        self.b_run = QPushButton("▶  开始分析")
        self.b_run.setMinimumHeight(46)
        self.b_run.setMinimumWidth(140)
        f = QFont(); f.setPointSize(11); f.setBold(True)
        self.b_run.setFont(f)
        self.b_run.clicked.connect(self.start)
        row.addWidget(self.b_run)

        self.b_save = QPushButton("保存图片")
        self.b_save.setMinimumHeight(46)
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self.save_png)
        row.addWidget(self.b_save)

        self.b_copy = QPushButton("复制 toml 配置")
        self.b_copy.setMinimumHeight(46)
        self.b_copy.setEnabled(False)
        self.b_copy.setToolTip("把推荐阈值拷成可直接粘回 toml 的两行")
        self.b_copy.clicked.connect(self.copy_toml)
        row.addWidget(self.b_copy)

        self.b_open = QPushButton("打开所在目录")
        self.b_open.setMinimumHeight(46)
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self.open_dir)
        row.addWidget(self.b_open)
        root.addLayout(row)

        # ---- 关键指标一行大字 ----
        self.lbl_stat = QLabel("——")
        self.lbl_stat.setAlignment(Qt.AlignCenter)
        self._stat_normal()
        sf = QFont(); sf.setPointSize(12); sf.setBold(True)
        self.lbl_stat.setFont(sf)
        root.addWidget(self.lbl_stat)

        # ---- 结果区: 左日志 / 右图 ----
        sp = QSplitter(Qt.Horizontal)
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.console.setLineWrapMode(QTextEdit.NoWrap)
        self.console.setFont(QFont("Monospace", 9))
        self.console.setMinimumWidth(360)
        sp.addWidget(self.console)

        self.plots = QTabWidget()
        self.plots.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.addWidget(self.plots)
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([420, 1200])
        root.addWidget(sp, 1)

        self._sync_window_enable(True)

    def _dspin(self, lo, hi, val, dec=5, step=0.005):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(dec)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    def _sync_window_enable(self, _checked=None):
        ignore = self.ck_ignore_current.isChecked()
        self.ck_auto.setEnabled(not ignore)
        manual = not ignore and not self.ck_auto.isChecked()
        self.sp_down.setEnabled(manual)
        self.sp_up.setEnabled(manual)

    # ---------- 选路径 ----------
    def _last_dir(self):
        d = self.st.value("dir/pitch", "")
        return d if d and os.path.isdir(d) else os.path.expanduser("~")

    def _pick_csv(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择 imu_pitch_stat.csv", self._last_dir(),
            "pitch 统计 (imu_pitch_stat.csv *.csv);;所有文件 (*)")
        if f:
            self.ed_csv.setText(f)
            self.st.setValue("dir/pitch", os.path.dirname(f))

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择含 imu_pitch_stat.csv 的目录",
                                             self._last_dir())
        if not d:
            return
        self.st.setValue("dir/pitch", d)
        hit = os.path.join(d, "imu_pitch_stat.csv")
        if os.path.isfile(hit):
            self.ed_csv.setText(hit)
            return
        found = sorted(os.path.join(r, n)
                       for r, _, ns in os.walk(d) for n in ns if n.endswith(".csv"))
        if found:
            self.ed_csv.setText(found[0])
            if len(found) > 1:
                self._log("目录里有 %d 个 csv,先填了第一个:\n%s\n"
                          % (len(found), "\n".join("  " + p for p in found)))
        else:
            self._warn("这个目录里没找到 csv:\n%s" % d)

    # ---------- 记住上次 ----------
    def _restore(self):
        self.ed_csv.setText(self.st.value("last/pitch_csv", ""))
        self.ck_auto.setChecked(self.st.value("last/pitch_auto", "true") == "true")
        self.ck_ignore_current.setChecked(
            self.st.value("last/pitch_ignore_current", "false") == "true")
        try:
            self.sp_down.setValue(float(self.st.value("last/pitch_down", -0.05)))
            self.sp_up.setValue(float(self.st.value("last/pitch_up", 0.05)))
        except (TypeError, ValueError):
            pass
        rec_mode = self.st.value("last/pitch_rec_mode", "p1/p99")
        i = self.cb_rec.findData(rec_mode)
        self.cb_rec.setCurrentIndex(i if i >= 0 else 0)
        self._sync_window_enable(self.ck_auto.isChecked())

    # ---------- 跑 ----------
    def start(self):
        csv = self.ed_csv.text().strip()
        if not csv or not os.path.isfile(os.path.expanduser(csv)):
            return self._warn("请先选择 imu_pitch_stat.csv")
        auto = self.ck_auto.isChecked()
        ignore_current = self.ck_ignore_current.isChecked()
        down = None if auto or ignore_current else self.sp_down.value()
        up = None if auto or ignore_current else self.sp_up.value()
        rec_mode = self.cb_rec.currentData()
        if not auto and not ignore_current and down >= up:
            return self._warn("窗口下限要小于上限")

        self.st.setValue("last/pitch_csv", csv)
        self.st.setValue("last/pitch_auto", "true" if auto else "false")
        self.st.setValue("last/pitch_ignore_current",
                         "true" if ignore_current else "false")
        self.st.setValue("last/pitch_down", self.sp_down.value())
        self.st.setValue("last/pitch_up", self.sp_up.value())
        self.st.setValue("last/pitch_rec_mode", rec_mode)

        self.console.clear()
        self.plots.clear()
        self.figs = []
        self.res = None
        self.b_run.setEnabled(False)
        self.b_save.setEnabled(False)
        self.b_copy.setEnabled(False)
        self.b_open.setEnabled(False)
        self._stat_normal()
        self.lbl_stat.setText("分析中,请稍候…")
        self._log("csv: %s\n" % csv)

        self.th = PitchThread(csv, down, up, self.sp_t0.value(), self.sp_t1.value(),
                              rec_mode, ignore_current)
        self.th.sig_log.connect(self._log)
        self.th.sig_done.connect(self._done)
        self.th.sig_fail.connect(self._fail)
        self.th.finished.connect(lambda: self.b_run.setEnabled(True))
        self.th.start()

    def _done(self, res):
        self.res = res
        # Figure 在主线程建,canvas 才能安全挂上去
        try:
            self.figs = imu_pitch_calib.make_figures(res)
            for name, fig in self.figs:
                page = QWidget()
                v = QVBoxLayout(page)
                canvas = FigureCanvas(fig)
                v.addWidget(NavToolbar(canvas, page))   # 缩放/平移/复位/存图
                v.addWidget(canvas)
                self.plots.addTab(page, name)
        except Exception as ex:
            self._log("[WARN] 画图失败: %s\n" % ex)

        txt = ("安装 pitch 偏置 %+.5f rad   │   建议窗口 %s (%+.5f, %+.5f) rad   │   "
               "σ %.5f rad   │   %d 帧 / %.0f s"
               % (res.bias, res.rec_mode, res.rec_down, res.rec_up,
                  res.stddev, res.n, res.duration))
        if res.in_window_ratio is not None:
            txt += "   │   当前窗口内 %.2f%%" % (res.in_window_ratio * 100.0)
        elif res.cur_src == "已关闭":
            txt += "   │   当前窗口 已关闭"
        self.lbl_stat.setText(txt)
        if res.warn:
            self.lbl_stat.setStyleSheet(
                "QLabel{background:#6b4a00;color:#ffe8a3;padding:8px;border-radius:4px;}")
        else:
            self._stat_normal()
        self.b_save.setEnabled(bool(self.figs))
        self.b_copy.setEnabled(True)
        self.b_open.setEnabled(True)

    def _fail(self, msg):
        self.lbl_stat.setText("分析失败")
        self._stat_normal()
        self._log("\n[ERR] %s\n" % msg)
        self._warn("分析失败,详见左侧日志:\n\n%s" % msg.splitlines()[0])

    # ---------- 出图落盘 ----------
    def save_png(self):
        if not (self.figs and self.res):
            return
        paths = imu_pitch_calib.save_figures(self.figs, self.res.out_prefix)
        self._log("\n图已存:\n" + "\n".join("  " + p for p in paths) + "\n")
        QMessageBox.information(self, "已保存", "\n".join(paths))

    def copy_toml(self):
        if not self.res:
            return
        s = ("# 来自 imu_pitch_stat.csv 的 %s 建议窗口\n"
             "imu_suppresses_pitch_down_thre = %.5f\n"
             "imu_suppresses_pitch_up_thre = %.5f\n"
             % (self.res.rec_mode, self.res.rec_down, self.res.rec_up))
        QApplication.clipboard().setText(s)
        self._log("\n已复制到剪贴板:\n%s" % s)

    def open_dir(self):
        if not self.res:
            return
        d = os.path.dirname(os.path.abspath(self.res.csv)) or "."
        os.system("xdg-open %s >/dev/null 2>&1 &" % d.replace(" ", r"\ "))

    # ---------- 小工具 ----------
    def _stat_normal(self):
        self.lbl_stat.setStyleSheet(
            "QLabel{background:#2b2b2b;color:#e8e8e8;padding:8px;border-radius:4px;}")

    def _log(self, text):
        self.console.moveCursor(self.console.textCursor().End)
        self.console.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.console.moveCursor(self.console.textCursor().End)

    def _warn(self, msg):
        QMessageBox.warning(self, "提示", msg)


# ────────────────────────── 主窗口 ──────────────────────────

def _placeholder(title, err):
    """某个页签依赖没装时,给个说明页,不连累其它页签。"""
    w = QWidget()
    v = QVBoxLayout(w)
    lb = QLabel("%s 加载失败:\n\n%s\n\n(其它页签不受影响)" % (title, err))
    lb.setAlignment(Qt.AlignCenter)
    lb.setWordWrap(True)
    v.addWidget(lb)
    return w


class MainWindow(QTabWidget):
    def __init__(self, engineering=False):
        super().__init__()
        self.setWindowTitle("SLAM 分析工具箱 —— Bag / 退化检测 / 地图评测 / IMU 姿态标定 / PCD 点云 / LiDAR↔LiDAR / 相机内参标定 / LiDAR-相机标定 / 环视相机标定 / 传感器 TF / 环视雷视验证")
        self.resize(1600, 980)
        self.bag = None
        self.pcd = None
        self.l2l = None
        self.intrinsics = None
        self.fc = None
        self.surround = None
        self.sensor_tf = None
        self.surround_validation = None
        self.multi_sensor = None

        try:
            from bag_tool import BagTool
            self.bag = BagTool()           # QMainWindow 本身就是 QWidget,可直接当页
            self.addTab(self.bag, "1. Bag 工具")
        except Exception as ex:
            self.addTab(_placeholder("Bag 工具", ex), "1. Bag 工具")

        try:
            from degeneracy_gui import DegeneracyGui
            self.addTab(DegeneracyGui(), "2. 退化检测")
        except Exception as ex:
            self.addTab(_placeholder("退化检测", ex), "2. 退化检测")

        self.addTab(MapEvalTab(), "3. 地图评测")
        self.addTab(ImuPitchPanel(), "4. IMU 姿态标定")

        try:
            from pcd_view import PcdPanel
            self.pcd = PcdPanel()
            self.addTab(self.pcd, "5. PCD 点云")
        except Exception as ex:
            self.addTab(_placeholder("PCD 点云", ex), "5. PCD 点云")

        try:
            from lidar2lidar_calib import Lidar2LidarPanel
            self.l2l = Lidar2LidarPanel()
            self.addTab(self.l2l, "6. LiDAR↔LiDAR")
        except Exception as ex:
            self.addTab(_placeholder("LiDAR↔LiDAR", ex), "6. LiDAR↔LiDAR")

        try:
            from intrinsic_calib.camera_intrinsics import IntrinsicsPanel
            self.intrinsics = IntrinsicsPanel()
            self.addTab(self.intrinsics, "7. 相机内参标定")
        except Exception as ex:
            self.addTab(_placeholder("相机内参标定", ex), "7. 相机内参标定")

        try:
            from fast_calib_panel import FastCalibPanel
            self.fc = FastCalibPanel()
            self.fc.sig_open_proj.connect(self._on_fc_proj)
            self.addTab(self.fc, "8. LiDAR-相机标定")
        except Exception as ex:
            self.addTab(_placeholder("LiDAR-相机标定", ex), "8. LiDAR-相机标定")

        try:
            from surround_camera_calib import SurroundCameraPanel
            self.surround = SurroundCameraPanel()
            self.addTab(self.surround, "9. 环视相机标定")
        except Exception as ex:
            self.addTab(_placeholder("环视相机标定", ex), "9. 环视相机标定")

        try:
            from sensor_tf_viewer import SensorTfPanel
            self.sensor_tf = SensorTfPanel()
            if getattr(self, "surround", None) is not None:
                self.surround.sig_calibration_saved.connect(
                    self.sensor_tf.load_ring_extrinsics)
            self.addTab(self.sensor_tf, "10. 传感器 TF")
        except Exception as ex:
            self.addTab(_placeholder("传感器 TF", ex), "10. 传感器 TF")

        try:
            from surround_validation_panel import SurroundValidationPanel
            self.surround_validation = SurroundValidationPanel()
            self.addTab(self.surround_validation, "11. 环视/雷视验证")
        except Exception as ex:
            self.addTab(_placeholder("环视/雷视验证", ex), "11. 环视/雷视验证")

        try:
            if engineering:
                from multi_sensor_workflow_panel import WorkflowPanel
                self.multi_sensor = WorkflowPanel()
                self.multi_sensor.sig_tool.connect(self.setCurrentIndex)
            else:
                from factory_station import Station
                self.multi_sensor = Station()
            self.multi_sensor.sig_bundle.connect(self._on_multi_sensor_bundle)
            self.addTab(self.multi_sensor, "12. 联合标定工作台")
        except Exception as ex:
            self.addTab(_placeholder("联合标定工作台", ex), "12. 联合标定工作台")

        if self.bag is not None and self.l2l is not None:
            self.bag.sig_l2l_extract.connect(self._on_l2l_extract)

    def _on_multi_sensor_bundle(self, path):
        if self.sensor_tf is not None:
            self.sensor_tf.load_file(path)
        panel = self.surround_validation
        if panel is not None and panel.process is None:
            from multi_sensor.core import read
            c = read(path)
            panel.paths['calibration'].setText(path)
            front = c['sensors'].get('front_lidar')
            if front:
                panel.lidar_topic.setText(front['topic'])
                panel.lidar_frame.setCurrentText(front['frame_id'])
            for i, edit in enumerate(panel.topics):
                sensor = c['sensors'].get('cam%d' % i)
                if sensor:
                    edit.setText(sensor['topic'])

    def _on_fc_proj(self, bag, yaml_path):
        if self.bag is None:
            return
        idx = self.indexOf(self.bag)
        if idx >= 0:
            self.setCurrentIndex(idx)
        self.bag.focus_projection(bag, yaml_path)

    def _on_l2l_extract(self, path, bag_start, t_rel, master, slaves):
        idx = self.indexOf(self.l2l)
        if idx >= 0:
            self.setCurrentIndex(idx)
        self.l2l.extract_from_bag(path, bag_start, t_rel, master, slaves)

    def closeEvent(self, ev):
        if self.bag is not None:
            self.bag.close()               # 转发给 BagTool,让它停掉播放/导出线程
        if self.pcd is not None:
            self.pcd.shutdown()
        if self.l2l is not None:
            self.l2l.shutdown()
        if self.intrinsics is not None:
            self.intrinsics.shutdown()
        if self.fc is not None:
            self.fc.shutdown()
        if self.surround is not None:
            self.surround.shutdown()
        if self.surround_validation is not None:
            self.surround_validation.shutdown()
        if self.multi_sensor is not None:
            self.multi_sensor.shutdown()
        ev.accept()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SLAM分析工具箱")
    parser.add_argument('--calibration-project', help='打开指定联合标定项目并定位到工作台')
    parser.add_argument('--factory-station', action='store_true', help='直接进入工厂型号选择页')
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName(APP)
    app.setOrganizationName(ORG)
    w = MainWindow(engineering=bool(args.calibration_project))
    if args.calibration_project and w.multi_sensor is not None:
        w.multi_sensor.load_project_file(args.calibration_project)
        w.setCurrentWidget(w.multi_sensor)
    if args.factory_station and w.multi_sensor is not None:
        w.setCurrentWidget(w.multi_sensor)
    w.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

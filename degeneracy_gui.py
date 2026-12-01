#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DCReg 退化检测可视化的 Qt 图形界面。

对 degeneracy_eval.py 的封装：选好 log 目录或 degeneracy.csv，点“运行”即可，
实时看日志，跑完把逐轴条件数/abs_lambda/检测 flag 的时间线图嵌在窗口里。

依赖: PyQt5 (环境已有)。
运行: python3 degeneracy_gui.py
"""
import os
import sys

from PyQt5 import QtCore, QtGui, QtWidgets

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_PY = os.path.join(HERE, "degeneracy_eval.py")


class DegeneracyGui(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.proc = None
        self.setWindowTitle("DCReg 退化检测验证")
        self.resize(1180, 820)
        self._build_ui()

    # ---------------------------------------------------------------- UI --- #
    def _build_ui(self):
        root = QtWidgets.QHBoxLayout(self)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter)

        # ===== 左：输入面板 ===== #
        left = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(left)
        left.setMaximumWidth(430)

        # 输入模式
        mode_box = QtWidgets.QGroupBox("退化指标来源")
        mb = QtWidgets.QVBoxLayout(mode_box)
        self.rb_logdir = QtWidgets.QRadioButton("Log 目录（自动合并多段）")
        self.rb_manual = QtWidgets.QRadioButton("手动指定 CSV + 估计轨迹")
        self.rb_logdir.setChecked(True)
        mb.addWidget(self.rb_logdir)
        mb.addWidget(self.rb_manual)
        form.addWidget(mode_box)

        # --- log-dir 模式控件 --- #
        self.logdir_box = QtWidgets.QGroupBox("Log 目录（可多段，按时间自动合并）")
        lb = QtWidgets.QVBoxLayout(self.logdir_box)
        self.dir_list = QtWidgets.QListWidget()
        self.dir_list.setMaximumHeight(110)
        lb.addWidget(self.dir_list)
        row = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("添加目录…")
        b_del = QtWidgets.QPushButton("移除选中")
        b_add.clicked.connect(self._add_dir)
        b_del.clicked.connect(self._del_dir)
        row.addWidget(b_add)
        row.addWidget(b_del)
        lb.addLayout(row)
        form.addWidget(self.logdir_box)

        # --- 手动模式控件 --- #
        self.manual_box = QtWidgets.QGroupBox("手动输入")
        mgrid = QtWidgets.QGridLayout(self.manual_box)
        self.ed_deg = self._file_row(mgrid, 0, "degeneracy.csv:", "csv")
        form.addWidget(self.manual_box)

        # --- 输出 --- #
        common = QtWidgets.QGroupBox("输出")
        cg = QtWidgets.QGridLayout(common)
        self.ed_out = self._dir_row(cg, 0, "输出目录:")
        self.ed_out.setText(os.path.expanduser("~/deg_report"))
        form.addWidget(common)

        # --- 参数 --- #
        param = QtWidgets.QGroupBox("参数")
        pg = QtWidgets.QGridLayout(param)
        self.sp_cond = self._dspin(
            pg, 0, "相对条件数阈值参考线 (0=不画):", 20.0, 0.0, 100000.0, 2)
        self.sp_abs_trans = self._dspin(
            pg, 1, "平移abs阈值参考线 (0=不画):", 0.0, 0.0, 1000.0, 3)
        self.sp_abs_rot = self._dspin(
            pg, 2, "旋转abs阈值参考线 (0=不画):", 0.0, 0.0, 100000.0, 2)
        self.cb_smooth = QtWidgets.QCheckBox("曲线用 EMA 平滑值 (--use-smoothed)")
        pg.addWidget(self.cb_smooth, 3, 0, 1, 2)
        form.addWidget(param)

        # --- 运行按钮 --- #
        run_row = QtWidgets.QHBoxLayout()
        self.b_run = QtWidgets.QPushButton("▶ 运行验证")
        self.b_run.setStyleSheet("font-weight:bold;padding:6px;")
        self.b_run.clicked.connect(self._run)
        self.b_stop = QtWidgets.QPushButton("停止")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        run_row.addWidget(self.b_run)
        run_row.addWidget(self.b_stop)
        form.addLayout(run_row)
        form.addStretch(1)
        splitter.addWidget(left)

        # ===== 右：日志 + 结果图 ===== #
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.console = QtWidgets.QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet(
            "background:#1e1e1e;color:#d4d4d4;font-family:monospace;font-size:12px;")
        right.addWidget(self.console)

        img_wrap = QtWidgets.QWidget()
        iv = QtWidgets.QVBoxLayout(img_wrap)
        bar = QtWidgets.QHBoxLayout()
        self.cb_fit = QtWidgets.QCheckBox("适应宽度")
        self.cb_fit.setChecked(True)
        self.cb_fit.stateChanged.connect(self._refresh_img)
        b_open = QtWidgets.QPushButton("打开输出目录")
        b_open.clicked.connect(self._open_out)
        bar.addWidget(self.cb_fit)
        bar.addStretch(1)
        bar.addWidget(b_open)
        iv.addLayout(bar)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.img_label = QtWidgets.QLabel("结果图将显示在这里")
        self.img_label.setAlignment(QtCore.Qt.AlignCenter)
        self.scroll.setWidget(self.img_label)
        iv.addWidget(self.scroll)
        right.addWidget(img_wrap)
        right.setSizes([260, 560])
        splitter.addWidget(right)
        splitter.setSizes([430, 750])

        self.rb_logdir.toggled.connect(self._sync_mode)
        self._sync_mode()
        self._pixmap = None

    # --------- 小工具：构造带浏览按钮的行 --------- #
    def _file_row(self, grid, r, label, ext):
        grid.addWidget(QtWidgets.QLabel(label), r, 0)
        ed = QtWidgets.QLineEdit()
        grid.addWidget(ed, r, 1)
        b = QtWidgets.QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(lambda: self._pick_file(ed, ext))
        grid.addWidget(b, r, 2)
        return ed

    def _dir_row(self, grid, r, label):
        grid.addWidget(QtWidgets.QLabel(label), r, 0)
        ed = QtWidgets.QLineEdit()
        grid.addWidget(ed, r, 1)
        b = QtWidgets.QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(lambda: self._pick_dir(ed))
        grid.addWidget(b, r, 2)
        return ed

    def _dspin(self, grid, r, label, val, lo, hi, dec):
        grid.addWidget(QtWidgets.QLabel(label), r, 0)
        sp = QtWidgets.QDoubleSpinBox()
        sp.setDecimals(dec)
        sp.setRange(lo, hi)
        sp.setSingleStep(0.005)
        sp.setValue(val)
        grid.addWidget(sp, r, 1)
        return sp

    # ------------------------------------------------------ 事件 --- #
    def _sync_mode(self):
        ld = self.rb_logdir.isChecked()
        self.logdir_box.setEnabled(ld)
        self.manual_box.setEnabled(not ld)

    def _add_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择 slam log 目录")
        if d:
            self.dir_list.addItem(d)

    def _del_dir(self):
        for it in self.dir_list.selectedItems():
            self.dir_list.takeItem(self.dir_list.row(it))

    def _pick_file(self, ed, ext):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择文件", "", "文件 (*.%s);;所有文件 (*)" % ext)
        if f:
            ed.setText(f)

    def _pick_dir(self, ed):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "选择目录")
        if d:
            ed.setText(d)

    def _open_out(self):
        out = self.ed_out.text().strip()
        if out and os.path.isdir(out):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out))

    # ------------------------------------------------------ 运行 --- #
    def _run(self):
        out = self.ed_out.text().strip()
        if not out:
            return self._warn("请先指定输出目录")

        args = [EVAL_PY, "--out", out,
                "--cond-th", str(self.sp_cond.value())]
        if self.cb_smooth.isChecked():
            args.append("--use-smoothed")
        if self.sp_abs_trans.value() > 0:
            args += ["--abs-th-trans", str(self.sp_abs_trans.value())]
        if self.sp_abs_rot.value() > 0:
            args += ["--abs-th-rot", str(self.sp_abs_rot.value())]

        if self.rb_logdir.isChecked():
            dirs = [self.dir_list.item(i).text()
                    for i in range(self.dir_list.count())]
            if not dirs:
                return self._warn("请至少添加一个 log 目录")
            args += ["--log-dir"] + dirs
        else:
            deg = self.ed_deg.text().strip()
            if not deg:
                return self._warn("手动模式需指定 degeneracy.csv")
            args += ["--deg", deg]

        self.console.clear()
        self._log("$ %s %s\n" % (sys.executable, " ".join(args)))
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._on_output)
        self.proc.finished.connect(self._on_finished)
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.proc.start(sys.executable, args)

    def _stop(self):
        if self.proc:
            self.proc.kill()

    def _on_output(self):
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        self._log(data)

    def _on_finished(self, code, _status):
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)
        self._log("\n=== 进程结束，退出码 %d ===\n" % code)
        png = os.path.join(self.ed_out.text().strip(), "degeneracy_timeline.png")
        if code == 0 and os.path.isfile(png):
            self._pixmap = QtGui.QPixmap(png)
            self._refresh_img()
        elif code != 0:
            self._warn("验证失败，退出码 %d，详见日志" % code)

    def _refresh_img(self):
        if not self._pixmap:
            return
        if self.cb_fit.isChecked():
            w = max(200, self.scroll.viewport().width() - 4)
            pm = self._pixmap.scaledToWidth(w, QtCore.Qt.SmoothTransformation)
        else:
            pm = self._pixmap
        self.img_label.setPixmap(pm)
        self.img_label.resize(pm.size())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.cb_fit.isChecked():
            self._refresh_img()

    def _log(self, text):
        self.console.moveCursor(QtGui.QTextCursor.End)
        self.console.insertPlainText(text)
        self.console.moveCursor(QtGui.QTextCursor.End)

    def _warn(self, msg):
        QtWidgets.QMessageBox.warning(self, "提示", msg)


def main():
    if not os.path.isfile(EVAL_PY):
        sys.exit("[ERR] 找不到 degeneracy_eval.py: %s" % EVAL_PY)
    app = QtWidgets.QApplication(sys.argv)
    gui = DegeneracyGui()
    gui.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

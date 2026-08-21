#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
谱图查看器（Spectrum Viewer）

功能：
  1. 打开谱图文件（两列文本：波长、强度），在绘图区显示谱图曲线
  2. 可同时打开多个谱图；所有"已勾选"谱图的强度自动累加，绘制累加曲线（Σ）
  3. 左侧复选框控制每个谱图 / 累加谱的显示与隐藏
  4. 支持鼠标滚轮缩放、左键拖动平移、右键框选放大，
     工具栏与快捷键提供放大 / 缩小 / 适应窗口

运行方式（使用已创建的 venv，不会污染系统环境）：
    /home/wy/work/spec-env/bin/python spectrum_viewer.py

依赖：PySide6、pyqtgraph、numpy（均已安装到 spec-env 的 venv 中）
"""

import os
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# 曲线配色（可循环复用）
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
]
SUM_COLOR = "#111111"          # 累加谱颜色
SUM_WIDTH = 2.5                # 累加谱线宽
LINE_WIDTH = 1.5               # 单条谱线宽


def load_spectrum_file(path):
    """读取两列谱图文件（波长、强度），返回 (x, y) numpy 数组。"""
    # 自动识别分隔符：逗号 / 分号 / 制表符或空格
    delim = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.strip()
            if not t or t.startswith(("#", "%", "//")):
                continue
            if "," in t and " " not in t and "\t" not in t:
                delim = ","
            elif ";" in t:
                delim = ";"
            break

    arr = np.loadtxt(path, delimiter=delim, dtype=float, comments="#")
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("文件需要至少两列数据（第一列波长，第二列强度）")
    x, y = arr[:, 0], arr[:, 1]
    # 去掉 NaN / 无穷值
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2:
        raise ValueError("文件中的有效数据点不足")
    # 保证按波长升序排列（累加与插值需要）
    order = np.argsort(x)
    return x[order], y[order]


class SpectrumViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("谱图查看器")
        self.resize(1200, 720)

        self.spectra = []          # 已打开的谱图列表（dict）
        self.sum_item = None       # 累加谱曲线项
        self.last_dir = os.path.abspath(".")
        self.show_sum = True
        self._last_sum = None      # 最近一次累加结果 (x, y)

        self._init_ui()
        self._setup_shortcuts()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _init_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_list_panel())
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 940])
        self.setCentralWidget(splitter)

        self.status_message = QLabel("就绪")
        self.statusBar().addWidget(self.status_message, 1)
        self.status_hint = QLabel("滚轮缩放 · 左键拖动平移 · 右键框选放大 · 按钮放大/缩小/适应")
        self.statusBar().addPermanentWidget(self.status_hint)

    def _build_list_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)

        title = QLabel("谱图列表")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        layout.addWidget(title)

        btn_open = QPushButton("打开文件…")
        btn_open.setToolTip("打开谱图文件（可多选，Ctrl+O）")
        btn_open.clicked.connect(self.open_files)
        layout.addWidget(btn_open)

        btn_clear = QPushButton("清空全部")
        btn_clear.setToolTip("移除所有已打开的谱图")
        btn_clear.clicked.connect(self.clear_all)
        layout.addWidget(btn_clear)

        # 谱图复选框列表（放在滚动区域内）
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(2)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.list_container)
        layout.addWidget(scroll, 1)

        layout.addWidget(QLabel("☑ 显示  ·  ✕ 移除"))
        return panel

    def _build_plot_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)

        # 缩放工具栏
        toolbar = QHBoxLayout()
        btn_in = QPushButton("放大")
        btn_out = QPushButton("缩小")
        btn_fit = QPushButton("适应窗口")
        btn_in.clicked.connect(lambda: self.zoom(0.8))
        btn_out.clicked.connect(lambda: self.zoom(1.25))
        btn_fit.clicked.connect(self.fit_view)
        for b in (btn_in, btn_out, btn_fit):
            b.setMinimumWidth(84)
        toolbar.addWidget(btn_in)
        toolbar.addWidget(btn_out)
        toolbar.addWidget(btn_fit)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        # 绘图区
        pg.setConfigOptions(antialias=True)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("w")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "波长", units="nm")
        self.plot.setLabel("left", "强度")
        self.plot.setMouseEnabled(x=True, y=True)
        self.plot.setClipToView(True)          # 视口裁剪，提高性能
        self.plot.setDownsampling(auto=True)   # 数据量大时自动降采样
        self.vb = self.plot.getViewBox()
        layout.addWidget(self.plot, 1)

        # 图例
        self.legend = self.plot.addLegend(offset=(10, 10))

        # 累加谱曲线（固定存在，数据随勾选状态更新）
        self.sum_item = pg.PlotDataItem(
            pen=pg.mkPen(color=SUM_COLOR, width=SUM_WIDTH),
            name="累加谱 Σ",
        )
        self.plot.addItem(self.sum_item)

        # 鼠标位置读数（吸附到最近数据点）
        self.mouse_label = QLabel("x = –   y = –")
        layout.addWidget(self.mouse_label)
        self.plot.scene().sigMouseMoved.connect(self._on_mouse_moved)
        return panel

    def _setup_shortcuts(self):
        def sc(seq, fn):
            QShortcut(QKeySequence(seq), self, activated=fn)

        sc("Ctrl+O", self.open_files)
        sc("+", lambda: self.zoom(0.8))
        sc("=", lambda: self.zoom(0.8))
        sc("-", lambda: self.zoom(1.25))
        sc("F", self.fit_view)

    # ------------------------------------------------------------------
    # 数据加载
    # ------------------------------------------------------------------
    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "打开谱图文件",
            self.last_dir,
            "谱图文件 (*.txt *.dat *.csv);;所有文件 (*)",
        )
        if not paths:
            return
        self.last_dir = os.path.dirname(paths[0])

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for path in paths:
                self.add_file(path)
        finally:
            QApplication.restoreOverrideCursor()

    def add_file(self, path):
        norm = os.path.normpath(os.path.abspath(path))
        if any(s["path"] == norm for s in self.spectra):
            self.status_message.setText(f"已忽略重复文件：{os.path.basename(path)}")
            return
        try:
            x, y = load_spectrum_file(norm)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"无法读取 {path}\n\n{e}")
            return

        color = PALETTE[len(self.spectra) % len(PALETTE)]
        item = pg.PlotDataItem(
            x=x, y=y,
            pen=pg.mkPen(color=color, width=LINE_WIDTH),
            name=os.path.basename(norm),
        )
        self.plot.addItem(item)
        self.spectra.append({
            "path": norm,
            "name": os.path.basename(norm),
            "color": color,
            "x": x,
            "y": y,
            "checked": True,
            "item": item,
        })
        self._rebuild_list()
        self._update_plot()
        self.status_message.setText(f"已加载：{os.path.basename(norm)}（共 {len(self.spectra)} 个）")

    def remove_spectrum(self, spec):
        self.plot.removeItem(spec["item"])
        self.spectra.remove(spec)
        self._rebuild_list()
        self._update_plot()
        self.status_message.setText(f"已移除：{spec['name']}")

    def clear_all(self):
        if not self.spectra:
            return
        for s in self.spectra:
            self.plot.removeItem(s["item"])
        self.spectra.clear()
        self._last_sum = None
        self._rebuild_list()
        self._update_plot()
        self.status_message.setText("已清空全部谱图")

    # ------------------------------------------------------------------
    # 复选框列表
    # ------------------------------------------------------------------
    def _rebuild_list(self):
        # 清空旧条目
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        for spec in self.spectra:
            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(4)

            cb = QCheckBox()
            cb.setChecked(spec["checked"])
            cb.setToolTip("勾选显示，取消勾选隐藏")
            cb.stateChanged.connect(
                lambda state, s=spec: self._on_toggle(s, state))

            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(
                f"background: {spec['color']}; border: 1px solid #999;")

            name = QLabel(spec["name"])
            name.setToolTip(spec["path"])

            btn_del = QPushButton("✕")
            btn_del.setFixedSize(22, 22)
            btn_del.setToolTip("移除该谱图")
            btn_del.clicked.connect(lambda _=False, s=spec: self.remove_spectrum(s))

            h.addWidget(cb)
            h.addWidget(swatch)
            h.addWidget(name, 1)
            h.addWidget(btn_del)
            self.list_layout.addWidget(row)

        if self.spectra:
            self.sum_cb = QCheckBox("累加谱（已勾选谱图强度之和）")
            self.sum_cb.setChecked(self.show_sum)
            self.sum_cb.setToolTip("勾选显示累加曲线；累加值 = 所有已勾选谱图强度之和")
            self.sum_cb.stateChanged.connect(self._on_toggle_sum)
            self.list_layout.addWidget(self.sum_cb)

        self.list_layout.addStretch(1)

    # ------------------------------------------------------------------
    # 显示 / 累加逻辑
    # ------------------------------------------------------------------
    def _on_toggle(self, spec, state):
        spec["checked"] = state != Qt.Unchecked
        self._update_plot()

    def _on_toggle_sum(self, state):
        self.show_sum = state != Qt.Unchecked
        self._update_plot()

    def _compute_sum(self):
        """累加所有已勾选谱图的强度。波长按第一张谱图的 x 对齐（必要时插值）。"""
        checked = [s for s in self.spectra if s["checked"]]
        if not checked:
            return None
        base_x = checked[0]["x"]
        total = np.zeros(len(base_x), dtype=float)
        for s in checked:
            if len(s["x"]) == len(base_x) and np.array_equal(s["x"], base_x):
                total += s["y"]
            else:
                total += np.interp(base_x, s["x"], s["y"])
        return base_x, total

    def _update_plot(self):
        # 单条谱图曲线的显示 / 隐藏
        for s in self.spectra:
            s["item"].setVisible(s["checked"])

        # 累加曲线
        self._last_sum = self._compute_sum()
        if self.show_sum and self._last_sum is not None:
            bx, by = self._last_sum
            self.sum_item.setData(bx, by)
            self.sum_item.setVisible(True)
        else:
            self.sum_item.setVisible(False)

        # 重建图例（只显示当前可见的曲线）
        self.legend.clear()
        for s in self.spectra:
            if s["checked"]:
                self.legend.addItem(s["item"], s["name"])
        if self.sum_item.isVisible():
            self.legend.addItem(self.sum_item, "累加谱 Σ")

        self.status_message.setText(
            f"已打开 {len(self.spectra)} 个谱图；累加谱 = {sum(1 for s in self.spectra if s['checked'])} 个已勾选谱图强度之和")

    # ------------------------------------------------------------------
    # 缩放 / 平移
    # ------------------------------------------------------------------
    def zoom(self, factor):
        """factor < 1 放大，factor > 1 缩小（以视图中心为基准）。"""
        rect = self.vb.viewRect()
        if rect is None:
            return
        self.vb.scaleBy((factor, factor), center=rect.center())

    def fit_view(self):
        xs, ys = [], []
        for s in self.spectra:
            if s["checked"]:
                xs.append(s["x"])
                ys.append(s["y"])
        if self.sum_item.isVisible() and self._last_sum is not None:
            bx, by = self._last_sum
            xs.append(bx)
            ys.append(by)
        if not xs:
            return
        xmin = min(x.min() for x in xs)
        xmax = max(x.max() for x in xs)
        ymin = min(y.min() for y in ys)
        ymax = max(y.max() for y in ys)
        if xmax <= xmin:
            xmax = xmin + 1
        if ymax <= ymin:
            ymax = ymin + 1
        padx = (xmax - xmin) * 0.02
        pady = (ymax - ymin) * 0.02
        self.vb.setRange(
            xRange=(xmin - padx, xmax + padx),
            yRange=(ymin - pady, ymax + pady),
            padding=0,
        )

    # ------------------------------------------------------------------
    # 鼠标读数（吸附到最近数据点）
    # ------------------------------------------------------------------
    def _on_mouse_moved(self, pos):
        if not self.spectra or not self.plot.sceneBoundingRect().contains(pos):
            return
        p = self.vb.mapSceneToView(pos)
        # 在累加基线上找最近点（数据为等间距时足够精确）
        base_x = self.spectra[0]["x"]
        if len(base_x) == 0:
            return
        idx = np.searchsorted(base_x, p.x())
        idx = min(max(idx, 0), len(base_x) - 1)
        if idx > 0 and abs(base_x[idx - 1] - p.x()) < abs(base_x[idx] - p.x()):
            idx -= 1
        xv = float(base_x[idx])
        yv = 0.0
        for s in self.spectra:
            if not s["checked"]:
                continue
            j = np.searchsorted(s["x"], xv)
            j = min(max(j, 0), len(s["x"]) - 1)
            yv += float(s["y"][j])
        self.mouse_label.setText(f"x = {xv:.4f} nm   y = {yv:.1f}")


def main():
    app = QApplication(sys.argv)
    win = SpectrumViewer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

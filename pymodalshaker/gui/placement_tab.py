# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalshaker authors
# This file is part of pymodalshaker; see the LICENSE file for the full GPL v3 terms.

"""Sensor Placement tab (tab 0, Tools menu): estimate good sensor places on an FE model before the test, look at
them, and move, add or delete them. The FE model is the one of the Mode Shapes tab. The methods are in
``placement.py``."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton,
                               QSlider, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import fe, placement
from ..placement import NORMAL, TRIAX, Spot
from . import view3d
from .colors import C
from .modal_fit import _Cancelled, _FillButton, _Job
from .sensor_table import History, SensorTable
from .view3d import LINES, POINTS, TRIANGLES, View3D

NUM, NODE, DIR, KEEP, SHARE = range(5)                          # columns of the sensor table

HELP = """<p><b>Colour grid (AutoMAC)</b><br>Can your sensors tell two modes apart? Each cell compares two modes using only what
the sensors see: <b>1</b> (yellow) = they look the same, <b>0</b> (dark) = clearly different. The diagonal is each mode with
itself, always 1. <b>You want everything else dark.</b></p>
<p><b>Max. AutoMAC curve</b><br>The worst cell off the diagonal, for different numbers of sensors. Lower is better; where it
gets flat, more sensors hardly help. Red diamond: your sensors now. Dashed line: the number set on the left.</p>
<p><b>Colours on the model (benefit map)</b><br>Where one more sensor would help: yellow = most, dark = little. In the
<i>FE mode</i> display they show how much the mode moves instead.</p>"""


class PlacementTab(QWidget):
    show_shapes = Signal()                              # the sensors were handed to the Mode Shapes tab

    def __init__(self, shapes, parent=None):
        """shapes: the Mode Shapes tab. It reads the FE files and holds the model for both."""
        super().__init__(parent)
        self.shapes = shapes
        self.model: Optional[fe.FEModel] = None
        self.spots: List[Spot] = []
        self.target: List[int] = []                     # FE modes to measure
        self.excluded = np.zeros(0, bool)               # nodes that cannot carry a sensor
        self.quality: Optional[placement.Quality] = None
        self.plan: Optional[placement.Plan] = None
        self._phi = self._normals = None
        self._pick = np.zeros(0, int)
        self._note = ""
        self._job: Optional[_Job] = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self.view: Optional[View3D] = None
        self.history = History()

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(1, 1)
        split.setSizes([370, 1030])
        QVBoxLayout(self).addWidget(split)
        self.setAcceptDrops(True)
        self._tick_boxes()
        shapes.model_changed.connect(self._model_changed)
        shapes.loading.connect(self._loading)
        shapes.load_progress.connect(self.b_fe.set_progress)
        self._model_changed()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _row(*widgets) -> QHBoxLayout:
        h = QHBoxLayout()
        h.setSpacing(5)
        for w in widgets:
            h.addWidget(QLabel(w) if isinstance(w, str) else w)
        return h

    @staticmethod
    def _table(headers) -> QTableWidget:
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(24)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        return t

    def _build_left(self) -> QWidget:
        self.b_fe = _FillButton("Open FE result…")
        self.b_fe.setToolTip("Mesh and mode shapes from a MED file (.rmed, .med) of Code_Aster / Salome-Meca, or drop it "
                             "here.\nThe model is shared with tab 6.")
        self.b_fe.clicked.connect(lambda: self.shapes._browse_fe(self))
        self.b_modes = QPushButton("Add FE modes…")
        self.b_modes.setToolTip("Mode shapes of this mesh from another file")
        self.b_modes.clicked.connect(lambda: self.shapes._browse_modes(self))
        self.info = QLabel(wordWrap=True)

        self.t_modes = t = self._table(["FE", "f (Hz)"])
        t.setToolTip("Tick the modes the test has to measure")
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        t.itemChanged.connect(self._mode_ticked)
        t.itemSelectionChanged.connect(self._mode_selected)
        self.e_modes = QLineEdit()
        self.e_modes.setPlaceholderText("7-14")
        self.e_modes.editingFinished.connect(self._modes_typed)
        elastic = QPushButton("All elastic")
        elastic.clicked.connect(lambda: self._set_target(range(fe.rigid_body_modes(self.model.freqs),
                                                               len(self.model.freqs))))

        self.count = QSpinBox()
        self.count.setRange(1, 999)
        self.count.setToolTip("All sensors, the kept ones included. At least as many measured directions as modes;\n"
                              "about 1.5 times as many is a good start. The curve on the right shows what more would give.")
        self.count.valueChanged.connect(self._draw_curve)
        self.direction = QComboBox()
        self.direction.addItems(["Along the surface normal", "Global X", "Global Y", "Global Z", placement.BEST,
                                 "Triaxial"])
        self.direction.setToolTip("What the sensors measure. 'Best of X, Y, Z' chooses one axis for every place.")
        self.direction.currentIndexChanged.connect(lambda: self._draw())
        self.where = QComboBox()
        self.where.setToolTip("Where sensors can be mounted: the whole surface or a group of the FE model")
        self.where.currentIndexChanged.connect(lambda: self._draw())
        self.distance = QDoubleSpinBox(decimals=1, suffix=" % of size")
        self.distance.setRange(0, 50)
        self.distance.setValue(5)
        self.distance.setToolTip("Smallest distance between two sensors, in percent of the model size")
        self.method = QComboBox()
        self.method.addItems(list(placement.METHODS))
        for i, k in enumerate(placement.METHODS.values()):
            self.method.setItemData(i, placement.METHOD_TIPS[k], Qt.ToolTipRole)
        self.method.setToolTip("<br>".join(f"<b>{n}</b>: {placement.METHOD_TIPS[k]}" for n, k in placement.METHODS.items()))
        self.b_run = _FillButton("Estimate sensor locations", "QPushButton { padding: 6px; font-weight: bold } ",
                                 "QPushButton:enabled", filled=True)
        self.b_run.setToolTip("Sensors with a tick at 'Keep' stay; the others are placed anew. Click again to stop.")
        self.b_run.clicked.connect(self._estimate)

        self.t_spots = t = SensorTable(["No.", "FE node", "Measures", "Keep", "Weight"], self._places)
        for c, tip in ((NUM, "Drag a row to give the sensor another number"),
                       (NODE, "Type another node number, or drag the sensor on the model"),
                       (KEEP, "The estimation does not change this sensor. Ticked when you add or move it yourself."),
                       (SHARE, "How much depends on this sensor: 1 = the modes cannot be told apart without it, "
                               "near 0 = it adds little")):
            t.horizontalHeaderItem(c).setToolTip(tip)
        t.horizontalHeader().setSectionResizeMode(DIR, QHeaderView.Stretch)
        t.itemChanged.connect(self._spot_edited)
        t.itemSelectionChanged.connect(self._draw)
        t.remove.connect(self._delete)
        t.reordered.connect(self._reorder)
        t.undo.connect(self._undo)
        t.ordering.connect(self._order_mode)
        t.install(self)
        self.b_add = QPushButton("Add by click")
        self.b_add.setCheckable(True)
        self.b_add.setToolTip("Click on the model to add sensors")
        self.b_add.toggled.connect(self._add_mode)
        self.b_not = QPushButton("Not here")
        self.b_not.setToolTip("Nothing can be mounted there: delete the selected sensors and keep the estimation away from\n"
                              "these places (within the smallest distance)")
        self.b_not.clicked.connect(self._exclude)
        self.b_allow = QPushButton()
        self.b_allow.setFlat(True)
        self.b_allow.setToolTip("Allow the excluded places again")
        self.b_allow.clicked.connect(self._allow)
        self.b_use = QPushButton("Use in tab 6 →")
        self.b_use.setToolTip("Take these sensors over as the test nodes of the Mode Shapes tab")
        self.b_use.clicked.connect(self._use)
        self.b_csv = QPushButton("💾 Save list…")
        self.b_csv.setToolTip("Node numbers, coordinates and directions as CSV")
        self.b_csv.clicked.connect(self._save)
        self.note = QLabel(wordWrap=True)

        form = QFormLayout()
        form.setVerticalSpacing(5)
        form.addRow("Sensors", self.count)
        form.addRow("Measure", self.direction)
        form.addRow("Place on", self.where)
        form.addRow("Distance ≥", self.distance)
        form.addRow("Method", self.method)
        top = QWidget()
        v = QVBoxLayout(top)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(QLabel("<b>1 · FE model</b>"))
        v.addLayout(self._row(self.b_fe, self.b_modes))
        v.addWidget(self.info)
        v.addWidget(QLabel("<b>2 · Modes to measure</b>"))
        v.addWidget(self.t_modes, 1)
        v.addLayout(self._row(self.e_modes, elastic))
        low = QWidget()
        v = QVBoxLayout(low)
        v.setContentsMargins(0, 0, 4, 0)
        v.addWidget(QLabel("<b>3 · Estimate</b>"))
        v.addLayout(form)
        v.addWidget(self.b_run)
        v.addWidget(self.note)
        v.addLayout(self.t_spots.heading("<b>4 · Adjust</b>"))
        v.addWidget(self.t_spots, 1)
        v.addWidget(self.b_allow)
        v.addLayout(self._row(self.b_add, self.b_not))
        v.addLayout(self._row(self.b_use, self.b_csv))
        self._steps = (elastic, self.e_modes, self.t_modes, self.count, self.direction, self.where, self.distance,
                       self.method, self.b_run, self.b_add)
        s = QSplitter(Qt.Vertical)
        s.setChildrenCollapsible(False)
        s.addWidget(top)
        s.addWidget(low)
        s.setSizes([260, 520])
        s.setMinimumWidth(350)
        return s

    def _build_right(self) -> QWidget:
        self.display = QButtonGroup(self)
        h = QHBoxLayout()
        h.setSpacing(0)
        for k, (text, tip) in enumerate((("Sensors", "The sensors with their directions"),
                                         ("FE mode", "The selected FE mode, with the sensors on it"))):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setStyleSheet("QPushButton:checked { background: palette(highlight); color: palette(highlighted-text) } "
                            "QPushButton { padding: 4px 12px }")
            self.display.addButton(b, k)
            h.addWidget(b)
        self.display.button(0).setChecked(True)
        self.display.idClicked.connect(self._display_changed)
        self.benefit = QCheckBox("Benefit map")
        self.benefit.setChecked(True)
        self.benefit.setToolTip("Colour of the surface: how much one more sensor would add there (yellow = most)")
        self.benefit.toggled.connect(self._draw)
        self.amp = QSlider(Qt.Horizontal)
        self.amp.setRange(1, 50)
        self.amp.setValue(12)
        self.amp.setFixedWidth(110)
        self.amp.setToolTip("Largest displacement of the FE mode, in percent of the model size")
        self.amp.valueChanged.connect(self._draw)
        b_view = QPushButton("View")
        m = QMenu(b_view)
        for text, key in (("Fit", None), ("Isometric", "iso"), ("From +X", "X"), ("From −X", "-X"), ("From +Y", "Y"),
                          ("From −Y", "-Y"), ("From +Z", "Z"), ("From −Z", "-Z")):
            m.addAction(text, lambda k=key: self.view and (self.view.look(k) if k else self.view.fit()))
        b_view.setMenu(m)
        h.addSpacing(10)
        h.addWidget(self.benefit)
        h.addSpacing(10)
        self.amp_label = QLabel("Amplitude ")
        h.addWidget(self.amp_label)
        h.addWidget(self.amp)
        for x in (self.amp_label, self.amp):
            x.hide()
        h.addStretch(1)
        b_help = QPushButton("What am I looking at?")
        b_help.clicked.connect(lambda: self._explain(b_help))
        h.addWidget(b_help)
        h.addWidget(b_view)

        def plot(left, bottom):
            p = pg.PlotWidget()
            p.setMenuEnabled(False)
            p.setMouseEnabled(False, False)
            p.hideButtons()
            p.setLabel("left", left)
            p.setLabel("bottom", bottom)
            return p
        self.p_mac = plot("FE mode", "FE mode")
        self.p_mac.setToolTip("AutoMAC of the FE modes at the sensors. Off the diagonal it should be small: a large value means "
                              "that the test cannot tell these two modes apart.")
        self.mac_img = pg.ImageItem(axisOrder="row-major")
        self.p_mac.addItem(self.mac_img)
        self.mac_text: List[pg.TextItem] = []
        self.p_num = plot("Max. AutoMAC", "Number of sensors")
        self.p_num.getAxis("left").enableAutoSIPrefix(False)
        self.p_num.setToolTip("Largest off-diagonal AutoMAC: what the same method reaches with other numbers of sensors. Click to choose a number.")
        self.p_num.showGrid(x=True, y=True, alpha=0.3)
        self.curve = self.p_num.plot([], [], pen=pg.mkPen(C.blue, width=2), symbol="o", symbolSize=6,
                                     symbolBrush=pg.mkBrush(C.blue), symbolPen=None)
        self.now = self.p_num.plot([], [], pen=None, symbol="d", symbolSize=13, symbolBrush=pg.mkBrush(C.red),
                                   symbolPen=None)
        self.at = pg.InfiniteLine(angle=90, pen=pg.mkPen(C.gray, style=Qt.DashLine))
        self.p_num.addItem(self.at)
        self.p_num.scene().sigMouseClicked.connect(self._curve_clicked)
        self.verdict = QLabel(wordWrap=True)
        side = QWidget()
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.verdict)
        v.addWidget(self.p_mac, 3)
        v.addWidget(self.p_num, 2)
        self.side = side
        box = QWidget()
        self.view_lay = QVBoxLayout(box)
        self.view_lay.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(box)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setSizes([680, 350])
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 0, 0)
        v.addLayout(h)
        v.addWidget(split, 1)
        return w

    def _explain(self, button: QPushButton):
        """Short help on the plots, closed by the next click."""
        box = QFrame(self, Qt.Popup)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.setFrameShape(QFrame.StyledPanel)
        text = QLabel(HELP, wordWrap=True)
        text.setFixedWidth(390)
        v = QVBoxLayout(box)
        v.setContentsMargins(14, 10, 14, 10)
        v.addWidget(text)
        box.adjustSize()
        y = button.mapToGlobal(button.rect().bottomLeft()).y() + 4      # beside the plots, not on them
        box.move(self.side.mapToGlobal(self.side.rect().topLeft()).x() - box.width() - 8, y)
        box.show()

    # ------------------------------------------------------------------ events
    def showEvent(self, ev):
        super().showEvent(ev)
        if self.view is None and not self.view_lay.count():
            if view3d.available():
                self.view = View3D()
                self.view.empty = ("Open an FE result with mode shapes (.rmed), or drop it here.\n\nThe wizard then finds "
                                   "places where few sensors tell the modes apart.")
                self.view.clicked.connect(self._clicked)
                self.view.grabbed.connect(self._grabbed)
                self.view.tapped.connect(self._tapped)
                self.view.finished.connect(lambda: self.t_spots.a_click.setChecked(False))
                self.view.undone.connect(self.t_spots.untap)
                self.t_spots.install_view(self.view)
                self.view.moved.connect(self._moved)
                self.view.dropped.connect(lambda: self._changed())
                self.view_lay.addWidget(self.view)
                if self.model is not None:
                    self.view.set_bounds(self.model.points)
            else:
                self.view_lay.addWidget(QLabel("The 3-D view needs OpenGL, which this computer does not offer.\n"
                                               "The estimation still works.", alignment=Qt.AlignCenter))
        self._draw()
        self._play()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        if self.view is not None:
            self.view.play(False)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QEvent.PaletteChange and hasattr(self, "p_num"):
            self._tick_boxes()
            QTimer.singleShot(0, self._show_quality)
            QTimer.singleShot(0, self._draw)

    def _tick_boxes(self):
        for t in (self.t_modes, self.t_spots):          # see ModeShapesTab._tick_boxes
            p = QPalette()
            if C.dark:
                p.setColor(QPalette.Window, QColor("#9aa0a8"))
            t.setPalette(p)

    def dragEnterEvent(self, ev):
        if any(u.toLocalFile().lower().endswith((".rmed", ".med", ".mmed")) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        path = ev.mimeData().urls()[0].toLocalFile()
        QTimer.singleShot(0, lambda: self.shapes.open_fe(path))

    def shutdown(self):
        self._stop()
        self._pool.waitForDone(5000)
        if self.view is not None:
            self.view.release()

    # ------------------------------------------------------------------ FE model
    def _loading(self, on: bool):
        for b in (self.b_fe, self.b_modes):
            b.setEnabled(not on)
        self.b_fe.start() if on else self.b_fe.finish()

    def _model_changed(self):
        """The Mode Shapes tab has another model, or its modes or normals changed."""
        m = self.shapes.model
        new = m is not self.model
        self._stop()
        self.model, self._note = m, ""
        ready = m is not None and m.phi is not None
        if new:
            self.spots, self.plan, self._phi = [], None, None
            self.excluded = np.zeros(len(m.points) if m is not None else 0, bool)
            self.where.blockSignals(True)
            self.where.clear()
            self.where.addItem("Whole surface")
            for name, nodes in (m.groups.items() if m is not None else ()):
                self.where.addItem(f"Group {name}: {len(nodes)}", name)
            self.where.blockSignals(False)
            if self.view is not None and m is not None:
                self.view.set_bounds(m.points)
        self._normals = m.surface.normals(m.points) if m is not None else None
        if m is not None and not len(m.surface.tris) and self.direction.currentIndex() == 0:
            self.direction.setCurrentIndex(4)           # beams have no surface normal
        for w in self._steps:
            w.setEnabled(ready)
        self.b_modes.setVisible(m is not None and m.phi is None)
        if m is None:
            text = "Open an FE result with mode shapes. If tab 6 has one, it is used here as well."
        else:
            text = (f"<b>{os.path.basename(m.path)}</b> · {len(m.points):,} nodes · "
                    + (f"{len(m.freqs)} modes" if ready else f"<span style='color:{C.orange}'>no mode shapes</span>"))
        self.info.setText(text)
        r = fe.rigid_body_modes(m.freqs) if ready else 0
        if new or not ready or (self.target and self.target[-1] >= len(m.freqs)) or not self.target:
            self._set_target(range(r, min(len(m.freqs), r + 10)) if ready else [])
        else:
            self._set_target(self.target)
        if new:                                         # nothing to go back to
            self.history.clear()
            self._record()

    # ------------------------------------------------------------------ target modes
    def _set_target(self, modes):
        old = len(self.target)
        self.target = sorted(modes)
        m = self.model
        self.plan = None                                # its curve belongs to the previous modes
        t = self.t_modes
        row = t.currentRow()
        t.blockSignals(True)
        n = len(m.freqs) if m is not None and m.phi is not None else 0
        t.setRowCount(n)
        for r in range(n):
            for c, text in enumerate((str(r + 1), f"{abs(m.freqs[r]):.2f}")):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                if c == 0:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                    it.setCheckState(Qt.Checked if r in self.target else Qt.Unchecked)
                t.setItem(r, c, it)
        if n:
            row = row if 0 <= row < n else (self.target or [0])[0]
            t.setCurrentCell(row, 1)
            t.selectRow(row)
            t.scrollToItem(t.item(row, 0))
        t.blockSignals(False)
        self.e_modes.setText(fe.format_modes(self.target))
        self._phi = None
        if n and self.target:
            use = np.flatnonzero(m.on_surface) if m.on_surface.any() else np.arange(len(m.points))
            self._phi = placement.unit_modes(m.phi[self.target], use)
        if len(self.target) != old and self.target and not self.spots:
            self.count.setValue(int(np.ceil(1.5 * len(self.target))))
        self._changed()

    def _mode_ticked(self, it: QTableWidgetItem):
        if it.column() == 0:
            self._set_target([r for r in range(self.t_modes.rowCount())
                              if self.t_modes.item(r, 0).checkState() == Qt.Checked])

    def _modes_typed(self):
        text = self.e_modes.text().replace("–", "-")
        if self.model is None or text == fe.format_modes(self.target).replace("–", "-"):
            return
        try:
            self._set_target(fe.parse_modes(text, len(self.model.freqs)))
        except ValueError as e:
            self._message(str(e), C.red)

    def _mode_selected(self):
        if self.t_modes.hasFocus() and self.display.checkedId() == 0:
            self.display.button(1).setChecked(True)
            self._play()
        self._draw()

    # ------------------------------------------------------------------ estimation
    def _direction(self) -> str:
        return (NORMAL, "X", "Y", "Z", placement.BEST, TRIAX)[self.direction.currentIndex()]

    def _candidates(self) -> np.ndarray:
        m = self.model
        ok = ~self.excluded & (m.on_surface if m.on_surface.any() else True)
        name = self.where.currentData()
        if name:
            inside = np.zeros(len(ok), bool)
            inside[m.groups[name]] = True
            ok &= inside
        return np.flatnonzero(ok)

    def _stop(self):
        if self._job is not None:
            self._job.cancel = True
            self._job = None
            self.b_run.finish()

    def _estimate(self):
        if self._job is not None:
            self._stop()
            return
        if self._phi is None:
            self._message("Tick at least one mode to measure.", C.red)
            return
        m = self.model
        self._job = job = _Job(placement.estimate, dict(
            points=m.points, normals=self._normals, phi=self._phi, freqs=m.freqs[self.target],
            candidates=self._candidates(), count=self.count.value(), direction=self._direction(),
            method=placement.METHODS[self.method.currentText()], distance=self.distance.value() / 100 * m.size,
            keep=[Spot(s.node, s.direction, True) for s in self.spots if s.keep]))
        job.signals.progress.connect(self._progress, Qt.QueuedConnection)
        job.signals.done.connect(self._estimated, Qt.QueuedConnection)
        self.b_run.start()
        self._pool.start(job)

    def _progress(self, x: float):
        if self._job is not None and self.sender() is self._job.signals:
            self.b_run.set_progress(x)

    def _estimated(self, res):
        if self._job is None or self.sender() is not self._job.signals:
            return                                      # stopped, or for another model
        self._job = None
        self.b_run.finish()
        if isinstance(res, _Cancelled):
            return
        if isinstance(res, Exception):
            self._message(str(res), C.red)
            return
        self.plan, self.spots = res, list(res.spots)
        self.t_spots.clearSelection()
        self.t_spots.a_click.setChecked(False)
        self.b_add.setChecked(False)
        self.display.button(0).setChecked(True)
        self._play()
        self._changed(note=res.note)

    def _message(self, text: str, color: str = ""):
        self.note.setText(f"<span style='color:{color or C.orange}'>{text}</span>" if text else "")
        self.note.setVisible(bool(text))

    # ------------------------------------------------------------------ adjusting
    def _changed(self, note: str = ""):
        """Sensors or target modes changed."""
        self._stop()                                    # its kept sensors are outdated
        self.quality = None
        if self._phi is not None and self.spots:
            self.quality = placement.quality(placement.rows(self._phi, self.spots, self._normals))
        self._message(note)
        self._record()
        self._fill_spots()
        self._show_quality()
        self._draw()

    def _record(self):
        if self.view is None or not self.view.dragging:         # a drag is one step
            self.history.record(([(s.node, s.direction, s.keep) for s in self.spots], self.excluded.tobytes()),
                                ([replace(s) for s in self.spots], self.excluded.copy()))
        self.t_spots.set_history(self.history)

    def _undo(self, back: bool):
        state = self.history.step(back)
        if state is not None:
            self.t_spots.a_click.setChecked(False)
            self.t_spots.clearSelection()
            self.spots, self.excluded = [replace(s) for s in state[0]], state[1].copy()
            self._changed()

    def _places(self) -> np.ndarray:
        return self.model.points[[s.node for s in self.spots]] if self.spots else np.zeros((0, 3))

    def _reorder(self, order: List[int], rows: List[int]):
        self.spots = [self.spots[r] for r in order]
        self._changed()
        self.t_spots.select(rows)

    def _order_mode(self, on: bool):
        """Number the sensors by clicking on them."""
        if on:
            self.b_add.setChecked(False)
            self.display.button(0).setChecked(True)
            self._play()
            if self.view is not None:
                self.view.setFocus()                    # for Esc and Backspace
        self._draw()

    def _tapped(self, r: int):
        if self.t_spots.a_click.isChecked():
            self.t_spots.tapped(r)

    def _fill_spots(self):
        t, chosen = self.t_spots, self.t_spots.chosen()
        t.blockSignals(True)
        t.setRowCount(len(self.spots))
        for r, s in enumerate(self.spots):
            share = f"{self.quality.share[r]:.2f}" if self.quality is not None else ""
            for c, text in ((NUM, str(r + 1)), (NODE, str(self.model.ids[s.node])), (KEEP, ""), (SHARE, share)):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                if c != NODE:
                    it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable
                                | (Qt.ItemIsUserCheckable if c == KEEP else Qt.NoItemFlags))
                if c == KEEP:
                    it.setCheckState(Qt.Checked if s.keep else Qt.Unchecked)
                t.setItem(r, c, it)
            box = t.cellWidget(r, DIR)
            if box is None:
                box = QComboBox()
                box.addItems(placement.DIRECTIONS)
                box.setFocusPolicy(Qt.StrongFocus)
                box.installEventFilter(t)
                box.activated.connect(lambda _, b=box: self._direction_chosen(b))
                t.setCellWidget(r, DIR, box)
            box.setCurrentText(s.direction)
        t.select(chosen)
        t.blockSignals(False)
        t.refresh()
        n = int(self.excluded.sum())
        self.b_allow.setText(f"{n} node(s) excluded · allow again")
        self.b_allow.setVisible(n > 0)
        for b in (self.b_use, self.b_csv):
            b.setEnabled(bool(self.spots))

    def _direction_chosen(self, box: QComboBox):
        r = next(r for r in range(self.t_spots.rowCount()) if self.t_spots.cellWidget(r, DIR) is box)
        s = self.spots[r]
        if box.currentText() == NORMAL and not np.linalg.norm(self._normals[s.node]) > 0:
            box.setCurrentText(s.direction)
            self._message("There is no surface normal at this node.")
            return
        s.direction, s.keep = box.currentText(), True
        self._changed()

    def _spot_edited(self, it: QTableWidgetItem):
        s, note = self.spots[it.row()], ""
        if it.column() == KEEP:
            s.keep = it.checkState() == Qt.Checked
            self._record()
            return
        if it.column() != NODE:
            return
        try:
            k = self.model.index(int(it.text()))
        except ValueError:
            k = -1
        if k < 0:
            note = f"The mesh has no node {it.text()}."
        elif any(q.node == k for q in self.spots if q is not s):
            note = f"There is a sensor at node {it.text()} already."
        else:
            self._put(s, k)
        QTimer.singleShot(0, lambda: self._changed(note))       # the cell editor is still open now

    def _put(self, s: Spot, node: int):
        s.node, s.keep = int(node), True
        if s.direction == NORMAL and not np.linalg.norm(self._normals[node]) > 0:
            s.direction = TRIAX

    def _add_mode(self, on: bool):
        if on:
            self.t_spots.a_click.setChecked(False)
            self.display.button(0).setChecked(True)
            self._play()
        self._draw()

    def _clicked(self, k: int):
        """A click on the mesh, not on a sensor."""
        node = int(self._pick[k])
        if not self.b_add.isChecked() or any(s.node == node for s in self.spots):
            return
        d = self._direction()
        if d == placement.BEST:                         # the axis that adds most here
            parts = placement.rows(self._phi, self.spots, self._normals) if self._phi is not None else []
            d = max("XYZ", key=lambda a: float(np.sum((placement.axes(a, None) @ self._phi[:, node].T) ** 2))
                    if not parts else placement.quality(parts + placement.rows(
                        self._phi, [Spot(node, a)], self._normals)).share[-1]) if self._phi is not None else "Z"
        s = Spot(node, d)
        self._put(s, node)
        self.spots.append(s)
        self._changed()

    def _grabbed(self, r: int):
        if not self.t_spots.a_click.isChecked():
            self.t_spots.grabbed(r)

    def _moved(self, k: int):
        rows, node = self.t_spots.chosen(), int(self._pick[k])
        if len(rows) == 1 and not any(s.node == node for s in self.spots):
            self._put(self.spots[rows[0]], node)
            self._changed()

    def _delete(self, rows: List[int]):
        self.t_spots.clearSelection()
        self.spots = [s for r, s in enumerate(self.spots) if r not in rows]
        self._changed()

    def _exclude(self):
        p, radius = self.model.points if self.model is not None else None, 0.0
        rows = self.t_spots.chosen()
        if p is None or not rows:
            return
        radius = max(self.distance.value() / 100, 0.01) * self.model.size
        for r in rows:
            self.excluded |= np.linalg.norm(p - p[self.spots[r].node], axis=1) < radius
        self._delete(rows)

    def _allow(self):
        self.excluded[:] = False
        self._changed()

    # ------------------------------------------------------------------ quality
    def _show_quality(self, *_):
        q = self.quality
        for x in self.mac_text:
            self.p_mac.removeItem(x)
        self.mac_text = []
        self.side.setVisible(self._phi is not None)
        self.p_mac.setVisible(q is not None)
        if q is None:
            self.verdict.setText("The quality of the sensor set appears here after the estimation.")
            self._draw_curve()
            return
        n = len(self.target)
        self.mac_img.setImage(q.automac, levels=(0, 1))
        self.mac_img.setLookupTable(pg.colormap.get("viridis").getLookupTable(nPts=256))
        self.mac_img.setRect(-0.5, -0.5, n, n)
        self.p_mac.setXRange(-0.5, n - 0.5, padding=0)
        self.p_mac.setYRange(-0.5, n - 0.5, padding=0)
        step = max(1, n // 14)
        ticks = [[(k, str(self.target[k] + 1)) for k in range(0, n, step)]]
        for ax in ("left", "bottom"):
            self.p_mac.getAxis(ax).setTicks(ticks)
        if n <= 12:
            for r, c in np.argwhere(q.automac >= 0.1):
                x = pg.TextItem("1" if r == c else f"{q.automac[r, c]:.2f}".lstrip("0"), anchor=(0.5, 0.5),
                                color="#010101" if q.automac[r, c] > 0.6 else "#fefefe")
                x.setPos(c, r)
                self.p_mac.addItem(x)
                self.mac_text.append(x)
        a, b = (self.target[k] + 1 for k in q.pair)
        if not np.isfinite(q.cond):
            color, word = C.red, "Not enough"
            why = (f"{q.n_dof} measured directions cannot tell {n} modes apart. Add sensors." if q.n_dof < n else
                   "some modes cannot be told apart, or do not move at the sensors.")
        else:
            level = 0 if q.worst <= 0.1 and q.cond < 5 else 1 if q.worst <= 0.25 and q.cond < 20 else 2
            color, word = (C.ok, C.orange, C.red)[level], ("Good", "Usable", "Poor")[level]
            why = (f"largest off-diagonal AutoMAC {q.worst:.2f}" + (f" (modes {a} and {b})" if n > 1 else "")
                   + f", condition number {q.cond:.1f}")
        self.verdict.setText(f"<b style='color:{color}'>{word}</b> · {len(self.spots)} sensors, {q.n_dof} directions: {why}")
        self._draw_curve()

    def _draw_curve(self, *_):
        p, q = self.plan, self.quality
        self.p_num.setVisible(p is not None)
        if p is None:
            return
        self.curve.setData(p.counts, p.worst)
        self.now.setData([len(self.spots)], [q.worst]) if q is not None else self.now.setData([], [])
        self.at.setValue(self.count.value())
        self.p_num.setYRange(0, max(0.12, float(p.worst.max()), q.worst if q is not None else 0) * 1.08, padding=0)
        self.p_num.setXRange(min(p.counts[0], len(self.spots) or 999) - 0.5, max(p.counts[-1], len(self.spots)) + 0.5, padding=0)

    def _curve_clicked(self, ev):
        if self.plan is not None:
            x = self.p_num.getPlotItem().vb.mapSceneToView(ev.scenePos()).x()
            self.count.setValue(int(np.clip(round(x), self.plan.counts[0], self.plan.counts[-1])))
            self._estimate()

    # ------------------------------------------------------------------ 3-D view
    def _display_changed(self, k: int):
        if k == 1:
            self.b_add.setChecked(False)
            self.t_spots.a_click.setChecked(False)
        self._play()
        self._draw()

    def _play(self):
        mode = self.display.checkedId() == 1            # each display shows its own controls
        self.benefit.setVisible(not mode)
        for x in (self.amp_label, self.amp):
            x.setVisible(mode)
        if self.view is not None:
            self.view.play(self.isVisible() and self.display.checkedId() == 1 and self._phi is not None)

    def _draw(self, *_):
        v, m = self.view, self.model
        if v is None:
            return
        v.clear()
        v.text, v.handles, v.pick_points = "", np.zeros((0, 3)), np.zeros((0, 3))
        if m is None:
            v.update()
            return
        mode = self.display.checkedId() == 1 and m.phi is not None and self.t_modes.currentRow() >= 0
        points, size, disp, color = m.points, m.size, None, None
        cmap = pg.colormap.get("viridis")
        if mode:
            j = self.t_modes.currentRow()
            disp = m.phi[j]
            mag = np.linalg.norm(disp, axis=1)
            v.scale = 0.01 * self.amp.value() * size / (mag.max() or 1)
            color = cmap.map(mag / (mag.max() or 1), mode="float")
            v.text = f"FE mode {j + 1} · {abs(m.freqs[j]):.2f} Hz" + ("" if j in self.target else " · not a mode to measure")
        elif self.benefit.isChecked() and self._phi is not None:
            g = placement.gain(self._phi, placement.rows(self._phi, self.spots, self._normals), self._direction(),
                               self._normals)
            color = cmap.map(g, mode="float")
            ok = np.zeros(len(points), bool)
            ok[self._candidates()] = True
            color[~ok, :3] = QColor(C.gray).getRgbF()[:3]
            v.text = "Yellow: one more sensor adds most · grey: no sensor possible" if not ok[m.on_surface].all() else \
                "Yellow: one more sensor adds most"
        base = np.array(QColor("#59616a" if C.dark else "#c3ccd4").getRgbF())
        edge = QColor("#15171a" if C.dark else "#3b4652")
        for name, kind, idx in (("surface", TRIANGLES, m.surface.tris), ("edges", LINES, m.surface.edges),
                                ("beams", LINES, m.lines)):
            if len(idx):
                i = idx.ravel()
                v.set_layer(name, kind, points[i], edge if name == "edges" else np.tile(base, (len(i), 1)) if color is None
                            else color[i], None if disp is None else disp[i], size=3.0 if name == "beams" else 1.0,
                            alpha=0.25 if name == "edges" else 1.0, pull=0.0 if kind == TRIANGLES else 1e-4)
        if self.spots:
            at = np.array([s.node for s in self.spots])
            chosen, done = self.t_spots.chosen(), self.t_spots.numbered()
            col = np.array([QColor(C.ok if r in done else C.red if r in chosen else C.orange).getRgbF() for r in range(len(at))])
            d = None if disp is None else disp[at]
            v.set_layer("sensors", POINTS, points[at], col, d, size=14, pull=1e-3)
            sticks, move = [], []
            for r, s in enumerate(self.spots):
                for a in placement.axes(s.direction, self._normals[s.node]):
                    sticks += [points[s.node], points[s.node] + 0.08 * size * a]
                    move += [disp[s.node]] * 2 if disp is not None else []
            v.set_layer("directions", LINES, np.array(sticks), C.red, np.array(move) if move else None, size=3.0, pull=8e-4)
            v.labels = [(points[n], None if d is None else d[r], str(r + 1), "red") for r, n in enumerate(at)]
        self._pick = np.flatnonzero(m.on_surface) if m.on_surface.any() else np.arange(len(points))
        if not mode and m.phi is not None:
            new = np.full(len(points), -1)
            new[self._pick] = np.arange(len(self._pick))
            v.pick_points, v.pick_tris = points[self._pick], new[m.surface.tris]
            v.handles = points[[s.node for s in self.spots]] if self.spots else np.zeros((0, 3))
            if self.b_add.isChecked():
                v.text = "Click on the model to add a sensor · drag a sensor to move it"
        ordering = not mode and self.t_spots.a_click.isChecked()
        if ordering:
            v.pick_points = np.zeros((0, 3))            # dragging rotates
            v.text = (f"Click sensor number {self.t_spots.clicked_count + 1} · Backspace: undo · "
                      "Esc or right-click: finish")
        v.drawing = ordering
        v.setCursor(Qt.CrossCursor if self.b_add.isChecked() or ordering else Qt.OpenHandCursor)
        v.update()

    # ------------------------------------------------------------------ results
    def _use(self):
        placed = sum(self.shapes._placed(s) for s in self.shapes.sensors)
        if placed and QMessageBox.question(self, "Use in tab 6", f"Replace the {placed} sensors placed in tab 6 with these "
                                           f"{len(self.spots)}?") != QMessageBox.Yes:
            return
        self.shapes.take_sensors(self.sensors())
        self.show_shapes.emit()

    def sensors(self) -> List[fe.Sensor]:
        """For the Mode Shapes tab: node numbers 1, 2, ... A sensor along the normal is labelled X there."""
        return [fe.Sensor(r + 1, int(self.model.ids[s.node]), frame=fe.NORMAL_X if s.direction == NORMAL else fe.GLOBAL)
                for r, s in enumerate(self.spots)]

    def _save(self):
        base = os.path.splitext(self.model.path)[0]
        p, _ = QFileDialog.getSaveFileName(self, "Save sensor list", base + "_sensors.csv", "CSV (*.csv)")
        if p:
            try:
                placement.save_csv(p if p.lower().endswith(".csv") else p + ".csv", self.spots, self.model.points,
                                   self.model.ids, self._normals)
            except OSError as e:
                QMessageBox.warning(self, "Save", f"Not saved: {e}")

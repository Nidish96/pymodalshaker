# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalshaker authors
# This file is part of pymodalshaker; see the LICENSE file for the full GPL v3 terms.

"""Start the GUI:  pymodalshaker   (or: python -m pymodalshaker)"""

import os
import sys

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .gui.main_window import MainWindow


def _quiet_qt_noise() -> None:
    """Silence Qt's harmless Wayland text-input focus warnings ('Trying to disable … but 0x0 is
    focused', printed on GNOME/Wayland when focus moves between widgets and dialogs). Only that
    logging category is muted; rules you set yourself in QT_LOGGING_RULES are kept."""
    rules = os.environ.get("QT_LOGGING_RULES", "")
    if "qt.qpa.wayland.textinput" not in rules:
        os.environ["QT_LOGGING_RULES"] = (rules + ";" if rules else "") + "qt.qpa.wayland.textinput=false"


def _app_icon() -> QIcon | None:
    """Window/taskbar icon: pymodalshaker/resources/icon.png (or .ico) if you put one there (see
    README, 'Building an executable'). Without it, Qt's default icon is used."""
    for name in ("icon.png", "icon.ico"):
        path = Path(__file__).resolve().parent / "resources" / name
        if path.is_file():
            return QIcon(str(path))
    return None


def main() -> int:
    _quiet_qt_noise()                      # must run before the QApplication is created
    app = QApplication(sys.argv)
    app.setApplicationName("pymodalshaker")
    app.setDesktopFileName("pymodalshaker")    # lets Linux desktops match pymodalshaker.desktop
    icon = _app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    app.setStyle("Fusion")
    pg.setConfigOptions(antialias=True)    # plot colours are set by the theme (gui/theme.py)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

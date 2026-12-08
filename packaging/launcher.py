# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalshaker authors
# This file is part of pymodalshaker; see the LICENSE file for the full GPL v3 terms.

"""Entry script for building a stand-alone executable with PyInstaller (see README, 'Building an
executable'). PyInstaller needs a plain script; pymodalshaker/__main__.py uses relative imports."""

import sys

from pymodalshaker.__main__ import main

if __name__ == "__main__":
    sys.exit(main())

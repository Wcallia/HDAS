# -*- coding: utf-8 -*-
"""Entry that installs t181 hooks then runs official tools/revision_experiment.py evaluate."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
TOOLS = ROOT / "tools"
# Official evaluate is normally invoked as python tools/revision_experiment.py,
# which puts tools/ on sys.path. Replicate that before importing hooks or the entry.
for path in (str(TOOLS), str(ROOT), str(DOC)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.chdir(str(ROOT))

import t181u_hooks  # noqa: E402
t181u_hooks.install_from_env()

target = TOOLS / "revision_experiment.py"
sys.argv = [str(target)] + sys.argv[1:]
runpy.run_path(str(target), run_name="__main__")

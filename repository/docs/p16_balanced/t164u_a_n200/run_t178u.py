#!/usr/bin/env python
"""t178u scheme-A technical recovery wrapper.

Does not write to the original t164u OUT and does not touch its driver.lock.

Usage, from the repo root:
  D:\python\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t178u.py preflight
  D:\python\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t178u.py eval
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
DRIVER = HERE / "run_t178u_recovery.py"
ORIG = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
NEW = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2")
POINTER = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_26001_20261120_t178u_attempt2"
VIS_FLAG_FILE = HERE / "evidence" / "t178u_attempt2" / "VISUAL_PATCH_DECISION.json"


def apply_env() -> None:
    sys.path[:0] = [str(ROOT / "tools"), str(VENV_SP), str(ROOT), str(HERE)]
    parts = [str(ROOT), str(VENV_SP)]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("P1_SKIP_ROLLOUT_DUMP", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    for name in (
        "HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "HDAS_DIAG_PERTURB",
        "HDAS_FIRST_INFEAS", "HDAS_TRAIN_DIAG", "HDAS_TRAIN_MIX_LOG",
    ):
        os.environ.pop(name, None)
    os.environ["HDAS_T164U_INPUT"] = str(ORIG)
    os.environ["HDAS_T164U_OUTPUT"] = str(NEW)
    # Visual skip is enabled only if the invariance test left an explicit allow flag.
    if VIS_FLAG_FILE.exists():
        import json
        rec = json.loads(VIS_FLAG_FILE.read_text(encoding="utf-8"))
        if rec.get("enable_skip_visual_render") is True:
            os.environ["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
        else:
            os.environ.pop("HDAS_T178U_SKIP_VISUAL_RENDER", None)
    else:
        os.environ.pop("HDAS_T178U_SKIP_VISUAL_RENDER", None)


def write_pointer() -> None:
    POINTER.mkdir(parents=True, exist_ok=True)
    (POINTER / "OUT_LOCATION.md").write_text(
        "t178u scheme-A attempt2 raw outputs live at:\n\n"
        f"`{NEW}`\n\n"
        f"Original t164u OUT remains read-only at `{ORIG}` "
        "(A_s1 four complete jobs are cited from there; first-attempt failed sites stay archived).\n"
        "Do not treat this pointer file as the evaluation data.\n",
        encoding="utf-8",
    )


def _run(cmd) -> int:
    print("RUN", " ".join(cmd), flush=True)
    print("INPUT", os.environ.get("HDAS_T164U_INPUT"), "OUTPUT", os.environ.get("HDAS_T164U_OUTPUT"),
          "SKIP_VISUAL", os.environ.get("HDAS_T178U_SKIP_VISUAL_RENDER"), flush=True)
    return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ)).returncode


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"preflight", "eval"}:
        print(__doc__, file=sys.stderr)
        return 2
    apply_env()
    if Path(os.environ["HDAS_T164U_OUTPUT"]).resolve() == ORIG.resolve():
        print("refusing: recovery output must not be the original OUT", file=sys.stderr)
        return 3
    write_pointer()
    NEW.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1]
    return _run([str(PYTHON), "-B", "-u", str(DRIVER), mode])


if __name__ == "__main__":
    raise SystemExit(main())

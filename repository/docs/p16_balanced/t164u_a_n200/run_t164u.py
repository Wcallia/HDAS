#!/usr/bin/env python
"""t164u official entry wrapper.

Usage, from the repo root, only after the freeze commit:
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py preflight-models
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py generate
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py preflight
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py eval
  D:\\python\\python.exe -B -u docs/p16_balanced/t164u_a_n200/run_t164u.py recompute
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
DRIVER = HERE / "run_eval_32.py"
GENERATE = HERE / "generate_traces.py"
RECOMPUTE = HERE / "independent_recompute.py"
OUT = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
POINTER = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_26001_20261120_t164u"
FROZEN_HEAD_REQUIRED = "WILL_FILL"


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
        "HDAS_FIRST_INFEAS", "HDAS_TRAIN_MIX_LOG", "HDAS_TRAIN_DIAG",
    ):
        os.environ.pop(name, None)
    os.environ["HDAS_T164U_INPUT"] = str(OUT)
    os.environ["HDAS_T164U_OUTPUT"] = str(OUT)


def write_pointer() -> None:
    POINTER.mkdir(parents=True, exist_ok=True)
    (POINTER / "OUT_LOCATION.md").write_text(
        "t164u raw outputs live at:\\n\\n"
        f"`{OUT}`\\n\\n"
        "This pointer exists because E: conservative free space could not host the 10x run "
        "together with contemporaneous 189.21 writes. Do not treat this file as the evaluation data.\\n",
        encoding="utf-8",
    )


def _run(cmd, log=None) -> int:
    print("RUN", " ".join(cmd), flush=True)
    if log is None:
        return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ)).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as fh:
        return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ), stdout=fh, stderr=subprocess.STDOUT).returncode


def cmd_preflight_models() -> int:
    apply_env()
    write_pointer()
    OUT.mkdir(parents=True, exist_ok=True)
    report = OUT / "preflight_models.json"
    cmd = [str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--report", str(report), "--allow-pending-traces"]
    return _run(cmd)


def cmd_generate() -> int:
    apply_env()
    write_pointer()
    # refuse if traces already present with wrong identity; generate_traces itself refuses overwrite
    rc = _run([str(PYTHON), "-B", "-u", str(GENERATE)], log=OUT / "logs" / "driver_generate.log")
    if rc == 0:
        src = OUT / "trace_hashes.json"
        dst = HERE / "evidence" / "trace_hashes.json"
        if src.exists():
            shutil.copy2(src, dst)
            print("COPIED_TRACE_HASHES", dst, flush=True)
    return rc


def cmd_preflight() -> int:
    apply_env()
    report = OUT / "preflight.json"
    return _run([str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--report", str(report)])


def cmd_eval() -> int:
    apply_env()
    write_pointer()
    return _run([str(PYTHON), "-B", "-u", str(DRIVER), "run", "--report", str(OUT / "preflight.json")])


def cmd_recompute() -> int:
    apply_env()
    sys.path.insert(0, str(HERE))
    import independent_recompute
    print("RECOMPUTE_OUT", OUT, flush=True)
    independent_recompute.main()
    return 0


def main() -> int:
    modes = {
        "preflight-models": cmd_preflight_models,
        "generate": cmd_generate,
        "preflight": cmd_preflight,
        "eval": cmd_eval,
        "recompute": cmd_recompute,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        print(__doc__, file=sys.stderr)
        return 2
    return modes[sys.argv[1]]()


if __name__ == "__main__":
    raise SystemExit(main())

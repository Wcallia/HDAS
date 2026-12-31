#!/usr/bin/env python
"""t163u official entry wrapper.

Reuses the existing 25001-25020 traces in the t161u recover1 directory (read-only
copy into a new output root). Never writes into the two preserved failure sites.

Usage, from the repo root, after the t162u driver-fix commit and official preflight:
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t163u_recovery/run_t163u.py preflight
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t163u_recovery/run_t163u.py eval
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t163u_recovery/run_t163u.py recompute
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[2]
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
DRIVER = DOC / "run_eval_32.py"
RECOMPUTE = DOC / "independent_recompute.py"
INPUT_SRC = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119_t161u_recover1"
EVAL_OUT = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119_t163u_eval1"
PROTECTED = (
    HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119",
    INPUT_SRC,  # t161u recover1 (traces live here; do not write eval here)
    HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119_t162u_eval1",
)
COMMITTED_HASHES = DOC / "t161u_recovery" / "trace_hashes.json"


def apply_p16_env() -> None:
    sys.path[:0] = [str(ROOT / "tools"), str(VENV_SP), str(ROOT), str(DOC)]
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
    os.environ["HDAS_T159U_INPUT"] = str(EVAL_OUT)
    os.environ["HDAS_T159U_OUTPUT"] = str(EVAL_OUT)


def _refuse_protected(path: Path) -> None:
    for prot in PROTECTED:
        if path.resolve() == prot.resolve():
            raise SystemExit("refusing to write into preserved failure site " + str(path))


def prepare_output() -> None:
    """Copy already-generated traces into the new output root and verify 356ef87 hashes.

    Does not regenerate traces. If a previous copy exists, require hashes to match
    and do not overwrite.
    """
    import hashlib, json
    _refuse_protected(EVAL_OUT)
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    (EVAL_OUT / "logs").mkdir(parents=True, exist_ok=True)
    committed = json.loads(COMMITTED_HASHES.read_text(encoding="utf-8"))
    src_stamp = json.loads((INPUT_SRC / "trace_hashes.json").read_text(encoding="utf-8"))
    if src_stamp != committed:
        raise SystemExit("recover1 trace_hashes.json != committed 356ef87 record")
    dest_stamp = EVAL_OUT / "trace_hashes.json"
    dest_traces = EVAL_OUT / "traces"
    if dest_traces.exists() or dest_stamp.exists():
        if not dest_stamp.exists():
            raise SystemExit("output has traces but no trace_hashes.json")
        got = json.loads(dest_stamp.read_text(encoding="utf-8"))
        if got != committed:
            raise SystemExit("existing output trace_hashes do not match 356ef87; refusing to overwrite")
        # verify disk
        for sc, hashes in committed.items():
            folder = dest_traces / sc / "settingC_25001-25020"
            disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.json")}
            if disk != hashes:
                raise SystemExit("existing copied traces mutated: " + sc)
        print("TRACES_REUSED", dest_traces, flush=True)
        return
    # fresh copy
    for sc, hashes in committed.items():
        src = INPUT_SRC / "traces" / sc / "settingC_25001-25020"
        dst = dest_traces / sc / "settingC_25001-25020"
        dst.mkdir(parents=True, exist_ok=False)
        for name in hashes:
            shutil.copy2(src / name, dst / name)
        disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.glob("*.json")}
        if disk != hashes:
            raise SystemExit("trace copy hash mismatch for " + sc)
    dest_stamp.write_text(json.dumps(committed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if hashlib.sha256(dest_stamp.read_bytes()).hexdigest() != hashlib.sha256(COMMITTED_HASHES.read_bytes()).hexdigest():
        # allow indent whitespace differences only if content equal — we wrote the same object;
        # compare parsed equality already guaranteed. Record copy.
        pass
    print("TRACES_COPIED", dest_traces, flush=True)


def _run_driver(mode: str) -> int:
    apply_p16_env()
    report = EVAL_OUT / ("preflight.json" if mode == "preflight" else "preflight.json")
    cmd = [str(PYTHON), "-B", "-u", str(DRIVER), mode, "--report", str(report)]
    print("RUN", " ".join(cmd), "INPUT/OUTPUT", EVAL_OUT, flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ))
    return proc.returncode


def cmd_preflight() -> int:
    prepare_output()
    return _run_driver("preflight")


def cmd_eval() -> int:
    prepare_output()
    return _run_driver("run")


def cmd_recompute() -> int:
    apply_p16_env()
    # independent_recompute uses common.OUT; rebind without editing that frozen file.
    sys.path.insert(0, str(DOC))
    import common
    common.OUT = EVAL_OUT
    import independent_recompute
    independent_recompute.OUT = EVAL_OUT
    if Path(independent_recompute.OUT).resolve() in {p.resolve() for p in PROTECTED}:
        raise SystemExit("refusing to write into preserved failure site")
    print("RECOMPUTE_OUT", EVAL_OUT, flush=True)
    independent_recompute.main()
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"preflight", "eval", "recompute"}:
        print(__doc__, file=sys.stderr)
        return 2
    mode = sys.argv[1]
    if mode == "preflight":
        return cmd_preflight()
    if mode == "eval":
        return cmd_eval()
    if mode == "recompute":
        return cmd_recompute()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

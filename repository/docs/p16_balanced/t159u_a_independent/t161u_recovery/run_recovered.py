#!/usr/bin/env python
"""t161u recovery runner. Does not modify frozen t159u scripts or their hashes.

Restores the actual P16 dependency path used by docs/p16_balanced/worker.py:
D:\\python\\python.exe plus .venv_hdas/Lib/site-packages on sys.path / PYTHONPATH.

Remaps common.OUT (and the frozen modules' imported OUT names) at runtime to a
new directory so the original failed run site is not overwritten. Frozen files
are not edited.

Usage, from the repo root, after the t161u recovery commit:
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t161u_recovery/run_recovered.py smoke
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t161u_recovery/run_recovered.py generate
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t161u_recovery/run_recovered.py eval
  D:\\python\\python.exe -B -u docs/p16_balanced/t159u_a_independent/t161u_recovery/run_recovered.py recompute
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent  # t159u_a_independent
ROOT = DOC.parents[2]  # code/c0_r1_p0_20261103
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
OLD_OUT = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119"
NEW_OUT = HDAS / "data" / "revision_runs_20261024" / "p16_a_independent_25001_20261119_t161u_recover1"
FORBIDDEN_TEST_RANGES = ("21001", "21020", "23001", "23020")


def apply_p16_env() -> None:
    """Reproduce worker.py path injection without editing frozen scripts."""
    sys.path[:0] = [str(ROOT / "tools"), str(VENV_SP), str(ROOT), str(DOC)]
    parts = [str(ROOT), str(VENV_SP)]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("P1_SKIP_ROLLOUT_DUMP", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    # Same diagnostic-env cleanup as worker.py (does not change frozen eval code).
    for name in (
        "HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "HDAS_DIAG_PERTURB",
        "HDAS_FIRST_INFEAS", "HDAS_TRAIN_MIX_LOG", "HDAS_TRAIN_DIAG",
    ):
        os.environ.pop(name, None)


def bind_new_out():
    """Point frozen modules at NEW_OUT without editing their source files."""
    import common
    common.OUT = NEW_OUT
    return common


def _rebind_module_out(mod) -> None:
    if hasattr(mod, "OUT"):
        mod.OUT = NEW_OUT


def cmd_smoke() -> int:
    """Import and --help only. Does not generate traces or pass sealed ranges."""
    import hashlib
    import importlib
    import importlib.metadata as md
    import json
    import subprocess
    import time
    from datetime import datetime, timezone, timedelta

    apply_p16_env()
    report = {
        "when_asia_shanghai": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S %z"),
        "python": str(PYTHON),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "venv_site_packages": str(VENV_SP),
        "new_out": str(NEW_OUT),
        "old_out_untouched": str(OLD_OUT),
        "versions": {},
        "imports": {},
        "helps": {},
    }
    for pkg in ["absl-py", "numpy", "scipy", "torch", "networkx", "gym", "PyYAML", "pandas", "matplotlib"]:
        try:
            report["versions"][pkg] = md.version(pkg)
        except Exception as e:
            report["versions"][pkg] = "MISSING:" + type(e).__name__
    for name in [
        "absl", "absl.flags", "gym", "torch", "numpy",
        "onpolicy.envs.my.dag_generator", "onpolicy.envs.my.workflow_trace",
        "onpolicy.envs.my.MY_env", "onpolicy.envs.my.environment",
        "onpolicy.algorithms",
    ]:
        try:
            m = importlib.import_module(name)
            report["imports"][name] = {"ok": True, "file": getattr(m, "__file__", None)}
        except Exception as e:
            report["imports"][name] = {"ok": False, "error": repr(e)}
    helps = [
        ("generate_workflow_traces", [str(ROOT / "tools" / "generate_workflow_traces.py"), "--help"]),
        ("revision_experiment", [str(ROOT / "tools" / "revision_experiment.py"), "--help"]),
        ("train_adapted_madqn_settingA", [
            str(ROOT / "onpolicy" / "scripts" / "train" / "train_adapted_madqn_settingA.py"), "--help"
        ]),
    ]
    NEW_OUT.mkdir(parents=True, exist_ok=True)
    logdir = NEW_OUT / "recovery_smoke"
    logdir.mkdir(parents=True, exist_ok=True)
    for label, args in helps:
        for a in args:
            if any(tok in str(a) for tok in FORBIDDEN_TEST_RANGES + ("25001", "25020")):
                raise RuntimeError("smoke must not pass sealed or blind ranges")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(PYTHON), "-B", "-u", *args],
            cwd=str(ROOT),
            env=dict(os.environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        text = proc.stdout or ""
        log = logdir / f"help_{label}.log"
        log.write_text(text, encoding="utf-8")
        report["helps"][label] = {
            "exit_code": proc.returncode,
            "seconds": round(time.perf_counter() - t0, 3),
            "log": str(log),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "tail": text.splitlines()[-30:],
        }
    ok_imp = all(v.get("ok") for v in report["imports"].values())
    ok_help = all(v.get("exit_code") == 0 for v in report["helps"].values())
    report["pass"] = bool(ok_imp and ok_help and report["versions"].get("absl-py") == "2.5.1")
    outp = logdir / "smoke_report.json"
    outp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SMOKE_PASS", report["pass"], "wrote", outp, flush=True)
    return 0 if report["pass"] else 1


def cmd_generate() -> int:
    apply_p16_env()
    bind_new_out()
    import generate_traces
    _rebind_module_out(generate_traces)
    # Safety: never write into the preserved failure site.
    if Path(generate_traces.OUT) == Path(OLD_OUT):
        raise SystemExit("refusing to write into the preserved failure site")
    if (NEW_OUT / "traces").exists():
        raise SystemExit("refusing to overwrite existing traces in " + str(NEW_OUT / "traces"))
    print("GENERATE_OUT", NEW_OUT, flush=True)
    generate_traces.main()
    return 0


def cmd_eval() -> int:
    apply_p16_env()
    bind_new_out()
    import run_eval_32
    _rebind_module_out(run_eval_32)
    if Path(run_eval_32.OUT) == Path(OLD_OUT):
        raise SystemExit("refusing to write into the preserved failure site")
    if not (NEW_OUT / "trace_hashes.json").exists():
        raise SystemExit("traces not frozen in new OUT")
    print("EVAL_OUT", NEW_OUT, flush=True)
    run_eval_32.main()
    return 0


def cmd_recompute() -> int:
    apply_p16_env()
    bind_new_out()
    import independent_recompute
    _rebind_module_out(independent_recompute)
    if Path(independent_recompute.OUT) == Path(OLD_OUT):
        raise SystemExit("refusing to write into the preserved failure site")
    print("RECOMPUTE_OUT", NEW_OUT, flush=True)
    independent_recompute.main()
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"smoke", "generate", "eval", "recompute"}:
        print(__doc__, file=sys.stderr)
        return 2
    mode = sys.argv[1]
    if mode == "smoke":
        return cmd_smoke()
    if mode == "generate":
        return cmd_generate()
    if mode == "eval":
        return cmd_eval()
    if mode == "recompute":
        return cmd_recompute()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

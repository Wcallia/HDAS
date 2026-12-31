# -*- coding: utf-8 -*-
"""Negative preflight tests on unofficial copies. Must not touch official models/traces."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] if Path(__file__).name == "test_preflight_negative.py" else Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t159u_a_independent")
# this file will live in t162u_recovery/
HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[2]
PYTHON = Path(r"D:\python\python.exe")
DRIVER = DOC / "run_eval_32.py"
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
OFFICIAL_SLOT = DATA / "p16_balanced_20261117" / "train" / "A_s1" / "models" / "checkpoint_slots_8000"
OFFICIAL_SRC = DATA / "p16_balanced_20261117" / "train" / "A_s1"
OFFICIAL_TRACES = DATA / "p16_a_independent_25001_20261119_t161u_recover1" / "traces" / "C0" / "settingC_25001-25020"
WORK = DATA / "p16_a_independent_25001_t162u_negtest"
EVIDENCE = HERE / "negative_tests"

# Official trees that must not be written
PROTECTED = [
    DATA / "p16_balanced_20261117" / "train",
    DATA / "p16_a_independent_25001_20261119",
    DATA / "p16_a_independent_25001_20261119_t161u_recover1",
    DATA / "p14_eft_kl_20261112" / "baselines",
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot_official():
    rec = {}
    for p in list(OFFICIAL_SLOT.glob("*.pt")) + [OFFICIAL_SRC / "complete.json", OFFICIAL_SRC / "models" / "training_state.pt"]:
        rec[str(p)] = {"sha256": sha(p), "mtime": p.stat().st_mtime, "size": p.stat().st_size}
    for p in OFFICIAL_TRACES.glob("*.json"):
        rec[str(p)] = {"sha256": sha(p), "mtime": p.stat().st_mtime, "size": p.stat().st_size}
    return rec


def assert_official_unchanged(before):
    after = snapshot_official()
    if before != after:
        raise SystemExit("OFFICIAL FILES CHANGED during negative tests")


def copy_slot(dest: Path):
    dest.mkdir(parents=True, exist_ok=False)
    for p in OFFICIAL_SLOT.iterdir():
        if p.is_file():
            shutil.copy2(p, dest / p.name)
    # unofficial source tree: complete.json + models/training_state + models/checkpoint_slots_8000
    return dest


def run_preflight(fixture: Path, report: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    venv_sp = ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(venv_sp), env.get("PYTHONPATH","")])
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # do not point INPUT/OUTPUT at official sites
    env.pop("HDAS_T159U_INPUT", None)
    env.pop("HDAS_T159U_OUTPUT", None)
    return subprocess.run(
        [str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--fixture", str(fixture), "--report", str(report)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    before = snapshot_official()
    results = []

    # intact unofficial copy
    base = WORK / "intact"
    slot = base / "models" / "checkpoint_slots_8000"
    slot.mkdir(parents=True)
    for p in OFFICIAL_SLOT.iterdir():
        if p.is_file():
            shutil.copy2(p, slot / p.name)
    (base / "complete.json")
    shutil.copy2(OFFICIAL_SRC / "complete.json", base / "complete.json")
    shutil.copy2(OFFICIAL_SRC / "manifest.json", base / "manifest.json")
    (base / "models").mkdir(exist_ok=True)
    shutil.copy2(OFFICIAL_SRC / "models" / "training_state.pt", base / "models" / "training_state.pt")
    traces = base / "traces" / "C0" / "settingC_25001-25020"
    traces.mkdir(parents=True)
    for p in OFFICIAL_TRACES.glob("*.json"):
        shutil.copy2(p, traces / p.name)
    hashes = {p.name: sha(p) for p in traces.glob("*.json")}
    stamp = {"C0": hashes}
    (base / "trace_hashes.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    expected_a = {p.name: sha(p) for p in slot.glob("*.pt")}

    def write_fixture(path: Path, slot_dir: Path, src_dir: Path, input_dir: Path, output_dir: Path):
        fx = {
            "jobs": [["A", 1, "C0"]],
            "scenarios": ["C0"],
            "input_root": str(input_dir),
            "output_root": str(output_dir),
            "a_checkpoint": {"1": str(slot_dir)},
            "a_source": {"1": str(src_dir)},
            "expected_a_sha256": {"1": expected_a},
        }
        path.write_text(json.dumps(fx, indent=2), encoding="utf-8")

    # 1) missing required ValueNorm
    miss_root = WORK / "missing"
    shutil.copytree(base, miss_root)
    missing_file = miss_root / "models" / "checkpoint_slots_8000" / "vnrom_agent0.pt"
    missing_file.unlink()
    miss_out = miss_root / "output"
    miss_out.mkdir()
    fx1 = EVIDENCE / "fixture_missing.json"
    rp1 = EVIDENCE / "report_missing.json"
    write_fixture(fx1, miss_root / "models" / "checkpoint_slots_8000", miss_root, miss_root, miss_out)
    proc1 = run_preflight(fx1, rp1)
    (EVIDENCE / "log_missing.txt").write_text(proc1.stdout, encoding="utf-8")
    rep1 = json.loads(rp1.read_text(encoding="utf-8")) if rp1.exists() else {}
    started1 = rep1.get("eval_subprocesses_started", "MISSING")
    err1 = "\n".join(rep1.get("errors") or [])
    ev_ok1 = (proc1.returncode != 0 and started1 == 0 and "missing required file" in err1 and "vnrom_agent0.pt" in err1)
    results.append({
        "case": "missing_required_valuenorm",
        "exit_code": proc1.returncode,
        "started": started1,
        "pass": ev_ok1,
        "errors": rep1.get("errors"),
    })

    # 2) hash mismatch on actor
    bad_root = WORK / "badhash"
    shutil.copytree(base, bad_root)
    actor = bad_root / "models" / "checkpoint_slots_8000" / "actor_agent0.pt"
    data = bytearray(actor.read_bytes())
    data[0] = (data[0] + 1) % 256
    actor.write_bytes(bytes(data))
    bad_out = bad_root / "output"
    bad_out.mkdir()
    fx2 = EVIDENCE / "fixture_badhash.json"
    rp2 = EVIDENCE / "report_badhash.json"
    write_fixture(fx2, bad_root / "models" / "checkpoint_slots_8000", bad_root, bad_root, bad_out)
    proc2 = run_preflight(fx2, rp2)
    (EVIDENCE / "log_badhash.txt").write_text(proc2.stdout, encoding="utf-8")
    rep2 = json.loads(rp2.read_text(encoding="utf-8")) if rp2.exists() else {}
    started2 = rep2.get("eval_subprocesses_started", "MISSING")
    err2 = "\n".join(rep2.get("errors") or [])
    ev_ok2 = (proc2.returncode != 0 and started2 == 0 and "hash mismatch" in err2 and "actor_agent0.pt" in err2)
    results.append({
        "case": "hash_mismatch_actor",
        "exit_code": proc2.returncode,
        "started": started2,
        "pass": ev_ok2,
        "errors": rep2.get("errors"),
        "actual_sha256": sha(actor),
        "expected_sha256": expected_a["actor_agent0.pt"],
    })

    # confirm no eval dest / subprocess evidence in unofficial outputs
    for p in (miss_out, bad_out):
        ev = list(p.rglob("*"))
        if any("evaluation" in str(x) or x.suffix == ".log" and "preflight" not in x.name for x in ev if x.is_file()):
            results.append({"case": "pollution", "pass": False, "files": [str(x) for x in ev]})

    assert_official_unchanged(before)
    summary = {
        "pass": all(r.get("pass") for r in results if "pass" in r),
        "results": results,
        "work": str(WORK),
        "official_unchanged": True,
        "eval_subprocesses_started_each": [r.get("started") for r in results],
    }
    (EVIDENCE / "NEGATIVE_TEST_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("NEGATIVE_PASS", summary["pass"])
    for r in results:
        print(r["case"], "pass", r.get("pass"), "exit", r.get("exit_code"), "started", r.get("started"))
        if r.get("errors"):
            for e in r["errors"][:8]:
                print("  ", e)
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

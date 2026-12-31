# -*- coding: utf-8 -*-
"""t163u preflight-scope tests on unofficial copies. Do not touch official files."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[2]
PYTHON = Path(r"D:\python\python.exe")
DRIVER = DOC / "run_eval_32.py"
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
VENV_SP = ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages"
A_SRC = DATA / "p16_balanced_20261117" / "train" / "A_s1"
A_SLOT = A_SRC / "models" / "checkpoint_slots_8000"
FLAT_SRC = DATA / "p14_eft_kl_20261112" / "baselines" / "flat_s1"
FLAT_MODELS = FLAT_SRC / "models"
TRACES = DATA / "p16_a_independent_25001_20261119_t161u_recover1" / "traces" / "C0" / "settingC_25001-25020"
WORK = DATA / "p16_a_independent_25001_t163u_negtest"
EVIDENCE = HERE / "scope_tests"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot_official():
    rec = {}
    for p in list(A_SLOT.glob("*.pt")) + [A_SRC / "complete.json", A_SRC / "models" / "training_state.pt"]:
        rec[str(p)] = {"sha256": sha(p), "size": p.stat().st_size, "mtime": p.stat().st_mtime}
    for p in FLAT_MODELS.glob("*.pt"):
        rec[str(p)] = {"sha256": sha(p), "size": p.stat().st_size, "mtime": p.stat().st_mtime}
    rec[str(FLAT_SRC / "complete.json")] = {
        "sha256": sha(FLAT_SRC / "complete.json"),
        "size": (FLAT_SRC / "complete.json").stat().st_size,
        "mtime": (FLAT_SRC / "complete.json").stat().st_mtime,
    }
    for p in TRACES.glob("*.json"):
        rec[str(p)] = {"sha256": sha(p), "size": p.stat().st_size, "mtime": p.stat().st_mtime}
    return rec


def copy_traces(dest_root: Path):
    traces = dest_root / "traces" / "C0" / "settingC_25001-25020"
    traces.mkdir(parents=True)
    for p in TRACES.glob("*.json"):
        shutil.copy2(p, traces / p.name)
    stamp = {"C0": {p.name: sha(p) for p in traces.glob("*.json")}}
    (dest_root / "trace_hashes.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")


def copy_a(dest_root: Path):
    slot = dest_root / "models" / "checkpoint_slots_8000"
    slot.mkdir(parents=True)
    for p in A_SLOT.iterdir():
        if p.is_file():
            shutil.copy2(p, slot / p.name)
    shutil.copy2(A_SRC / "complete.json", dest_root / "complete.json")
    shutil.copy2(A_SRC / "manifest.json", dest_root / "manifest.json")
    shutil.copy2(A_SRC / "models" / "training_state.pt", dest_root / "models" / "training_state.pt")
    return slot, dest_root


def copy_flat(dest_root: Path):
    models = dest_root / "models"
    models.mkdir(parents=True)
    for p in FLAT_MODELS.iterdir():
        if p.is_file():
            shutil.copy2(p, models / p.name)
    shutil.copy2(FLAT_SRC / "complete.json", dest_root / "complete.json")
    shutil.copy2(FLAT_SRC / "manifest.json", dest_root / "manifest.json")
    return models, dest_root


def flip(path: Path):
    data = bytearray(path.read_bytes())
    data[0] = (data[0] + 1) % 256
    path.write_bytes(bytes(data))


def run_preflight(fixture: Path, report: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(VENV_SP), env.get("PYTHONPATH", "")])
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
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
        timeout=300,
    )


def write_fx(path: Path, jobs, input_dir, output_dir, a=None, flat=None):
    fx = {"jobs": jobs, "scenarios": ["C0"], "input_root": str(input_dir), "output_root": str(output_dir)}
    if a:
        fx["a_checkpoint"] = {"1": str(a[0])}
        fx["a_source"] = {"1": str(a[1])}
    if flat:
        fx["baseline_models"] = {"flat_s1": str(flat[0])}
        fx["baseline_source"] = {"flat_s1": str(flat[1])}
    path.write_text(json.dumps(fx, indent=2), encoding="utf-8")


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    before = snapshot_official()
    results = []

    def record(name, proc, report, pred):
        (EVIDENCE / f"log_{name}.txt").write_text(proc.stdout, encoding="utf-8")
        rep = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
        item = {
            "case": name,
            "exit_code": proc.returncode,
            "started": rep.get("eval_subprocesses_started"),
            "ok": rep.get("ok"),
            "errors": rep.get("errors"),
            "load_check_files": rep.get("load_check_files"),
            "load_check_count": rep.get("load_check_count"),
            "pass": bool(pred(proc, rep)),
        }
        results.append(item)
        return item, rep

    # 1) intact Flat: training_state hash correct, must PASS, must not load training_state
    flat_ok = WORK / "flat_intact"
    copy_traces(flat_ok)
    flat_paths = copy_flat(flat_ok)
    out1 = flat_ok / "output"; out1.mkdir()
    fx1, rp1 = EVIDENCE / "fixture_flat_intact.json", EVIDENCE / "report_flat_intact.json"
    write_fx(fx1, [["flat", 1, "C0"]], flat_ok, out1, flat=flat_paths)
    proc1 = run_preflight(fx1, rp1)
    item, rep = record("flat_intact_training_state_hash_ok", proc1, rp1, lambda p, r: (
        p.returncode == 0 and r.get("ok") is True and r.get("eval_subprocesses_started") == 0
        and "training_state.pt" not in (r.get("load_check_files") or [])
        and set(r.get("load_check_files") or []) == {f"actor_agent{i}.pt" for i in range(10)}
    ))

    # 2) Flat training_state wrong hash must be blocked
    flat_bad = WORK / "flat_bad_ts"
    shutil.copytree(flat_ok, flat_bad)
    # remove leftover output dest from the copy? copy includes output empty dir; create new output
    ts = flat_bad / "models" / "training_state.pt"
    expected_ts = sha(FLAT_MODELS / "training_state.pt")
    flip(ts)
    out2 = flat_bad / "output2"; out2.mkdir()
    fx2, rp2 = EVIDENCE / "fixture_flat_bad_ts.json", EVIDENCE / "report_flat_bad_ts.json"
    write_fx(fx2, [["flat", 1, "C0"]], flat_bad, out2, flat=(flat_bad / "models", flat_bad))
    proc2 = run_preflight(fx2, rp2)
    item, rep = record("flat_training_state_hash_mismatch", proc2, rp2, lambda p, r: (
        p.returncode != 0 and r.get("eval_subprocesses_started") == 0
        and any("hash mismatch" in e and "training_state.pt" in e for e in (r.get("errors") or []))
        and "training_state.pt" not in (r.get("load_check_files") or [])
    ))
    results[-1]["expected_sha256"] = expected_ts
    results[-1]["actual_sha256"] = sha(ts)

    # 3) intact A: training_state (outside slot) correct hash passes; load actors+meta only
    a_ok = WORK / "a_intact"
    copy_traces(a_ok)
    a_paths = copy_a(a_ok)
    out3 = a_ok / "output"; out3.mkdir()
    fx3, rp3 = EVIDENCE / "fixture_a_intact.json", EVIDENCE / "report_a_intact.json"
    write_fx(fx3, [["A", 1, "C0"]], a_ok, out3, a=a_paths)
    proc3 = run_preflight(fx3, rp3)
    want_a = {f"actor_agent{i}.pt" for i in range(10)} | {"meta_controller.pt"}
    item, rep = record("a_intact_training_state_hash_ok", proc3, rp3, lambda p, r: (
        p.returncode == 0 and r.get("ok") is True and r.get("eval_subprocesses_started") == 0
        and "training_state.pt" not in (r.get("load_check_files") or [])
        and set(r.get("load_check_files") or []) == want_a
        and not any(n.startswith("vnrom_") or n.startswith("critic_") for n in (r.get("load_check_files") or []))
    ))

    # 4) A training_state wrong hash blocked
    a_bad = WORK / "a_bad_ts"
    shutil.copytree(a_ok, a_bad)
    ts4 = a_bad / "models" / "training_state.pt"
    flip(ts4)
    out4 = a_bad / "output2"; out4.mkdir()
    fx4, rp4 = EVIDENCE / "fixture_a_bad_ts.json", EVIDENCE / "report_a_bad_ts.json"
    write_fx(fx4, [["A", 1, "C0"]], a_bad, out4, a=(a_bad / "models" / "checkpoint_slots_8000", a_bad))
    proc4 = run_preflight(fx4, rp4)
    record("a_training_state_hash_mismatch", proc4, rp4, lambda p, r: (
        p.returncode != 0 and r.get("eval_subprocesses_started") == 0
        and any("hash mismatch" in e and "training_state.pt" in e for e in (r.get("errors") or []))
        and "training_state.pt" not in (r.get("load_check_files") or [])
    ))

    # 5) Frozen inventory actor hash still blocked
    a_act = WORK / "a_bad_actor"
    shutil.copytree(a_ok, a_act)
    actor = a_act / "models" / "checkpoint_slots_8000" / "actor_agent0.pt"
    flip(actor)
    out5 = a_act / "output2"; out5.mkdir()
    fx5, rp5 = EVIDENCE / "fixture_a_bad_actor.json", EVIDENCE / "report_a_bad_actor.json"
    write_fx(fx5, [["A", 1, "C0"]], a_act, out5, a=(a_act / "models" / "checkpoint_slots_8000", a_act))
    proc5 = run_preflight(fx5, rp5)
    record("a_actor_hash_mismatch", proc5, rp5, lambda p, r: (
        p.returncode != 0 and r.get("eval_subprocesses_started") == 0
        and any("hash mismatch" in e and "actor_agent0.pt" in e for e in (r.get("errors") or []))
    ))

    after = snapshot_official()
    official_ok = after == before
    if not official_ok:
        results.append({"case": "official_files_unchanged", "pass": False})
    summary = {
        "pass": official_ok and all(r.get("pass") for r in results),
        "official_unchanged": official_ok,
        "results": results,
        "work": str(WORK),
    }
    (EVIDENCE / "SCOPE_TEST_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SCOPE_TEST_PASS", summary["pass"], "official_unchanged", official_ok)
    for r in results:
        print(r["case"], "pass", r.get("pass"), "exit", r.get("exit_code"), "started", r.get("started"),
              "load", r.get("load_check_files"))
        for e in (r.get("errors") or [])[:6]:
            print("  ", e)
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

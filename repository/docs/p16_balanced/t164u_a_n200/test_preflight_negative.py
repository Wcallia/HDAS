# -*- coding: utf-8 -*-
"""t164u unofficial-copy preflight negatives. Official model files stay read-only."""
from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = Path(r"D:\python\python.exe")
DRIVER = HERE / "run_eval_32.py"
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
VENV_SP = ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages"
A_SRC = DATA / "p16_balanced_20261117" / "train" / "A_s1"
A_SLOT = A_SRC / "models" / "checkpoint_slots_8000"
WORK = Path(r"D:\hdas_t164u\t164u_negtest")
EVIDENCE = HERE / "scope_tests"

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def snapshot_official():
    rec = {}
    for p in list(A_SLOT.glob("*.pt")) + [A_SRC / "complete.json", A_SRC / "models" / "training_state.pt"]:
        rec[str(p)] = {"sha256": sha(p), "mtime": p.stat().st_mtime, "size": p.stat().st_size}
    return rec

def copy_a(dest: Path):
    slot = dest / "models" / "checkpoint_slots_8000"
    slot.mkdir(parents=True)
    for p in A_SLOT.iterdir():
        if p.is_file():
            shutil.copy2(p, slot / p.name)
    shutil.copy2(A_SRC / "complete.json", dest / "complete.json")
    shutil.copy2(A_SRC / "manifest.json", dest / "manifest.json")
    shutil.copy2(A_SRC / "models" / "training_state.pt", dest / "models" / "training_state.pt")
    return slot

def run_preflight(fx: Path, report: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(VENV_SP), env.get("PYTHONPATH", "")])
    env.pop("HDAS_T164U_INPUT", None)
    env.pop("HDAS_T164U_OUTPUT", None)
    return subprocess.run(
        [str(PYTHON), "-B", "-u", str(DRIVER), "preflight", "--fixture", str(fx), "--report", str(report)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )

def write_fx(path, out, slot, source):
    path.write_text(json.dumps({
        "jobs": [["A", 1, "C0"]],
        "scenarios": ["C0"],
        "input_root": str(out / "input"),
        "output_root": str(out / "output"),
        "a_checkpoint": {"1": str(slot)},
        "a_source": {"1": str(source)},
    }, indent=2), encoding="utf-8")

def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    before = snapshot_official()
    results = {}

    # intact A copy
    a_ok = WORK / "a_intact"
    slot = copy_a(a_ok)
    out = a_ok / "output"; out.mkdir()
    (a_ok / "input").mkdir()
    jobs = [{"arm": "A", "seed": 1, "scenario": "C0", "name": "A_s1_C0",
             "models": str(slot), "source": str(a_ok), "output": str(out / "A_s1_C0")}]
    fx = EVIDENCE / "fixture_a_intact.json"
    rp = EVIDENCE / "report_a_intact.json"
    write_fx(fx, a_ok, slot, a_ok)
    p = run_preflight(fx, rp)
    (EVIDENCE / "log_a_intact.txt").write_text((p.stdout or "") + "\n" + (p.stderr or ""), encoding="utf-8")
    results["intact"] = {"rc": p.returncode, "ok": json.loads(rp.read_text(encoding="utf-8"))["ok"] if rp.exists() else False}

    # bad actor hash on the copy only
    a_bad = WORK / "a_bad_actor"
    slot2 = copy_a(a_bad)
    actor = slot2 / "actor_agent0.pt"
    data = bytearray(actor.read_bytes()); data[0] ^= 0xFF
    actor.write_bytes(bytes(data))
    out2 = a_bad / "output"; out2.mkdir()
    (a_bad / "input").mkdir()
    jobs2 = [{"arm": "A", "seed": 1, "scenario": "C0", "name": "A_s1_C0",
              "models": str(slot2), "source": str(a_bad), "output": str(out2 / "A_s1_C0")}]
    fx2 = EVIDENCE / "fixture_a_bad_actor.json"
    rp2 = EVIDENCE / "report_a_bad_actor.json"
    write_fx(fx2, a_bad, slot2, a_bad)
    p2 = run_preflight(fx2, rp2)
    (EVIDENCE / "log_a_bad_actor.txt").write_text((p2.stdout or "") + "\n" + (p2.stderr or ""), encoding="utf-8")
    rep2 = json.loads(rp2.read_text(encoding="utf-8")) if rp2.exists() else {"ok": True, "errors": []}
    results["bad_actor"] = {"rc": p2.returncode, "ok": rep2.get("ok"), "errors": rep2.get("errors", [])[:8]}

    # missing actor file on the copy
    a_miss = WORK / "a_missing"
    slot3 = copy_a(a_miss)
    (slot3 / "actor_agent1.pt").unlink()
    out3 = a_miss / "output"; out3.mkdir()
    (a_miss / "input").mkdir()
    jobs3 = [{"arm": "A", "seed": 1, "scenario": "C0", "name": "A_s1_C0",
              "models": str(slot3), "source": str(a_miss), "output": str(out3 / "A_s1_C0")}]
    fx3 = EVIDENCE / "fixture_a_missing.json"
    rp3 = EVIDENCE / "report_a_missing.json"
    write_fx(fx3, a_miss, slot3, a_miss)
    p3 = run_preflight(fx3, rp3)
    (EVIDENCE / "log_a_missing.txt").write_text((p3.stdout or "") + "\n" + (p3.stderr or ""), encoding="utf-8")
    rep3 = json.loads(rp3.read_text(encoding="utf-8")) if rp3.exists() else {"ok": True, "errors": []}
    results["missing"] = {"rc": p3.returncode, "ok": rep3.get("ok"), "errors": rep3.get("errors", [])[:8]}

    after = snapshot_official()
    results["official_unchanged"] = before == after
    results["pass"] = (
        results["official_unchanged"]
        and results["intact"]["ok"] is True
        and results["bad_actor"]["ok"] is False
        and results["missing"]["ok"] is False
    )
    (EVIDENCE / "NEGATIVE_TEST_SUMMARY.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if not results["pass"]:
        raise SystemExit("negative preflight tests failed")
    print("NEGATIVE_TESTS_PASS")

if __name__ == "__main__":
    main()

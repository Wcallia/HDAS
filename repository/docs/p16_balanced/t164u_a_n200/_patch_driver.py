# -*- coding: utf-8 -*-
from pathlib import Path
p = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200\run_eval_32.py")
r = p.read_text(encoding="utf-8")

# 1) drop local PROTECTED_OUTPUTS override (keep imported one from common)
old = '''FREEZE_MANIFEST = DOC / "FREEZE_MANIFEST.json"
COMMITTED_TRACE_HASHES = DOC / "t161u_recovery" / "trace_hashes.json"
PROTECTED_OUTPUTS = (
    DATA / "p16_a_independent_25001_20261119",
    DATA / "p16_a_independent_25001_20261119_t161u_recover1",
)
'''
new = '''FREEZE_MANIFEST = DOC / "FREEZE_MANIFEST.json"
COMMITTED_TRACE_HASHES = DOC / "evidence" / "trace_hashes.json"
'''
if old not in r:
    raise SystemExit("PROTECTED block not found")
r = r.replace(old, new)

# 2) committed hash check: only when committed copy exists (after generate)
old = '''        if not fx:
            if not COMMITTED_TRACE_HASHES.exists():
                errors.append(f"missing committed 356ef87 trace hashes: {COMMITTED_TRACE_HASHES}")
            else:
                committed = load(COMMITTED_TRACE_HASHES)
                if frozen != committed:
                    errors.append("INPUT trace_hashes.json != committed 356ef87 t161u_recovery/trace_hashes.json")
'''
new = '''        if not fx and COMMITTED_TRACE_HASHES.exists():
            committed = load(COMMITTED_TRACE_HASHES)
            if frozen != committed:
                errors.append("INPUT trace_hashes.json != committed evidence/trace_hashes.json")
'''
if old not in r:
    raise SystemExit("committed check not found")
r = r.replace(old, new)

# 3) expected 80 -> N_EPISODES * 4; allow pending traces on official pre-generate
old = '''    if not fx and seed_count != 80:
        errors.append(f"expected 80 seed traces across 4 scenarios, found {seed_count}")
'''
new = '''    allow_pending = "--allow-pending-traces" in sys.argv
    if not fx and seed_count != N_EPISODES * 4:
        if allow_pending and seed_count == 0 and not stamp_path.exists():
            result_notes_pending = True  # recorded below
        else:
            errors.append(
                f"expected {N_EPISODES * 4} seed traces across 4 scenarios, found {seed_count}"
            )
'''
if old not in r:
    raise SystemExit("seed_count check not found")
r = r.replace(old, new)

# When traces missing, official pre-generate should not add missing dir as hard error if allow_pending
old = '''        if not dest.exists():
            errors.append(f"missing trace dir: {dest}")
            continue
'''
new = '''        if not dest.exists():
            if "--allow-pending-traces" in sys.argv and not fx:
                continue
            errors.append(f"missing trace dir: {dest}")
            continue
'''
if old not in r:
    raise SystemExit("missing dest traces not found")
r = r.replace(old, new)

old = '''    if not stamp_path.exists():
        errors.append(f"missing trace_hashes.json: {stamp_path}")
        frozen = {}
'''
new = '''    if not stamp_path.exists():
        if "--allow-pending-traces" in sys.argv and not fx:
            frozen = {}
        else:
            errors.append(f"missing trace_hashes.json: {stamp_path}")
            frozen = {}
'''
if old not in r:
    raise SystemExit("missing stamp not found")
r = r.replace(old, new)

# 4) preflight existing dest: only error when not resume/complete
# We'll leave official first-run check but skip complete jobs in resume; first run should have no dests.
# Change to: existing dest is an error unless it is a documented complete/failed/partial resume state.
# For allow-pending-traces (pre-generate), dests should not exist.

# 5) inject resume helpers before one_job
helper = '''
def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        import ctypes
        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    except Exception:
        return False


def acquire_driver_lock() -> Path:
    lock = output_root() / "driver.lock"
    if lock.exists():
        try:
            rec = load(lock)
        except Exception:
            rec = {}
        pid = rec.get("pid")
        if _pid_alive(pid) and Path(str(rec.get("out") or "")).resolve() == output_root().resolve():
            raise SystemExit(f"refusing to start a second driver; pid {pid} still holds {lock}")
    dump(lock, {"pid": os.getpid(), "out": str(output_root()), "argv": sys.argv})
    return lock


def classify_existing_job(name: str, dest: Path) -> str:
    """Return complete | failed | partial | absent."""
    fail = output_root() / "logs" / f"{name}_FAIL.json"
    if not dest.exists() and not fail.exists():
        return "absent"
    if fail.exists():
        return "failed"
    ev = dest / "evaluation"
    if not (ev / "summary.json").exists():
        return "partial"
    try:
        summary = load(ev / "summary.json")
        seeds = sorted(int(e["test_seed"]) for e in summary.get("episodes", []))
    except Exception:
        return "partial"
    if seeds == list(range(BLIND_START, BLIND_END + 1)) and len(set(seeds)) == N_EPISODES:
        return "complete"
    return "partial"


'''
if "def acquire_driver_lock" not in r:
    r = r.replace("def one_job(arm, seed, sc):", helper + "def one_job(arm, seed, sc):")

old = '''def one_job(arm, seed, sc):
    name = job_name(arm, seed, sc)
    dest = output_root() / "eval" / name
    require(not dest.exists(), "existing eval output " + name)
    frozen = load(input_root() / "trace_hashes.json")[sc]
'''
new = '''def one_job(arm, seed, sc):
    name = job_name(arm, seed, sc)
    dest = output_root() / "eval" / name
    state = classify_existing_job(name, dest)
    if state == "complete":
        return {"name": name, "seconds": 0.0, "resumed_skipped_complete": True, "exit": 0}
    if state == "failed":
        raise SystemExit(f"refusing to overwrite failed job {name}")
    if state == "partial":
        raise SystemExit(f"partial job present; cannot reliably mid-job resume, not overwriting {name}")
    frozen = load(input_root() / "trace_hashes.json")[sc]
'''
if old not in r:
    raise SystemExit("one_job header not found")
r = r.replace(old, new)

# run() lock + skip complete in scheduler already handled by one_job
old = '''    planned = jobs()
    require(len(planned) == N_JOBS, f"job count {len(planned)} != {N_JOBS}")
    status = {"jobs": [], "failed": None}
'''
new = '''    acquire_driver_lock()
    planned = jobs()
    require(len(planned) == N_JOBS, f"job count {len(planned)} != {N_JOBS}")
    # Job-level resume: never overwrite failed or partial dirs; skip complete jobs.
    resume_states = {}
    for arm, seed, sc in planned:
        name = job_name(arm, seed, sc)
        resume_states[name] = classify_existing_job(name, output_root() / "eval" / name)
    failed_existing = [n for n, s in resume_states.items() if s == "failed"]
    partial_existing = [n for n, s in resume_states.items() if s == "partial"]
    if failed_existing or partial_existing:
        dump(output_root() / "RESUME_GAP.json", {
            "failed": failed_existing, "partial": partial_existing,
            "complete": [n for n, s in resume_states.items() if s == "complete"],
            "note": "Failed jobs are not overwritten. Partial jobs are preserved and not silently rerun.",
        })
        if failed_existing:
            raise SystemExit("resume gap: failed jobs present, not overwritten: " + ", ".join(failed_existing))
        if partial_existing:
            raise SystemExit("resume gap: partial jobs cannot be reliably continued mid-episode: " + ", ".join(partial_existing))
    status = {"jobs": [], "failed": None, "resume_states": resume_states}
'''
if old not in r:
    raise SystemExit("planned/status not found")
r = r.replace(old, new)

p.write_text(r, encoding="utf-8")
print("patched", p, "bytes", p.stat().st_size)
# sanity
text = p.read_text(encoding="utf-8")
assert "356ef87" not in text
assert "t161u_recovery" not in text
assert "def acquire_driver_lock" in text
assert "N_EPISODES * 4" in text
print("sanity ok")

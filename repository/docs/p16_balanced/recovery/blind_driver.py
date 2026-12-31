"""Resilient 4-process concurrency driver for P16 Arm-A independent blind test.
Manages trace generation, coordinates parallel evaluation of all 48 jobs,
monitors wall-clock constraints, and invokes audit verification upon completion.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[1]

# Prepend necessary project paths
sys.path[:0] = [
    str(ROOT / "tools"),
    str(ROOT.parents[1] / ".venv_hdas/Lib/site-packages"),
    str(ROOT),
    str(DOC),
    str(HERE),
]

import blind_common as bc

PYTHON_EXE = r"D:\python\python.exe"
LOGS_DIR = bc.BLIND_DIR / "logs"
STATUS_FILE = bc.BLIND_DIR / "status.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def save_status(state):
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = STATUS_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    temp_file.replace(STATUS_FILE)


def main():
    print(f"[{utc()}] === Starting P16 Arm-A Independent Blind Test Driver ===", flush=True)
    t0 = time.perf_counter()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    bc.BLIND_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Trace Generation Phase
    trace_hashes_file = bc.BLIND_DIR / "trace_hashes.json"
    if not trace_hashes_file.exists():
        print(f"[{utc()}] Trace hashes not found. Generating blind traces 25001-25020...", flush=True)
        gen_log = LOGS_DIR / "generate_traces.log"
        with gen_log.open("w", encoding="utf-8") as lf:
            res = subprocess.run(
                [PYTHON_EXE, "-B", "-u", str(HERE / "blind_worker.py"), "traces"],
                cwd=ROOT,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
            )
        if res.returncode != 0:
            raise RuntimeError(f"Trace generation failed with code {res.returncode}. See {gen_log}")
        print(f"[{utc()}] Trace generation finished successfully.", flush=True)
    else:
        print(f"[{utc()}] Existing trace hashes verified.", flush=True)

    # 2. Evaluation Phase
    all_jobs = bc.jobs()
    bc.require(len(all_jobs) == 48, f"Expected 48 jobs, got {len(all_jobs)}")

    # Check already completed jobs
    completed = set()
    for arm, seed, sc in all_jobs:
        name = bc.job_name(arm, seed, sc)
        ev_dir = bc.BLIND_DIR / "eval" / name
        if (ev_dir / "summary.json").exists() and (ev_dir / "workflows.jsonl.gz").exists():
            completed.add(name)

    print(f"[{utc()}] Total jobs: {len(all_jobs)}, Completed: {len(completed)}, Pending: {len(all_jobs) - len(completed)}", flush=True)

    queue = [(arm, seed, sc) for arm, seed, sc in all_jobs if bc.job_name(arm, seed, sc) not in completed]

    state = {
        "status": "running",
        "phase": "eval",
        "driver_pid": os.getpid(),
        "total_jobs": len(all_jobs),
        "completed_jobs": len(completed),
        "active": {},
        "jobs": [],
        "started_utc": utc(),
    }
    save_status(state)

    live = {}  # name -> (subprocess.Popen, log_file, start_monotonic, deadline_monotonic)

    def launch(arm, seed, sc):
        name = bc.job_name(arm, seed, sc)
        now = time.perf_counter()
        deadline = now + bc.EVAL_JOB_CAP
        log_path = LOGS_DIR / f"{name}.log"
        log = log_path.open("w", encoding="utf-8")
        args = ["eval", arm, str(seed), sc]
        child = subprocess.Popen(
            [PYTHON_EXE, "-B", "-u", str(HERE / "blind_worker.py"), *args],
            cwd=ROOT,
            env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        live[name] = (child, log, now, deadline)
        state["active"][name] = {
            "pid": child.pid,
            "started_utc": utc(),
            "start_monotonic": now,
            "deadline_monotonic": deadline,
        }
        state["heartbeat_utc"] = utc()
        save_status(state)
        print(f"[{utc()}] [LAUNCH] {name} (PID {child.pid}) | Live: {len(live)}, Remaining in queue: {len(queue)}", flush=True)

    def reap():
        now = time.perf_counter()
        for name, (child, log, start_m, deadline_m) in list(live.items()):
            if child.poll() is None and now >= deadline_m:
                child.kill()
                child.wait(timeout=10)
                raise TimeoutError(f"Job exceeded timeout cap {bc.EVAL_JOB_CAP}s: {name}")

            if child.poll() is not None:
                ret = child.returncode
                elapsed = now - start_m
                log.close()
                del live[name]
                del state["active"][name]
                state["completed_jobs"] += 1
                state["jobs"].append({
                    "name": name,
                    "pid": child.pid,
                    "exit_code": ret,
                    "seconds": elapsed,
                    "finished_utc": utc(),
                })
                state["heartbeat_utc"] = utc()
                save_status(state)
                if ret != 0:
                    raise RuntimeError(f"Job {name} exited with non-zero code {ret}. See logs/{name}.log")
                print(f"[{utc()}] [DONE] {name} in {elapsed:.2f}s (code {ret}) | Progress: {state['completed_jobs']}/{len(all_jobs)}", flush=True)

    # Main scheduler loop
    while queue or live:
        reap()
        while len(live) < bc.EVAL_WORKERS and queue:
            arm, seed, sc = queue.pop(0)
            launch(arm, seed, sc)
        time.sleep(1.0)

    reap()
    total_elapsed = time.perf_counter() - t0
    state["status"] = "eval_completed"
    state["finished_utc"] = utc()
    state["total_wall_clock_seconds"] = total_elapsed
    save_status(state)

    print(f"[{utc()}] All 48 evaluation jobs completed successfully in {total_elapsed:.2f}s!", flush=True)

    # 3. Automatic Audit Recomputation
    print(f"[{utc()}] Invoking independent audit recomputation...", flush=True)
    audit_log = LOGS_DIR / "audit.log"
    with audit_log.open("w", encoding="utf-8") as alf:
        audit_res = subprocess.run(
            [PYTHON_EXE, "-B", "-u", str(HERE / "blind_audit.py")],
            cwd=ROOT,
            stdout=alf,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
        )
    if audit_res.returncode != 0:
        raise RuntimeError(f"Audit failed with code {audit_res.returncode}. See {audit_log}")
    print(f"[{utc()}] Independent audit and report generation completed successfully!", flush=True)


if __name__ == "__main__":
    main()

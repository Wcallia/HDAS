# -*- coding: utf-8 -*-
"""Resumable P14 baseline retrain driver (Flat-MAPPO + Adapted MADQN).

Starts at most one new job per device class. Never deletes or overwrites old runs.
If a seed is already complete, skip it. If a live process owns a run, do not
start a duplicate. If a directory exists but is incomplete and no process is
alive, leave it in place and do not auto-retry (report interrupted).
Training only — this driver never evaluates on 10041-10060 or any ledger range.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p14_eft_kl_20261112\baselines")
LOG_DIR = DATA / "logs"


def flat_cmd(out, seed):
    return [
        str(PY), str(REPO / "tools" / "revision_experiment.py"), "train",
        "--case", "flat_hist", "--seed", str(seed), "--steps", "24000",
        "--preset", "settingC",
        "--env_flags", "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0",
        "--output", str(out), "--device", "cuda",
    ]


def madqn_cmd(out, seed):
    return [
        str(PY), str(REPO / "tools" / "c0_r1_madqn.py"), "train",
        "--seed", str(seed), "--steps", "24000",
        "--output", str(out), "--device", "cpu",
    ]


JOBS = [
    {"name": "flat_s1", "method": "flat_hist", "seed": 1, "steps": 24000, "device": "cuda",
     "cwd": str(REPO), "cmd": lambda out: flat_cmd(out, 1)},
    {"name": "flat_s2", "method": "flat_hist", "seed": 2, "steps": 24000, "device": "cuda",
     "cwd": str(REPO), "cmd": lambda out: flat_cmd(out, 2)},
    {"name": "flat_s3", "method": "flat_hist", "seed": 3, "steps": 24000, "device": "cuda",
     "cwd": str(REPO), "cmd": lambda out: flat_cmd(out, 3)},
    {"name": "madqn_s1", "method": "adapted_madqn", "seed": 1, "steps": 24000, "device": "cpu",
     "cwd": str(REPO / "tools"), "cmd": lambda out: madqn_cmd(out, 1)},
    {"name": "madqn_s2", "method": "adapted_madqn", "seed": 2, "steps": 24000, "device": "cpu",
     "cwd": str(REPO / "tools"), "cmd": lambda out: madqn_cmd(out, 2)},
    {"name": "madqn_s3", "method": "adapted_madqn", "seed": 3, "steps": 24000, "device": "cpu",
     "cwd": str(REPO / "tools"), "cmd": lambda out: madqn_cmd(out, 3)},
]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def out_dir(job):
    return DATA / job["name"]


def pid_path(job):
    return LOG_DIR / (job["name"] + ".pid")


def log_path(job):
    return LOG_DIR / (job["name"] + ".log")


def is_pid_alive(pid: int) -> bool:
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        SYNCHRONIZE = 0x00100000
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if handle:
            kernel32.CloseHandle(handle)
            return True
        return False
    except Exception:
        try:
            os.kill(int(pid), 0)
            return True
        except Exception:
            return False


def running_pid(job):
    p = pid_path(job)
    if not p.exists():
        return None
    try:
        pid = int(p.read_text(encoding="utf-8").strip().splitlines()[0])
    except Exception:
        return None
    if is_pid_alive(pid):
        return pid
    return None


def classify(job):
    d = out_dir(job)
    pid = running_pid(job)
    if (d / "complete.json").exists():
        return "complete", pid
    if pid is not None:
        return "running", pid
    if d.exists():
        return "interrupted", pid
    return "pending", None


def status():
    rows = []
    for job in JOBS:
        st, pid = classify(job)
        rows.append({
            "name": job["name"],
            "method": job["method"],
            "seed": job["seed"],
            "steps": job["steps"],
            "device": job["device"],
            "status": st,
            "pid": pid,
            "output": str(out_dir(job)),
        })
    return rows


def write_status():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"time": now(), "jobs": status()}
    (DATA / "driver_status.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def start_next():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows = status()
    cuda_busy = any(r["status"] == "running" and r["device"] == "cuda" for r in rows)
    cpu_busy = any(r["status"] == "running" and r["device"] == "cpu" for r in rows)
    started = []
    started_cuda = False
    started_cpu = False
    for job, row in zip(JOBS, rows):
        if row["status"] != "pending":
            continue
        if job["device"] == "cuda" and (cuda_busy or started_cuda):
            continue
        if job["device"] == "cpu" and (cpu_busy or started_cpu):
            continue
        out = out_dir(job)
        if out.exists():
            continue
        lp = log_path(job)
        cmd = job["cmd"](out)
        env = os.environ.copy()
        # An empty CUDA_VISIBLE_DEVICES hides every GPU; pop it so Flat-
        # MAPPO can use cuda. Do not set it to an empty string.
        cv = env.get("CUDA_VISIBLE_DEVICES")
        if cv is not None and str(cv).strip() == "":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK"):
            env.pop(k, None)
        logf = open(lp, "a", encoding="utf-8")
        logf.write("\n===== %s START %s =====\n" % (now(), job["name"]))
        logf.write("CMD " + " ".join(cmd) + "\n")
        logf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=job["cwd"],
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
        )
        pid_path(job).write_text(str(proc.pid) + "\n" + now() + "\n", encoding="utf-8")
        started.append({"name": job["name"], "pid": proc.pid, "log": str(lp), "device": job["device"]})
        if job["device"] == "cuda":
            started_cuda = True
        else:
            started_cpu = True
    payload = write_status()
    payload["started"] = started
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--status", action="store_true")
    p.add_argument("--start-next", action="store_true")
    cli = p.parse_args()
    if cli.start_next:
        payload = start_next()
    else:
        payload = write_status()
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

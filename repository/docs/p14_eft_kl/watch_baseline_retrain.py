# -*- coding: utf-8 -*-
"""Poll the P14 baseline retrain driver and start the next pending job.

Does not kill or duplicate a running job. Does not auto-retry interrupted
jobs. Writes a heartbeat and exits 0 when every job is complete, or 2 if
any job is interrupted/failed and nothing remains running or pending.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
DRIVER = ROOT / "docs" / "p14_eft_kl" / "run_baseline_retrain.py"
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p14_eft_kl_20261112\baselines")
LOG = DATA / "logs" / "watcher.log"


def log(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + m
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_driver(flag):
    r = subprocess.run([PY, str(DRIVER), flag], cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        log("driver %s exit=%s stderr=%s" % (flag, r.returncode, r.stderr[-400:]))
        return None
    try:
        return json.loads(r.stdout)
    except Exception as e:
        log("driver %s json fail %r stdout=%s" % (flag, e, r.stdout[-400:]))
        return None


def main():
    interval = 60
    log("watcher start")
    while True:
        payload = run_driver("--start-next")
        if payload is None:
            time.sleep(interval)
            continue
        jobs = payload.get("jobs") or []
        started = payload.get("started") or []
        if started:
            log("started %s" % started)
        summary = {j["name"]: j["status"] for j in jobs}
        log("status %s" % summary)
        (DATA / "watcher_status.json").write_text(
            json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": jobs, "started": started}, indent=2),
            encoding="utf-8",
        )
        states = [j["status"] for j in jobs]
        if states and all(s == "complete" for s in states):
            log("all complete")
            return 0
        if not any(s in ("running", "pending") for s in states):
            log("no running/pending jobs remain; interrupted or failed present")
            return 2
        time.sleep(interval)


if __name__ == "__main__":
    sys.exit(main())

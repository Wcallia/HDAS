#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only official-index status checker. Does not start or resume any driver."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = json.loads((HERE / "official_job_names.json").read_text(encoding="utf-8"))
INDEX = json.loads((HERE / "evidence/t178u_attempt2/RESULT_INDEX.json").read_text(encoding="utf-8"))


def main() -> int:
    jobs = NAMES["official_index_32"]
    print("OFFICIAL_JOBS", len(jobs))
    print("JOB_NAME_RULE", NAMES["job_name_rule"])
    print("DO_NOT_USE", "heft_s0_* / cloud_greedy_s0_*")
    missing = []
    complete = []
    index_jobs = INDEX["jobs"]
    for spec in jobs:
        name = spec["job"]
        entry = index_jobs.get(name)
        if not isinstance(entry, dict):
            print(f"NO_INDEX_PATH {name}")
            missing.append(name)
            continue
        path = Path(entry["official_path"])
        ev = path / "evaluation"
        summary = ev / "summary.json"
        workflows = ev / "workflows.jsonl"
        ok = summary.is_file() and workflows.is_file()
        print(f"{'COMPLETE' if ok else 'INCOMPLETE'} {name} {path}")
        (complete if ok else missing).append(name)
    print("COMPLETE", len(complete), "MISSING_OR_INCOMPLETE", len(missing))
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())

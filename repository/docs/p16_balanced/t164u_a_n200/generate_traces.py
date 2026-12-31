"""Generate 26001-26200 traces for four scenarios. Run only after the freeze commit."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from common import (
    BLIND_END, BLIND_START, N_EPISODES, OUT, PYTHON, ROOT, SCENARIOS, SETTINGS, TRACE_CAP_S,
    dump, require, sha256_file, trace_dir,
)


def pop_empty_cuda():
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        os.environ.pop("CUDA_VISIBLE_DEVICES")


def main():
    pop_empty_cuda()
    require(sys.argv[-1:] != ["--from-eval"], "generate_traces is a standalone step")
    stamp = {}
    for sc in SCENARIOS:
        dest_parent = OUT / "traces" / sc
        dest = trace_dir(sc)
        if dest.exists():
            existing = list(dest.glob("test_seed_*.json"))
            require(len(existing) == 0, "refusing to overwrite existing traces in " + str(dest))
        slack, tasks, ratio = SETTINGS[sc]
        cmd = [
            str(PYTHON), "-B", "-u", str(ROOT / "tools" / "generate_workflow_traces.py"),
            "--preset", "settingC",
            "--seed_start", str(BLIND_START), "--seed_end", str(BLIND_END),
            "--deadline_slack", str(slack), "--dag_num_tasks", str(tasks),
            "--dag_ratio", str(ratio), "--out_root", str(dest_parent),
        ]
        log = OUT / "logs" / f"generate_{sc}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print("RUN", " ".join(cmd), flush=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=TRACE_CAP_S)
        if proc.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            dump(OUT / "logs" / f"generate_{sc}_FAIL.json", {"exit_code": proc.returncode, "tail": tail})
            raise SystemExit(f"trace generation failed sc={sc} exit={proc.returncode}")
        files = sorted(dest.glob("test_seed_*.json"))
        require(len(files) == N_EPISODES, "expected %d traces in " % N_EPISODES + str(dest))
        seeds = [int(p.stem.split("_")[-1]) for p in files]
        require(seeds == list(range(BLIND_START, BLIND_END + 1)), "seed identity in " + sc)
        hashes = {p.name: sha256_file(p) for p in dest.glob("*.json")}
        stamp[sc] = hashes
    dump(OUT / "trace_hashes.json", stamp)
    dump(DOC_EVIDENCE(), stamp)
    print("TRACES FROZEN", OUT / "trace_hashes.json", flush=True)


def DOC_EVIDENCE():
    from common import DOC
    p = DOC / "evidence"
    p.mkdir(parents=True, exist_ok=True)
    return p / "trace_hashes.json"


if __name__ == "__main__":
    main()

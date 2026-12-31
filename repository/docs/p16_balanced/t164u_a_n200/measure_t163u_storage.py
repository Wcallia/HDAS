# -*- coding: utf-8 -*-
"""t164u: measure last official eval storage and parse timing logs. Read-only on data."""
from __future__ import annotations
import json, os, re
from collections import defaultdict
from pathlib import Path

EVAL = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t163u_eval1")
OUT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200\evidence")

def walk_stats(root: Path):
    by_ext = defaultdict(lambda: {"bytes": 0, "n": 0})
    by_job = {}
    large = []
    if not root.exists():
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        job = rel.parts[0] if rel.parts else "_root"
        rec = by_job.setdefault(job, {"bytes": 0, "n": 0, "ext": defaultdict(int)})
        for fn in filenames:
            p = Path(dirpath) / fn
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            ext = p.suffix.lower() or "noext"
            by_ext[ext]["bytes"] += sz
            by_ext[ext]["n"] += 1
            rec["bytes"] += sz
            rec["n"] += 1
            rec["ext"][ext] += sz
            if sz >= 2_000_000:
                large.append({"bytes": sz, "rel": str(p.relative_to(root))})
    for rec in by_job.values():
        rec["ext"] = dict(rec["ext"])
    return {
        "by_ext": dict(by_ext),
        "by_job": by_job,
        "large_files": sorted(large, key=lambda x: -x["bytes"]),
    }

payload = {"eval_root": str(EVAL)}
payload["eval"] = walk_stats(EVAL / "eval")
# traces
sizes = []
tr = EVAL / "traces"
if tr.exists():
    for p in tr.rglob("test_seed_*.json"):
        sizes.append(p.stat().st_size)
payload["traces"] = {
    "n": len(sizes),
    "bytes": sum(sizes),
    "avg": (sum(sizes) / len(sizes) if sizes else None),
    "min": (min(sizes) if sizes else None),
    "max": (max(sizes) if sizes else None),
}

# example job file list (names only + sizes)
jobs = sorted([p for p in (EVAL / "eval").iterdir() if p.is_dir()]) if (EVAL / "eval").exists() else []
payload["n_job_dirs"] = len(jobs)
if jobs:
    example = jobs[0]
    files = []
    for dirpath, dirnames, filenames in os.walk(example):
        for fn in filenames:
            p = Path(dirpath) / fn
            files.append({"rel": str(p.relative_to(example)), "bytes": p.stat().st_size})
    payload["example_job"] = {"name": example.name, "files": files}

# logs timing
log_dir = EVAL / "logs"
log_info = []
time_re = re.compile(r"(20\d{2}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})")
for p in sorted(log_dir.glob("*")) if log_dir.exists() else []:
    if not p.is_file():
        continue
    text = p.read_text(encoding="utf-8", errors="replace")
    times = time_re.findall(text)
    log_info.append({
        "name": p.name,
        "bytes": p.stat().st_size,
        "lines": text.count("\n"),
        "first_ts": times[0] if times else None,
        "last_ts": times[-1] if times else None,
        "head": text.splitlines()[:8],
        "tail": text.splitlines()[-12:],
    })
payload["logs"] = log_info

# eval_status if present
for name in ("eval_status.json", "preflight.json"):
    p = EVAL / name
    if p.exists():
        payload[name] = json.loads(p.read_text(encoding="utf-8"))

(OUT / "t163u_storage_timing_extract.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
)
print("WROTE", OUT / "t163u_storage_timing_extract.json")
print("n_jobs", payload["n_job_dirs"])
if payload["eval"]:
    total = sum(v["bytes"] for v in payload["eval"]["by_ext"].values())
    print("eval_bytes", total, "MiB", round(total/1024**2, 2))
    for ext, d in sorted(payload["eval"]["by_ext"].items(), key=lambda x: -x[1]["bytes"]):
        print(f"  ext {ext} n={d['n']} MiB={d['bytes']/1024**2:.2f}")
print("traces", payload["traces"])
print("n_logs", len(log_info))
for rec in log_info:
    print(" LOG", rec["name"], rec["bytes"], rec["first_ts"], rec["last_ts"])

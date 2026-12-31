# -*- coding: utf-8 -*-
"""Independent recomputation of WSR/AMS/CDC from per-workflow records.

Does NOT import the analysis module and does NOT trust summary.json: it reads
`evaluation/workflows.jsonl` (one row per admitted workflow) and recomputes the
official definitions, then compares against summary.json as a consistency check.

Definitions (tools/revision_experiment.py::workflow_record / evaluate):
  success   = completed and makespan <= deadline_relative
  WSR_ep    = 100 * sum(success) / admitted            (per test seed)
  WSR_pool  = 100 * sum(success) / all admitted
  AMS       = mean(makespan) over completed workflows
  CDC       = mean(cdc_kb) over completed workflows

Writes evidence/recompute_check.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE / "eval"
CELLS = ("n8_M4", "n20_M4", "n8_M8", "n20_M8")
SEEDS = (1, 2, 3, 4)
BASELINES = ("heft", "cloud_greedy")


def recompute(job_dir: Path) -> dict:
    wf = job_dir / "evaluation/workflows.jsonl"
    rows = [json.loads(l) for l in wf.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_seed = {}
    for r in rows:
        by_seed.setdefault(int(r["test_seed"]), []).append(r)
    episodes = []
    for seed in sorted(by_seed):
        rs = by_seed[seed]
        succ = sum(1 for r in rs if r["success"])
        comp = [r for r in rs if r["completed"]]
        episodes.append({
            "test_seed": seed,
            "admitted": len(rs),
            "success": succ,
            "WSR": 100.0 * succ / max(len(rs), 1),
            "AMS": (sum(float(r["makespan"]) for r in comp) / len(comp)) if comp else None,
            "CDC": (sum(float(r["cdc_kb"]) for r in comp) / len(comp)) if comp else None,
        })
    comp_all = [r for r in rows if r["completed"]]
    return {
        "admitted": len(rows),
        "completed": len(comp_all),
        "successful": sum(1 for r in rows if r["success"]),
        "WSR": 100.0 * sum(1 for r in rows if r["success"]) / max(len(rows), 1),
        "AMS": (sum(float(r["makespan"]) for r in comp_all) / len(comp_all)) if comp_all else None,
        "CDC": (sum(float(r["cdc_kb"]) for r in comp_all) / len(comp_all)) if comp_all else None,
        "episodes": episodes,
    }


def close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    report = {"schema": "grid_recompute_v1", "jobs": {}, "mismatches": []}
    jobs = [f"U_s{s}_{c}" for s in SEEDS for c in CELLS] + \
           [f"{b}_{c}" for b in BASELINES for c in CELLS]
    for name in jobs:
        jd = EVAL / name
        sp = jd / "evaluation/summary.json"
        if not sp.is_file():
            continue
        summ = json.loads(sp.read_text(encoding="utf-8"))
        rec = recompute(jd)
        row = {"WSR": [rec["WSR"], summ["WSR"]], "AMS": [rec["AMS"], summ["AMS"]],
               "CDC": [rec["CDC"], summ["CDC"]],
               "admitted": [rec["admitted"], summ["admitted"]],
               "completed": [rec["completed"], summ["completed"]]}
        ok = all(close(rec[k], summ[k]) for k in ("WSR", "AMS", "CDC")) and \
            rec["admitted"] == summ["admitted"] and rec["completed"] == summ["completed"]
        ep_ok = True
        if len(rec["episodes"]) == len(summ["episodes"]):
            for a, b in zip(rec["episodes"], summ["episodes"]):
                if a["test_seed"] != b["test_seed"] or not close(a["WSR"], b["WSR"]) \
                        or not close(a["AMS"], b["AMS"]) or not close(a["CDC"], b["CDC"]) \
                        or a["admitted"] != b["admitted"]:
                    ep_ok = False
                    break
        else:
            ep_ok = False
        report["jobs"][name] = {"ok": ok and ep_ok, "top_level": row,
                                "n_episodes": len(rec["episodes"]),
                                "episode_level_match": ep_ok}
        if not (ok and ep_ok):
            report["mismatches"].append(name)
    report["pass_"] = not report["mismatches"] and len(report["jobs"]) >= 24
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence/recompute_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"jobs": len(report["jobs"]), "pass": report["pass_"],
                      "mismatches": report["mismatches"]}, ensure_ascii=False))
    print("RECOMPUTE_PASS" if report["pass_"] else "RECOMPUTE_FAIL")


if __name__ == "__main__":
    main()

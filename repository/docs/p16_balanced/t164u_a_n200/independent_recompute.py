"""Independent recompute and t164u statistics from per-episode / per-workflow raw files.

Does not import the official P16 aggregator or gate scripts.
"""
from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

import stats as S
from common import (
    BLIND_END, BLIND_START, N_EPISODE_RECORDS, N_JOBS, OUT, SCENARIOS, dump, job_name,
    jobs, load, require, sha256_file, trace_dir,
)


def iter_workflows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def classify_workflow(rec):
    completed = bool(rec.get("completed"))
    success = bool(rec.get("success"))
    makespan = rec.get("makespan")
    deadline = rec.get("deadline_relative")
    if makespan is not None and deadline is not None:
        recomputed = bool(completed and float(makespan) <= float(deadline))
        if recomputed != success:
            raise RuntimeError(f"success flag mismatch wf={rec.get('workflow_id')} seed={rec.get('test_seed')}")
    if success and not completed:
        raise RuntimeError("success without completed")
    late = bool(completed and not success)
    status = str(rec.get("status") or "")
    unfinished = (not completed) and status not in {"failed", "fail"}
    failed = (not completed) and not unfinished
    # prefer explicit official style if status is known
    if status in {"unfinished", "active", "running"}:
        unfinished, failed = True, False
    if status in {"failed", "fail"}:
        unfinished, failed = False, True
    return {"success": success, "late": late, "failed": failed, "unfinished": unfinished, "completed": completed,
            "makespan": makespan, "cdc": rec.get("cdc_kb")}


def recompute_job(arm, seed, sc):
    name = job_name(arm, seed, sc)
    ev = OUT / "eval" / name / "evaluation"
    summary = load(ev / "summary.json")
    wf_path = ev / "workflows.jsonl"
    require(wf_path.exists(), "missing workflows.jsonl " + name)
    by_seed = defaultdict(list)
    for rec in iter_workflows(wf_path):
        by_seed[int(rec["test_seed"])].append(rec)
    official = {int(e["test_seed"]): e for e in summary["episodes"]}
    require(sorted(official) == list(range(BLIND_START, BLIND_END + 1)), "summary seeds " + name)
    require(sorted(by_seed) == list(range(BLIND_START, BLIND_END + 1)), "workflow seeds " + name)
    episodes = []
    for ts in range(BLIND_START, BLIND_END + 1):
        rows = by_seed[ts]
        ids = [r["workflow_id"] for r in rows]
        require(len(ids) == len(set(ids)), "duplicate workflow_id " + name + f" seed={ts}")
        admitted = len(rows)
        if admitted == 0:
            raise RuntimeError(f"zero_admitted {name} seed={ts}")
        tallies = [classify_workflow(r) for r in rows]
        success = sum(t["success"] for t in tallies)
        late = sum(t["late"] for t in tallies)
        failed = sum(t["failed"] for t in tallies)
        unfinished = sum(t["unfinished"] for t in tallies)
        completed = sum(t["completed"] for t in tallies)
        require(success + late == completed, "late/success/completed " + name)
        require(completed + failed + unfinished == admitted, "partition " + name)
        wsr = Fraction(success, admitted)
        completed_rows = [t for t in tallies if t["completed"]]
        ams = (sum(float(t["makespan"]) for t in completed_rows) / len(completed_rows)) if completed_rows else None
        cdc = (sum(float(t["cdc"]) for t in completed_rows) / len(completed_rows)) if completed_rows else None
        off = official[ts]
        if int(off["admitted"]) != admitted or int(off["success"]) != success:
            raise RuntimeError(f"official count mismatch {name} seed={ts} official={off} recomputed admitted={admitted} success={success}")
        episodes.append({
            "test_seed": ts,
            "admitted": admitted,
            "success": success,
            "late": late,
            "failed": failed,
            "unfinished": unfinished,
            "completed": completed,
            "WSR": str(wsr),
            "AMS": ams,
            "CDC": cdc,
            "exo_trail_sha256": off.get("exo_trail_sha256"),
        })
    return {"name": name, "arm": arm, "seed": seed, "scenario": sc, "episodes": episodes}


def arm_key(arm, seed):
    return f"{arm}_s{seed}" if seed else arm


def input_consistency():
    frozen = load(OUT / "trace_hashes.json")
    checks = []
    ok = True
    for sc in SCENARIOS:
        traces = {p.name: sha256_file(p) for p in trace_dir(sc).glob("*.json")}
        if traces != frozen[sc]:
            ok = False
            checks.append({"scenario": sc, "pass": False, "reason": "trace_hash_drift"})
            continue
        # exo and admitted pairing across arms for each seed
        by_seed = defaultdict(dict)
        for arm, seed, sc2 in jobs():
            if sc2 != sc:
                continue
            name = job_name(arm, seed, sc)
            ev = OUT / "eval" / name / "evaluation"
            summary = load(ev / "summary.json")
            for e in summary["episodes"]:
                by_seed[int(e["test_seed"])].setdefault("exo", set()).add(e["exo_trail_sha256"])
                by_seed[int(e["test_seed"])].setdefault("admitted", set()).add(int(e["admitted"]))
        for ts, rec in sorted(by_seed.items()):
            pass_exo = len(rec["exo"]) == 1 and None not in rec["exo"]
            if not pass_exo:
                ok = False
            checks.append({"scenario": sc, "test_seed": ts, "exo_unique": list(rec["exo"]), "pass_exo": pass_exo})
    return {"pass": ok, "checks": checks}


def main():
    require((OUT / "eval_status.json").exists(), "eval_status missing")
    st = load(OUT / "eval_status.json")
    require(st.get("pass_complete") is True and not st.get("failed"), "eval incomplete")
    planned = jobs()
    require(len(planned) == N_JOBS, "job count")
    all_jobs = [recompute_job(a, s, sc) for a, s, sc in planned]
    n_eps = sum(len(j["episodes"]) for j in all_jobs)
    require(n_eps == N_EPISODE_RECORDS, f"episode records {n_eps} != {N_EPISODE_RECORDS}")
    # episode_wsr[arm_key][scenario][seed] = Fraction
    episode_wsr = defaultdict(lambda: defaultdict(dict))
    per_model_sc = defaultdict(lambda: defaultdict(list))
    for job in all_jobs:
        key = arm_key(job["arm"], job["seed"])
        for e in job["episodes"]:
            wsr = Fraction(e["WSR"])
            episode_wsr[key][job["scenario"]][e["test_seed"]] = wsr
            per_model_sc[key][job["scenario"]].append(e)
    seeds = list(range(BLIND_START, BLIND_END + 1))
    # map keys used by stats.py
    remap = dict(episode_wsr)
    require(set(S.A_MODELS).issubset(remap), "A models missing")
    require(set(S.BASELINES).issubset(remap), "baselines missing")
    diffs = S.block_differences(remap, seeds)
    tests = {b: S.one_sample_ttest_greater(diffs[b]) for b in S.BASELINES}
    composites = {}
    for key in list(S.A_MODELS) + list(S.BASELINES):
        composites[key] = {
            "composite": str(S.model_composite(remap[key], seeds)),
            "composite_float": float(S.model_composite(remap[key], seeds)),
            "by_scenario": {sc: str(S.equal_mean([remap[key][sc][ts] for ts in seeds])) for sc in SCENARIOS},
        }
    a_mean = S.a_arm_composite(remap, seeds)
    baseline_means = {b: S.model_composite(remap[b], seeds) for b in S.BASELINES}
    consistency = input_consistency()
    integrity_ok = bool(consistency["pass"])
    notes = [] if integrity_ok else ["input_consistency_failed"]
    verdict = S.primary_verdict(a_mean, baseline_means, tests, integrity_ok, notes)
    boot = None
    if all(t.assessable for t in tests.values()):
        # t164u: no bootstrap procedure (not a gate, not carried forward).
    # descriptive extras: AMS/CDC/late/failed/unfinished (workflow counts, not tasks)
    descriptive = {}
    for key, scmap in per_model_sc.items():
        descriptive[key] = {}
        for sc, eps in scmap.items():
            descriptive[key][sc] = {
                "late": sum(e["late"] for e in eps),
                "failed": sum(e["failed"] for e in eps),
                "unfinished": sum(e["unfinished"] for e in eps),
                "success": sum(e["success"] for e in eps),
                "admitted": sum(e["admitted"] for e in eps),
                "AMS_mean_completed": _mean([e["AMS"] for e in eps if e["AMS"] is not None]),
                "CDC_mean_completed": _mean([e["CDC"] for e in eps if e["CDC"] is not None]),
            }
    result = {
        "verdict": verdict.status,
        "reasons": verdict.reasons,
        "A_composite": str(a_mean),
        "A_composite_float": float(a_mean),
        "composites": composites,
        "comparisons": verdict.comparisons,
        "tests": verdict.tests,
        "input_consistency": {"pass": consistency["pass"]},
        "n_jobs": N_JOBS,
        "n_episode_records": n_eps,
        "descriptive_workflow_counts": descriptive,
        "block_differences": {b: [str(x) for x in diffs[b]] for b in S.BASELINES},
        "numpy_version": np.__version__,
        "stats_script": str(Path(S.__file__).resolve()),
        "stats_sha256": sha256_file(Path(S.__file__).resolve()),
    }
    dump(OUT / "INDEPENDENT_RECOMPUTE.json", result)
    dump(OUT / "per_episode_recompute.json", all_jobs)
    # write input consistency full
    dump(OUT / "input_consistency.json", consistency)
    from common import DOC
    ev = DOC / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    dump(ev / "INDEPENDENT_RECOMPUTE.json", result)
    print("P16_A_INDEPENDENT", verdict.status, verdict.reasons, flush=True)
    if verdict.status == "NOT_ASSESSABLE":
        raise SystemExit(2)
    if verdict.status == "FAIL":
        raise SystemExit(5)
    raise SystemExit(0)


def _mean(xs):
    return (sum(xs) / len(xs)) if xs else None


if __name__ == "__main__":
    main()

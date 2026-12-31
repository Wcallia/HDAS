# -*- coding: utf-8 -*-
"""t178u official-index independent recompute.

Uses frozen stats.py and the same workflow-classification rules as
independent_recompute.py. Job paths come from the precommitted RESULT_INDEX
(original 4 A_s1 + attempt2 28). Does not modify frozen stats/eval code,
does not write into the original OUT, and does not include the 328 failed
first-attempt records.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from fractions import Fraction
from pathlib import Path

SH = timezone(timedelta(hours=8))
DOC = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200")
sys.path.insert(0, str(DOC))
import common as C
import stats as S
# Frozen independent_recompute.py is not imported: that file has a pre-existing
# IndentationError after a comment-only "no bootstrap" branch. Classification
# rules below are copied verbatim so frozen stats.py and eval code stay unmodified.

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
    if status in {"unfinished", "active", "running"}:
        unfinished, failed = True, False
    if status in {"failed", "fail"}:
        unfinished, failed = False, True
    return {"success": success, "late": late, "failed": failed, "unfinished": unfinished, "completed": completed,
            "makespan": makespan, "cdc": rec.get("cdc_kb")}


def arm_key(arm, seed):
    return f"{arm}_s{seed}" if seed else arm


ORIG = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
NEW = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2")
INDEX = DOC / "evidence" / "t178u_attempt2" / "RESULT_INDEX.json"
EVID = DOC / "evidence" / "t178u_attempt2"
EXPECTED_TRACE = "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab"
A_S1_SUMMARY = {
    "A_s1_C0": "18280ef44675a334d98b987136e104e4f5ab975f52f5e35b07f10107a55355f3",
    "A_s1_slack3": "a3cd978dab19b481fc3a7cc856623a2dd59ecbd815421cd1bc3590cce9ceb972",
    "A_s1_ratio20": "6bca638db7ccf690ad790bfe39b184d2ea9197e4986a79f7536b60a2a50724fd",
    "A_s1_stress": "15b20b5b4f3ea36f36796762d01f52c1d462bd604f09fe3bb7782f517802c6ab",
}
A_S1_WORKFLOWS = {
    "A_s1_C0": "580e42e7cb688a0bf77636615d86a0b202e423c178c5179e2cbd1aae77af4505",
    "A_s1_slack3": "e0594de2f07c73713c0cc9e02502f788c39e8679b09ccfdbd76d7bd5eb0ce73b",
    "A_s1_ratio20": "bf47428cd469c2eec722fbe60b1d9f4ed52edfd3027c53da4e2ea125caa07e26",
    "A_s1_stress": "6ee72df6d3c11f4926aa9359e21f6efd152d9a408437d02445413a6d508300d6",
}
KEEP = {"A_s1_C0", "A_s1_slack3", "A_s1_ratio20", "A_s1_stress"}
SEEDS = list(range(C.BLIND_START, C.BLIND_END + 1))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def official_jobs():
    idx = C.load(INDEX)
    rows = []
    for arm, seed, sc in C.jobs():
        name = C.job_name(arm, seed, sc)
        rec = idx["jobs"][name]
        rows.append((arm, seed, sc, name, Path(rec["official_path"]), rec["source"]))
    return rows, idx


def recompute_job_at(arm, seed, sc, ev: Path, name: str) -> dict:
    summary = C.load(ev / "summary.json")
    wf_path = ev / "workflows.jsonl"
    C.require(wf_path.exists(), "missing workflows.jsonl " + name)
    by_seed = defaultdict(list)
    for rec in iter_workflows(wf_path):
        by_seed[int(rec["test_seed"])].append(rec)
    official = {int(e["test_seed"]): e for e in summary["episodes"]}
    C.require(sorted(official) == SEEDS, "summary seeds " + name)
    C.require(sorted(by_seed) == SEEDS, "workflow seeds " + name)
    C.require(len(official) == 200 and len(set(official)) == 200, "unique count " + name)
    episodes = []
    zero_admitted = []
    for ts in SEEDS:
        rows = by_seed[ts]
        ids = [r["workflow_id"] for r in rows]
        C.require(len(ids) == len(set(ids)), "duplicate workflow_id " + name + f" seed={ts}")
        admitted = len(rows)
        if admitted == 0:
            zero_admitted.append(ts)
            raise RuntimeError(f"zero_admitted {name} seed={ts}")
        tallies = [classify_workflow(r) for r in rows]
        success = sum(t["success"] for t in tallies)
        late = sum(t["late"] for t in tallies)
        failed = sum(t["failed"] for t in tallies)
        unfinished = sum(t["unfinished"] for t in tallies)
        completed = sum(t["completed"] for t in tallies)
        C.require(success + late == completed, "late/success/completed " + name)
        C.require(completed + failed + unfinished == admitted, "partition " + name)
        wsr = Fraction(success, admitted)
        completed_rows = [t for t in tallies if t["completed"]]
        ams = (sum(float(t["makespan"]) for t in completed_rows) / len(completed_rows)) if completed_rows else None
        cdc = (sum(float(t["cdc"]) for t in completed_rows) / len(completed_rows)) if completed_rows else None
        off = official[ts]
        if int(off["admitted"]) != admitted or int(off["success"]) != success:
            raise RuntimeError(f"official count mismatch {name} seed={ts}")
        # late/fail/unfinished if present in official summary
        for fld, val in (("late", late), ("failed", failed), ("unfinished", unfinished), ("completed", completed)):
            if fld in off and int(off[fld]) != val:
                raise RuntimeError(f"official {fld} mismatch {name} seed={ts} official={off[fld]} recomputed={val}")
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
            "final_slot": off.get("final_slot"),
        })
    return {"name": name, "arm": arm, "seed": seed, "scenario": sc, "episodes": episodes,
            "summary_sha256": sha(ev / "summary.json"), "workflows_sha256": sha(wf_path),
            "zero_admitted_n": 0}


def model_check(name, arm, seed, dest: Path) -> dict:
    rec = {"name": name, "has_models": (dest / "models").exists()}
    if not seed:
        rec["note"] = "heuristic baseline; no learned checkpoint"
        rec["ok"] = True
        return rec
    models = dest / "models"
    disk = C.sha256_tree_pt(models) if models.exists() else {}
    declared = None
    if (dest / "complete.json").exists():
        declared = C.load(dest / "complete.json").get("checkpoint_sha256")
    if arm == "A":
        official = C.sha256_tree_pt(C.a_checkpoint(seed))
    else:
        official = C.sha256_tree_pt(C.baseline_models(arm, seed)) if C.baseline_models(arm, seed).exists() else None
    rec["n_pt"] = len(disk)
    rec["matches_complete_json"] = disk == declared if declared is not None else None
    rec["matches_official_source"] = disk == official if official is not None else None
    rec["ok"] = bool(disk) and rec["matches_complete_json"] is True and rec["matches_official_source"] is True
    return rec


def main() -> int:
    started = datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")
    rows, idx = official_jobs()
    C.require(len(rows) == 32, f"index job count {len(rows)}")
    errors = []
    integrity = {"jobs": {}, "errors": []}

    # traces
    th = ORIG / "trace_hashes.json"
    th_sha = sha(th)
    frozen = C.load(th)
    committed = C.load(DOC / "evidence" / "trace_hashes.json")
    traces_ok = th_sha == EXPECTED_TRACE and frozen == committed
    scene_ok = {}
    for sc in C.SCENARIOS:
        d = C.trace_dir(sc)
        disk = {p.name: sha(p) for p in sorted(d.glob("*.json"))}
        scene_ok[sc] = disk == frozen.get(sc)
        if not scene_ok[sc]:
            traces_ok = False
            errors.append(f"trace drift {sc}")
    integrity["traces"] = {"sha256": th_sha, "matches_1dd2453": traces_ok, "scenes_ok": scene_ok}

    # attempt2 eval_status
    st = C.load(NEW / "eval_status.json")
    integrity["attempt2_eval_status"] = {
        "pass_complete": st.get("pass_complete"),
        "failed": st.get("failed"),
        "n_jobs_listed": len(st.get("jobs") or []),
        "all_exit_0": all(j.get("exit_code") == 0 for j in st.get("jobs") or []),
    }
    if st.get("pass_complete") is not True or st.get("failed") is not None:
        errors.append("attempt2 eval_status not a clean complete")

    # 328 must not be official paths
    for failed_name in ("A_s2_C0", "A_s2_slack3", "A_s2_ratio20"):
        off = Path(idx["jobs"][failed_name]["official_path"])
        old = ORIG / "eval" / failed_name
        if off.resolve() == old.resolve():
            errors.append(f"index still points official {failed_name} at first failed attempt")
        if not (old / "logs" if False else old).exists():
            pass
        if (old / "evaluation" / "summary.json").exists():
            errors.append(f"unexpected summary in first failed site {failed_name}")

    all_jobs = []
    model_rows = {}
    for arm, seed, sc, name, dest, source in rows:
        ev = dest / "evaluation"
        try:
            if name in KEEP:
                if sha(ev / "summary.json") != A_S1_SUMMARY[name]:
                    errors.append(f"{name} summary hash changed")
                if sha(ev / "workflows.jsonl") != A_S1_WORKFLOWS[name]:
                    errors.append(f"{name} workflows hash changed")
                if not str(dest).startswith(str(ORIG)):
                    errors.append(f"{name} official path not under original OUT")
            else:
                if not str(dest).startswith(str(NEW)):
                    errors.append(f"{name} official path not under attempt2")
            job = recompute_job_at(arm, seed, sc, ev, name)
            job["source"] = source
            job["official_path"] = str(dest)
            all_jobs.append(job)
            m = model_check(name, arm, seed, dest)
            model_rows[name] = m
            if not m["ok"]:
                errors.append(f"model hash check failed {name}: {m}")
            integrity["jobs"][name] = {
                "source": source,
                "path": str(dest),
                "n_episodes": len(job["episodes"]),
                "unique_seeds_26001_26200": True,
                "summary_sha256": job["summary_sha256"],
                "workflows_sha256": job["workflows_sha256"],
                "model_ok": m["ok"],
            }
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            integrity["jobs"][name] = {"error": repr(exc), "path": str(dest)}

    n_eps = sum(len(j.get("episodes") or []) for j in all_jobs)
    if n_eps != 6400:
        errors.append(f"episode records {n_eps} != 6400")
    if len(all_jobs) != 32:
        errors.append(f"completed recompute jobs {len(all_jobs)} != 32")

    # exo consistency across official 8 arms
    exo_ok = True
    exo_checks = []
    by_sc_seed = defaultdict(lambda: {"exo": set(), "admitted": set(), "arms": []})
    for job in all_jobs:
        for e in job["episodes"]:
            rec = by_sc_seed[(job["scenario"], e["test_seed"])]
            rec["exo"].add(e.get("exo_trail_sha256"))
            rec["admitted"].add(e["admitted"])
            rec["arms"].append(job["name"])
    for (sc, ts), rec in sorted(by_sc_seed.items()):
        pass_exo = len(rec["exo"]) == 1 and None not in rec["exo"]
        pass_adm = len(rec["admitted"]) == 1
        if not pass_exo or not pass_adm:
            exo_ok = False
            exo_checks.append({"scenario": sc, "test_seed": ts, "exo": list(rec["exo"]),
                               "admitted": list(rec["admitted"]), "pass_exo": pass_exo, "pass_admitted": pass_adm})
    # store compact: only failures plus totals
    integrity["exo_consistency"] = {
        "pass": exo_ok,
        "n_cells": len(by_sc_seed),
        "n_fail": len(exo_checks),
        "failures": exo_checks[:20],
    }
    if not traces_ok:
        errors.append("trace_hash_failed")
    if not exo_ok:
        errors.append("exo_or_admitted_inconsistent_across_arms")

    integrity["errors"] = errors
    integrity["ok"] = not errors
    integrity["n_official_jobs"] = len(all_jobs)
    integrity["n_episode_records"] = n_eps
    integrity["audit_time_asia_shanghai"] = datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")
    C.dump(EVID / "INTEGRITY_AUDIT.json", integrity)
    C.dump(EVID / "MODEL_HASH_CHECKS.json", model_rows)

    if errors:
        print("INTEGRITY_FAIL", errors, flush=True)
        C.dump(EVID / "INDEPENDENT_RECOMPUTE.json", {"verdict": "NOT_ASSESSABLE", "reasons": errors, "integrity": False})
        return 2

    episode_wsr = defaultdict(lambda: defaultdict(dict))
    per_model_sc = defaultdict(lambda: defaultdict(list))
    for job in all_jobs:
        key = arm_key(job["arm"], job["seed"])
        for e in job["episodes"]:
            wsr = Fraction(e["WSR"])
            episode_wsr[key][job["scenario"]][e["test_seed"]] = wsr
            per_model_sc[key][job["scenario"]].append(e)
    remap = dict(episode_wsr)
    C.require(set(S.A_MODELS).issubset(remap), "A models missing")
    C.require(set(S.BASELINES).issubset(remap), "baselines missing")
    diffs = S.block_differences(remap, SEEDS)
    tests = {b: S.one_sample_ttest_greater(diffs[b]) for b in S.BASELINES}
    composites = {}
    for key in list(S.A_MODELS) + list(S.BASELINES):
        composites[key] = {
            "composite": str(S.model_composite(remap[key], SEEDS)),
            "composite_float": float(S.model_composite(remap[key], SEEDS)),
            "by_scenario": {sc: str(S.equal_mean([remap[key][sc][ts] for ts in SEEDS])) for sc in C.SCENARIOS},
            "by_scenario_float": {sc: float(S.equal_mean([remap[key][sc][ts] for ts in SEEDS])) for sc in C.SCENARIOS},
        }
    a_mean = S.a_arm_composite(remap, SEEDS)
    baseline_means = {b: S.model_composite(remap[b], SEEDS) for b in S.BASELINES}
    verdict = S.primary_verdict(a_mean, baseline_means, tests, True, [])

    descriptive = {}
    per_seed_scene = {}
    for key, scmap in per_model_sc.items():
        descriptive[key] = {}
        per_seed_scene[key] = {}
        for sc, eps in scmap.items():
            descriptive[key][sc] = {
                "late": sum(e["late"] for e in eps),
                "failed": sum(e["failed"] for e in eps),
                "unfinished": sum(e["unfinished"] for e in eps),
                "success": sum(e["success"] for e in eps),
                "admitted": sum(e["admitted"] for e in eps),
                "AMS_mean_completed": (sum(e["AMS"] for e in eps if e["AMS"] is not None) / len([e for e in eps if e["AMS"] is not None])) if any(e["AMS"] is not None for e in eps) else None,
                "CDC_mean_completed": (sum(e["CDC"] for e in eps if e["CDC"] is not None) / len([e for e in eps if e["CDC"] is not None])) if any(e["CDC"] is not None for e in eps) else None,
                "WSR_mean": str(S.equal_mean([Fraction(e["WSR"]) for e in eps])),
                "WSR_mean_float": float(S.equal_mean([Fraction(e["WSR"]) for e in eps])),
            }
            per_seed_scene[key][sc] = [
                {"test_seed": e["test_seed"], "WSR": e["WSR"], "AMS": e["AMS"], "CDC": e["CDC"],
                 "late": e["late"], "failed": e["failed"], "unfinished": e["unfinished"],
                 "success": e["success"], "admitted": e["admitted"]}
                for e in eps
            ]

    # d_j distribution summary
    dist = {}
    for b in S.BASELINES:
        xs = [float(x) for x in diffs[b]]
        xs_s = sorted(xs)
        dist[b] = {
            "n": len(xs),
            "mean": str(tests[b].mean),
            "mean_float": float(tests[b].mean),
            "variance": str(tests[b].variance),
            "min": min(xs),
            "p05": xs_s[9],
            "p25": xs_s[49],
            "median": (xs_s[99] + xs_s[100]) / 2.0,
            "p75": xs_s[149],
            "p95": xs_s[189],
            "max": max(xs),
            "n_positive": sum(1 for x in xs if x > 0),
            "n_zero": sum(1 for x in xs if x == 0),
            "n_negative": sum(1 for x in xs if x < 0),
        }

    result = {
        "verdict": verdict.status,
        "reasons": verdict.reasons,
        "A_composite": str(a_mean),
        "A_composite_float": float(a_mean),
        "composites": composites,
        "comparisons": verdict.comparisons,
        "tests": verdict.tests,
        "block_diff_distribution": dist,
        "input_consistency": {"pass": True, "traces_ok": traces_ok, "exo_ok": exo_ok},
        "integrity_ok": True,
        "n_jobs": 32,
        "n_episode_records": n_eps,
        "index": "original 4 A_s1 + t178u_attempt2 28; 328 first-attempt records excluded",
        "descriptive_workflow_counts": descriptive,
        "block_differences": {b: [str(x) for x in diffs[b]] for b in S.BASELINES},
        "stats_script": str(Path(S.__file__).resolve()),
        "stats_sha256": sha(Path(S.__file__).resolve()),
        "recompute_started_asia_shanghai": started,
        "recompute_finished_asia_shanghai": datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S"),
        "assumptions": (
            "One-sided one-sample t of mean(d_j)>0, df=199, scipy.stats.t.sf/logsf, Holm m=4, "
            "itemwise two-sided 95% t CIs (not simultaneous). Conclusions limited to these four "
            "fixed A 8k checkpoints vs four fixed baselines on this 200-seed block. "
            "No bootstrap gate. Tiny p never displayed as exact 0."
        ),
    }
    C.dump(EVID / "INDEPENDENT_RECOMPUTE.json", result)
    C.dump(EVID / "per_episode_recompute.json", all_jobs)
    C.dump(EVID / "per_seed_scene_tables.json", per_seed_scene)
    # also a copy under NEW evidence, not original OUT
    (NEW / "evidence").mkdir(parents=True, exist_ok=True)
    C.dump(NEW / "evidence" / "INDEPENDENT_RECOMPUTE.json", result)
    print("P16_A_N200_T178U", verdict.status, verdict.reasons, flush=True)
    print("A_COMPOSITE", a_mean, float(a_mean), flush=True)
    for b in S.BASELINES:
        t = verdict.tests[b]
        print("TEST", b, "mean", t["mean"], "t", t["t_statistic"], "p_raw_sci", t.get("p_raw_sci"),
              "p_holm", t.get("p_holm"), "p_holm_sci", t.get("p_holm_sci"),
              "ci", t.get("ci95_low"), t.get("ci95_high"), "A_gt", verdict.comparisons[b]["A_strictly_greater"],
              flush=True)
    if verdict.status == "NOT_ASSESSABLE":
        return 2
    if verdict.status == "FAIL":
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""Independent t181u audit: hashes, WSR recompute, hook legality, action alignment.

Does not change official eval outputs. Skips runner leftover episode_unknown
(test_seed=None, 10 slot-0 background binds, zero placements).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from common import (
    DOC, N_EPISODES, OUT, SCENARIOS, SEED_END, SEED_START, SEEDS_A, a_checkpoint,
    dump, job_name, jobs, load, sha256_file, trace_dir,
)
from t181u_lib import classify_workflow, episode_wsr

SEEDS = list(range(SEED_START, SEED_END + 1))
SNAP_KEYS = (
    "edge_remaining_computation_cycles_sum",
    "cloud_remaining_computation_cycles_sum",
    "cloud_backhaul_backlog_seconds_sum",
)


def ev(arm, seed, sc) -> Path:
    return OUT / "eval" / job_name(arm, seed, sc)


def load_workflows(arm, seed, sc):
    by = defaultdict(list)
    with (ev(arm, seed, sc) / "evaluation" / "workflows.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec["_class"] = classify_workflow(rec)
            by[int(rec["test_seed"])].append(rec)
    return by


def recompute_episode_table(arm, seed, sc, workflows):
    summary = load(ev(arm, seed, sc) / "evaluation" / "summary.json")
    mismatches = []
    table = {}
    for ep in summary["episodes"]:
        ts = int(ep["test_seed"])
        recs = workflows[ts]
        cls = Counter(r["_class"] for r in recs)
        admitted = len(recs)
        success = cls["success"]
        late = cls["late"]
        failed = cls["failed"]
        unfinished = cls["unfinished"]
        if success + late + failed + unfinished != admitted:
            mismatches.append(("class_sum", arm, seed, sc, ts, dict(cls), admitted))
        # exclusive check already by classify
        if admitted != int(ep["admitted"]) or success != int(ep["success"]) or late != int(ep.get("late") or 0) or failed != int(ep.get("failed") or 0) or unfinished != int(ep.get("unfinished") or 0):
            mismatches.append(("summary_vs_workflows", arm, seed, sc, ts, ep, dict(cls)))
        if admitted <= 0:
            mismatches.append(("zero_admitted", arm, seed, sc, ts))
            wsr = None
        else:
            wsr = Fraction(success, admitted)
        table[ts] = {
            "admitted": admitted,
            "success": success,
            "late": late,
            "failed": failed,
            "unfinished": unfinished,
            "ids": sorted(str(r["workflow_id"]) for r in recs),
            "class": {str(r["workflow_id"]): r["_class"] for r in recs},
            "finish": {str(r["workflow_id"]): r.get("makespan") for r in recs},
            "deadline": {str(r["workflow_id"]): r.get("deadline_absolute") for r in recs},
            "completed": {str(r["workflow_id"]): bool(r.get("completed")) for r in recs},
            "wsr": wsr,
        }
    if sorted(table) != SEEDS:
        mismatches.append(("seed_gap", arm, seed, sc, sorted(table)))
    return table, mismatches


def iter_episode_logs(arm, seed, sc):
    d = ev(arm, seed, sc) / "t181_logs"
    leftover = []
    for p in sorted(d.glob("episode_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("test_seed") is None or p.name == "episode_unknown.json":
            leftover.append(p.name)
            continue
        yield int(rec["test_seed"]), rec
    return leftover


def audit_hooks_and_actions(arm, seed, sc):
    issues = Counter()
    details = []
    leftovers = []
    changed_pl = 0
    changed_slots = 0
    eps_changed = 0
    snapshots = 0
    n_eps = 0
    # official actions
    actdir = ev(arm, seed, sc) / "evaluation"
    for ts, rec in _iter_with_leftover(arm, seed, sc, leftovers):
        n_eps += 1
        if rec.get("arrival_snapshot"):
            snapshots += 1
        changed_pl += int(rec.get("n_changed_placements") or 0)
        changed_slots += int(rec.get("n_slots_changed") or 0)
        if int(rec.get("n_changed_placements") or 0) > 0:
            eps_changed += 1
        if rec.get("mode") != ("intervene" if arm == "I" else "observe"):
            issues["wrong_mode"] += 1
        if rec.get("first_dag_arrival_slot") is None or not rec.get("first_dag_ids"):
            issues["missing_first_arrival"] += 1
            details.append((arm, seed, sc, ts, "missing_first_arrival"))
        # legality
        seen_arrival_event = False
        n_changed_logged = 0
        slots_changed = set()
        applied_by_slot = {}
        proposed_by_slot = {}
        arrived_flag_after_event_slot = None
        for evn in rec.get("actions") or []:
            if evn.get("event") == "first_dag_arrival":
                seen_arrival_event = True
                if evn.get("slot") != rec.get("first_dag_arrival_slot"):
                    issues["arrival_slot_mismatch"] += 1
                continue
            if evn.get("event") != "placement":
                continue
            slot = int(evn["slot"])
            proposed_by_slot.setdefault(slot, {})[int(evn["agent_id"])] = int(evn["proposed_A"])
            applied_by_slot.setdefault(slot, {})[int(evn["agent_id"])] = int(evn["applied"])
            first = bool(evn.get("first_dag_arrived"))
            eligible = bool(evn.get("eligible_prearrival_background_submit"))
            changed = bool(evn.get("changed"))
            if changed:
                n_changed_logged += 1
                slots_changed.add(slot)
                if first:
                    issues["changed_after_first_dag"] += 1
                    details.append((arm, seed, sc, ts, slot, evn["agent_id"], "changed_after_first_dag"))
                if evn.get("dag_bound"):
                    issues["changed_dag_bound"] += 1
                if evn.get("is_inflight"):
                    issues["changed_inflight"] += 1
                if evn.get("owner_kind") != "background":
                    issues["changed_non_background"] += 1
                if not eligible:
                    issues["changed_not_eligible"] += 1
                if evn.get("eft_substitute") is None or int(evn["applied"]) != int(evn["eft_substitute"]):
                    issues["changed_applied_ne_eft"] += 1
                if int(evn["applied"]) == int(evn["proposed_A"]):
                    issues["changed_but_same_index"] += 1
            else:
                if int(evn["applied"]) != int(evn["proposed_A"]):
                    issues["unchanged_applied_ne_proposed"] += 1
            if first and eligible:
                issues["eligible_after_arrival"] += 1
            if arm != "I" and changed:
                issues["observe_arm_changed"] += 1
        if n_changed_logged != int(rec.get("n_changed_placements") or 0):
            issues["change_count_mismatch"] += 1
        if len(slots_changed) != int(rec.get("n_slots_changed") or 0):
            issues["slot_count_mismatch"] += 1
        # official actions vs proposed_A (policy output, pre-hook)
        ap = actdir / f"actions_seed{ts}.jsonl"
        if not ap.is_file():
            issues["missing_official_actions"] += 1
            continue
        official = {}
        with ap.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                official[int(row["slot"])] = list(row["actions"])
        # compare on intersection of placement slots
        for slot, agents in proposed_by_slot.items():
            if slot not in official:
                issues["placement_slot_missing_in_official_actions"] += 1
                continue
            for aid, prop in agents.items():
                if aid >= len(official[slot]):
                    issues["agent_out_of_range"] += 1
                    continue
                if int(official[slot][aid]) != int(prop):
                    issues["proposed_A_ne_official_action"] += 1
        # After first arrival, applied must equal proposed (original A policy)
        first_slot = rec.get("first_dag_arrival_slot")
        # If arrival was at start of slot T, first_dag_arrived is True for placements in T.
        # If arrival was peeked at end of T, placements in T still have first=False.
        # applied==proposed is already required whenever changed is false; after arrival changed must be false.
    return {
        "issues": dict(issues),
        "details_head": details[:20],
        "leftovers": leftovers,
        "changed_placements": changed_pl,
        "changed_slots": changed_slots,
        "episodes_with_change": eps_changed,
        "episodes_with_snapshot": snapshots,
        "n_episodes": n_eps,
    }


def _iter_with_leftover(arm, seed, sc, leftovers):
    d = ev(arm, seed, sc) / "t181_logs"
    for p in sorted(d.glob("episode_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("test_seed") is None or p.name == "episode_unknown.json":
            leftovers.append({"file": p.name, "n_action_records": rec.get("n_action_records"),
                              "n_submit_records": rec.get("n_submit_records"),
                              "n_changed_placements": rec.get("n_changed_placements"),
                              "submit_events": dict(Counter(s.get("event") for s in (rec.get("submits") or []))),
                              "owners": list({(s.get("owner") or {}).get("episode") for s in (rec.get("submits") or [])})})
            continue
        yield int(rec["test_seed"]), rec


def main():
    report = {"n": N_EPISODES, "seeds": [SEED_START, SEED_END], "hash_audit": {}, "job_audits": {}, "wsr": {}, "admission": {}, "limitations": []}
    # hashes
    man = load(DOC / "FREEZE_MANIFEST.json")
    hash_issues = []
    for seed in SEEDS_A:
        official = {p.name: sha256_file(p) for p in a_checkpoint(seed).iterdir() if p.is_file()}
        frozen = {n: rec["sha256"] for n, rec in man["A_checkpoints"][f"A_s{seed}"]["files"].items()}
        if official != frozen:
            hash_issues.append(("freeze_vs_official_ckpt", seed))
        for sc in SCENARIOS:
            for arm in ("A", "I"):
                dest = ev(arm, seed, sc)
                c = load(dest / "complete.json")
                off_pt = {p.name: sha256_file(p) for p in a_checkpoint(seed).glob("*.pt")}
                if c.get("checkpoint_sha256") != off_pt:
                    hash_issues.append(("complete.json", arm, seed, sc))
                for p in a_checkpoint(seed).glob("*.pt"):
                    q = dest / "models" / p.name
                    if not q.is_file() or sha256_file(q) != sha256_file(p):
                        hash_issues.append(("copied_model", arm, seed, sc, p.name))
    th = load(OUT / "trace_hashes.json")
    for sc in SCENARIOS:
        got = {p.name: sha256_file(p) for p in trace_dir(sc).glob("test_seed_*.json")}
        exp = {k: v for k, v in th["scenarios"][sc].items() if k.startswith("test_seed_")}
        if got != exp:
            hash_issues.append(("traces", sc))
    report["hash_audit"] = {
        "n_issues": len(hash_issues),
        "issues": hash_issues,
        "freeze_sha_in_trace_stamp": th.get("freeze_sha"),
        "official_A_ckpt_matches_freeze_and_dest": len(hash_issues) == 0,
    }

    # per job hook + wsr tables
    tables = {}
    all_wsr_mism = []
    for arm, seed, sc in jobs():
        wfs = load_workflows(arm, seed, sc)
        table, mism = recompute_episode_table(arm, seed, sc, wfs)
        all_wsr_mism.extend(mism)
        tables[(arm, seed, sc)] = table
        hook = audit_hooks_and_actions(arm, seed, sc)
        report["job_audits"][job_name(arm, seed, sc)] = hook
        print("JOB", job_name(arm, seed, sc), "changed_pl", hook["changed_placements"],
              "changed_slots", hook["changed_slots"], "eps_chg", hook["episodes_with_change"],
              "snap", hook["episodes_with_snapshot"], "issues", hook["issues"], flush=True)

    report["wsr_recompute_mismatches"] = all_wsr_mism
    report["wsr_recompute_ok"] = len(all_wsr_mism) == 0

    # admission common and paired diffs from independent tables
    paired = {}
    for sc in SCENARIOS:
        adm_mis = 0
        dI_blocks = []
        dAE_blocks = []
        ckpt_dI = {k: [] for k in SEEDS_A}
        ckpt_dAE = {k: [] for k in SEEDS_A}
        for ts in SEEDS:
            ids_e = tables[("heft", 0, sc)][ts]["ids"]
            wE = tables[("heft", 0, sc)][ts]["wsr"]
            wI_s = []
            wA_s = []
            for k in SEEDS_A:
                ids_a = tables[("A", k, sc)][ts]["ids"]
                ids_i = tables[("I", k, sc)][ts]["ids"]
                if ids_a != ids_i or ids_a != ids_e:
                    adm_mis += 1
                wA = tables[("A", k, sc)][ts]["wsr"]
                wI = tables[("I", k, sc)][ts]["wsr"]
                wA_s.append(wA)
                wI_s.append(wI)
                ckpt_dI[k].append(wI - wA)
                ckpt_dAE[k].append(wA - wE)
            dI_blocks.append(sum(wI_s[i] - wA_s[i] for i in range(4)) / 4)
            dAE_blocks.append(sum(wA_s[i] - wE for i in range(4)) / 4)
        paired[sc] = {
            "admission_mismatch_blocks_across_A_I_EFT": adm_mis,
            "mean_dI_4ckpt_equal": float(sum(dI_blocks) / len(dI_blocks)),
            "mean_dAE_4ckpt_equal": float(sum(dAE_blocks) / len(dAE_blocks)),
            "mean_dI_fraction": str(sum(dI_blocks, Fraction(0)) / len(dI_blocks)),
            "mean_dAE_fraction": str(sum(dAE_blocks, Fraction(0)) / len(dAE_blocks)),
            "per_ckpt_mean_dI": {f"A_s{k}": float(sum(ckpt_dI[k]) / len(ckpt_dI[k])) for k in SEEDS_A},
            "per_ckpt_mean_dAE": {f"A_s{k}": float(sum(ckpt_dAE[k]) / len(ckpt_dAE[k])) for k in SEEDS_A},
            "n_blocks": len(dI_blocks),
        }
        print("PAIRED", sc, paired[sc], flush=True)
    report["paired_independent"] = paired
    report["limitations"].append(
        "Each official evaluate dest also flushed one leftover episode_unknown.json "
        "from runner.envs.close(): test_seed=None, 0 placements, 10 slot-0 background binds "
        "on env0:ep1. These are not official test episodes and were excluded from metrics."
    )
    report["limitations"].append(
        "Hooks do not themselves step the actor/RNN; proposed_A is checked against official "
        "actions jsonl written by evaluate before env.step. Post-arrival action identity "
        "between original A and I is not required, because pre-arrival placement can change later state."
    )
    dest = OUT / "analysis" / "INDEPENDENT_AUDIT.json"
    dump(dest, report)
    # compact copy: drop details_head already short
    compact = json.loads(json.dumps(report, default=str))
    dump(DOC / "evidence" / "INDEPENDENT_AUDIT.json", compact)
    print("WROTE", dest, "hash_issues", len(hash_issues), "wsr_mism", len(all_wsr_mism), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Paired analysis for t181u. Run only after the freeze and after all official jobs complete."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from common import (
    DOC, N_EPISODES, OUT, SCENARIOS, SEED_END, SEED_START, SEEDS_A, dump, job_name, load,
)
from t181u_lib import (
    classify_workflow,
    correspondence_majority,
    episode_wsr,
    flip_accounting,
    followup_gate,
    mean_fraction,
    paired_t_ci,
    per_input_dAE,
    per_input_dI,
)

SNAP_KEYS = (
    "edge_remaining_computation_cycles_sum",
    "cloud_remaining_computation_cycles_sum",
    "cloud_backhaul_backlog_seconds_sum",
)


def evdir(arm, seed, sc) -> Path:
    return OUT / "eval" / job_name(arm, seed, sc) / "evaluation"


def load_episode_wsr(arm, seed, sc):
    summary = load(evdir(arm, seed, sc) / "summary.json")
    out = {}
    for ep in summary["episodes"]:
        ts = int(ep["test_seed"])
        wsr = episode_wsr(int(ep["success"]), int(ep["admitted"]))
        out[ts] = {"wsr": wsr, "success": int(ep["success"]), "admitted": int(ep["admitted"]),
                   "late": int(ep.get("late") or 0), "failed": int(ep.get("failed") or 0),
                   "unfinished": int(ep.get("unfinished") or 0)}
    return out


def load_workflows(arm, seed, sc):
    by = defaultdict(dict)
    path = evdir(arm, seed, sc) / "workflows.jsonl"
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ts = int(rec["test_seed"])
            wid = str(rec["workflow_id"])
            rec["_class"] = classify_workflow(rec)
            by[ts][wid] = rec
    return by


def load_t181_index(arm, seed, sc):
    """Load per-episode hook summaries.

    Official evaluate also closes the runner wrapper env, which flushes one
    leftover line/file with test_seed=None, zero placements, and 10 slot-0
    background binds (env0:ep1). Those leftovers are not official episodes
    and are skipped here; they are counted for the audit.
    """
    path = OUT / "eval" / job_name(arm, seed, sc) / "t181_logs" / "episode_index.jsonl"
    out = {}
    leftover_none = 0
    if not path.is_file():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ts = rec.get("test_seed")
            if ts is None:
                leftover_none += 1
                continue
            out[int(ts)] = rec
    out["__leftover_none__"] = leftover_none  # removed below by callers that iterate seeds
    return out


def snap_diff_nonzero(a, i) -> bool:
    sa = (a or {}).get("arrival_snapshot_summary") or {}
    si = (i or {}).get("arrival_snapshot_summary") or {}
    for k in SNAP_KEYS:
        va, vi = sa.get(k), si.get(k)
        if va is None or vi is None:
            continue
        if float(va) != float(vi):
            return True
    return False


def main():
    seeds = list(range(SEED_START, SEED_END + 1))
    if len(seeds) != N_EPISODES:
        raise SystemExit("seed count mismatch")
    report = {"n": N_EPISODES, "seeds": [SEED_START, SEED_END], "scenarios": {}}
    for sc in SCENARIOS:
        A = {k: load_episode_wsr("A", k, sc) for k in SEEDS_A}
        I = {k: load_episode_wsr("I", k, sc) for k in SEEDS_A}
        E = load_episode_wsr("heft", 0, sc)
        wfA = {k: load_workflows("A", k, sc) for k in SEEDS_A}
        wfI = {k: load_workflows("I", k, sc) for k in SEEDS_A}
        idxA = {k: load_t181_index("A", k, sc) for k in SEEDS_A}
        idxI = {k: load_t181_index("I", k, sc) for k in SEEDS_A}
        leftover = {}
        for lab, bag in (("A", idxA), ("I", idxI)):
            leftover[lab] = {}
            for k, recs in bag.items():
                leftover[lab][k] = int(recs.pop("__leftover_none__", 0))
                have = sorted(int(s) for s in recs)
                if have != seeds:
                    raise SystemExit(f"t181 index seed gap {lab}_s{k} {sc}: {have[:5]}... n={len(have)}")
        idxE = load_t181_index("heft", 0, sc)
        leftover_e = int(idxE.pop("__leftover_none__", 0))
        if sorted(idxE) != seeds:
            raise SystemExit(f"t181 index seed gap heft {sc}")
        per_ckpt = {}
        block_dI = []
        block_dAE = []
        for ts in seeds:
            wI = [I[k][ts]["wsr"] for k in SEEDS_A]
            wA = [A[k][ts]["wsr"] for k in SEEDS_A]
            wE = E[ts]["wsr"]
            dI = per_input_dI(wI, wA)
            dAE = per_input_dAE(wA, wE)
            if dI is None or dAE is None:
                raise SystemExit(f"missing WSR sc={sc} seed={ts}")
            block_dI.append(dI)
            block_dAE.append(dAE)
        ckpt_means_I = {}
        ckpt_cis_I = {}
        ckpt_means_AE = {}
        for k in SEEDS_A:
            diffs_I = [float(I[k][ts]["wsr"] - A[k][ts]["wsr"]) for ts in seeds]
            diffs_AE = [float(A[k][ts]["wsr"] - E[ts]["wsr"]) for ts in seeds]
            ckpt_means_I[f"A_s{k}"] = float(sum((I[k][ts]["wsr"] - A[k][ts]["wsr"]) for ts in seeds) / N_EPISODES)
            ckpt_cis_I[f"A_s{k}"] = paired_t_ci(diffs_I)
            ckpt_means_AE[f"A_s{k}"] = float(sum((A[k][ts]["wsr"] - E[ts]["wsr"]) for ts in seeds) / N_EPISODES)
        dI_mean = mean_fraction(block_dI)
        dAE_mean = mean_fraction(block_dAE)
        ci_I = paired_t_ci([float(x) for x in block_dI])
        ci_AE = paired_t_ci([float(x) for x in block_dAE])
        # placement change totals from I
        changed_pl = {f"A_s{k}": int(sum(int((idxI[k].get(ts) or {}).get("n_changed_placements") or 0) for ts in seeds)) for k in SEEDS_A}
        changed_slots = {f"A_s{k}": int(sum(int((idxI[k].get(ts) or {}).get("n_slots_changed") or 0) for ts in seeds)) for k in SEEDS_A}
        n_eps_changed = {f"A_s{k}": int(sum(1 for ts in seeds if int((idxI[k].get(ts) or {}).get("n_changed_placements") or 0) > 0)) for k in SEEDS_A}

        # flip accounting equal-weight over 4 ckpts: do per checkpoint then describe; also pooled episode list per ckpt
        accounting = {}
        correspondence = {}
        for k in SEEDS_A:
            eps = []
            changed_eps = []
            for ts in seeds:
                recs_a = wfA[k][ts]
                recs_i = wfI[k][ts]
                ids_a = set(recs_a)
                ids_i = set(recs_i)
                eps.append({
                    "test_seed": ts,
                    "admitted_ids_A": sorted(ids_a),
                    "admitted_ids_I": sorted(ids_i),
                    "class_A": {wid: recs_a[wid]["_class"] for wid in recs_a},
                    "class_I": {wid: recs_i[wid]["_class"] for wid in recs_i},
                    "wsr_A": A[k][ts]["wsr"],
                    "wsr_I": I[k][ts]["wsr"],
                })
                if int((idxI[k].get(ts) or {}).get("n_changed_placements") or 0) > 0:
                    changed_eps.append({
                        "test_seed": ts,
                        "snapshot_diff_nonzero": snap_diff_nonzero(idxA[k].get(ts), idxI[k].get(ts)),
                    })
            acc = flip_accounting(eps)
            # drop bulky per-episode flip lists from the compact doc copy later; keep full on D:
            accounting[f"A_s{k}"] = acc
            correspondence[f"A_s{k}"] = correspondence_majority(changed_eps, SNAP_KEYS)

        sc_rep = {
            "per_checkpoint_mean_I_minus_A": ckpt_means_I,
            "per_checkpoint_ci_I_minus_A": ckpt_cis_I,
            "per_checkpoint_mean_A_minus_EFT": ckpt_means_AE,
            "equal_weight_4ckpt_mean_I_minus_A": float(dI_mean),
            "equal_weight_4ckpt_mean_I_minus_A_fraction": str(dI_mean),
            "equal_weight_4ckpt_mean_A_minus_EFT": float(dAE_mean),
            "equal_weight_4ckpt_mean_A_minus_EFT_fraction": str(dAE_mean),
            "paired_ci_I_minus_A_N_blocks": ci_I,
            "paired_ci_A_minus_EFT_N_blocks": ci_AE,
            "A_minus_EFT_lag_reproduces_point_negative": float(dAE_mean) < 0,
            "changed_placements_sum": changed_pl,
            "changed_slots_sum": changed_slots,
            "episodes_with_any_change": n_eps_changed,
            "hook_leftover_none_seed_files": {"A": leftover["A"], "I": leftover["I"], "heft": leftover_e},
            "accounting": {k: {kk: vv for kk, vv in acc.items() if kk != "per_episode"} | {"n_flip_episodes_recorded": len(acc["per_episode"])} for k, acc in accounting.items()},
            "correspondence": correspondence,
        }
        if sc == "slack3":
            holds = all(accounting[f"A_s{k}"]["accounting_identity_holds"] for k in SEEDS_A)
            # correspondence: use equal-weight / all-ckpt majority? Pre-register: apply to the 4-ckpt-mean analysis
            # Operationalization: majority criterion holds for every checkpoint, or if a checkpoint had zero changes, fail correspondence.
            corr_ok = all(correspondence[f"A_s{k}"].get("majority") for k in SEEDS_A) and all(correspondence[f"A_s{k}"]["n"] > 0 for k in SEEDS_A)
            means = [ckpt_means_I[f"A_s{k}"] for k in SEEDS_A]
            sc_rep["followup_gate"] = followup_gate(means, [float(x) for x in block_dI], holds, corr_ok, ci_I)
        report["scenarios"][sc] = sc_rep
        # full accounting with per-episode flips stored on D: only
        dump(OUT / "analysis" / f"accounting_{sc}.json", {k: accounting[f"A_s{k}"] for k in SEEDS_A})

    dump(OUT / "analysis" / "T181U_ANALYSIS.json", report)
    compact = json.loads(json.dumps(report))
    dump(DOC / "evidence" / "T181U_ANALYSIS.json", compact)
    print("WROTE analysis", OUT / "analysis" / "T181U_ANALYSIS.json", flush=True)
    if "followup_gate" in report["scenarios"].get("slack3", {}):
        g = report["scenarios"]["slack3"]["followup_gate"]
        print("FOLLOWUP", json.dumps({k: g[k] for k in g if k != "ci"}), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Pure helpers for t181u intervention policy, classification, and paired analysis."""
from __future__ import annotations

from fractions import Fraction
from math import sqrt
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def classify_workflow(rec: Dict[str, Any]) -> str:
    """Exclusive classes: success, late, failed, unfinished.

    success = completed and on time; late = completed and not success;
    failed = not completed and status failed/fail; unfinished = other not-completed.
    """
    completed = bool(rec.get("completed") or rec.get("is_completed") or rec.get("finish"))
    ontime = bool(rec.get("ontime") or rec.get("on_time") or rec.get("success") or rec.get("is_success"))
    if rec.get("status") in ("success", "SUCCESS", "on_time"):
        ontime = True
        completed = True
    status = str(rec.get("status") or rec.get("final_status") or "").lower()
    if completed and ontime:
        return "success"
    if completed:
        return "late"
    if status in ("failed", "fail", "failure"):
        return "failed"
    return "unfinished"


def episode_wsr(success: int, admitted: int) -> Optional[Fraction]:
    if admitted <= 0:
        return None
    return Fraction(int(success), int(admitted))


def should_intervene_submit(
    first_dag_arrived: bool,
    is_inflight: bool,
    owner_kind: Optional[str],
    task_state: Optional[int],
    dag_bound: bool,
) -> bool:
    """Intervene only pre-arrival actual background submits.

    Never rewrite after first DAG arrival. Never rewrite inflight or terminal
    tasks. Never rewrite DAG-bound tasks. Unbound is not converted to idle:
    this predicate only authorizes a placement substitute for a background
    job that will actually be submitted.
    """
    if first_dag_arrived:
        return False
    if is_inflight:
        return False
    if task_state in (2, 3):
        return False
    if dag_bound:
        return False
    if owner_kind is not None and str(owner_kind) != "background":
        return False
    return True


def apply_decode_flags(num_servers: int, action_idx: int) -> Dict[str, Any]:
    """Mirror official offload-to-cloud decode after _set_agent_action_index."""
    idx = int(action_idx)
    if idx == 0:
        return {"local": 1, "offload_to_cloud": False, "cloud_idx": 0, "cur_server_id": 0}
    if idx <= int(num_servers):
        return {"local": 0, "offload_to_cloud": False, "cloud_idx": 0, "cur_server_id": idx}
    return {
        "local": 0,
        "offload_to_cloud": True,
        "cloud_idx": idx - int(num_servers) - 1,
        "cur_server_id": idx,
    }


def per_input_dI(wsr_I: Sequence[Optional[Fraction]], wsr_A: Sequence[Optional[Fraction]]) -> Optional[Fraction]:
    """Equal-weight mean over checkpoints of (I-A) for one input block."""
    if len(wsr_I) != len(wsr_A) or not wsr_I:
        raise ValueError("checkpoint alignment required")
    acc = Fraction(0)
    n = 0
    for i, a in zip(wsr_I, wsr_A):
        if i is None or a is None:
            return None
        acc += (i - a)
        n += 1
    return acc / n


def per_input_dAE(wsr_A: Sequence[Optional[Fraction]], wsr_EFT: Optional[Fraction]) -> Optional[Fraction]:
    """Equal-weight mean over checkpoints of (A-EFT); EFT is shared across checkpoints."""
    if wsr_EFT is None or not wsr_A:
        return None
    acc = Fraction(0)
    n = 0
    for a in wsr_A:
        if a is None:
            return None
        acc += (a - wsr_EFT)
        n += 1
    return acc / n


def mean_fraction(xs: Sequence[Fraction]) -> Fraction:
    if not xs:
        raise ValueError("empty")
    return sum(xs, Fraction(0)) / len(xs)


def paired_t_ci(values: Sequence[float], alpha: float = 0.05) -> Dict[str, Any]:
    """Two-sided t CI on the mean of N independent input-block differences. Not 4N."""
    import math
    n = len(values)
    if n < 2:
        return {"n": n, "mean": None, "sd": None, "df": None, "ci_low": None, "ci_high": None, "t": None}
    mu = sum(values) / n
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    sd = sqrt(var)
    se = sd / sqrt(n)
    from scipy.stats import t as student_t
    crit = float(student_t.ppf(1.0 - alpha / 2.0, n - 1))
    tstat = mu / se if se > 0 else (math.inf if mu > 0 else (-math.inf if mu < 0 else 0.0))
    return {
        "n": n,
        "df": n - 1,
        "mean": mu,
        "sd": sd,
        "se": se,
        "t": tstat,
        "ci_low": mu - crit * se,
        "ci_high": mu + crit * se,
        "alpha": alpha,
        "unit": "independent input blocks, not 4N",
    }


def flip_accounting(
    episodes: Iterable[Dict[str, Any]],
) -> Dict[str, Any]:
    """Align by workflow_id; explain macro mean(WSR_I-WSR_A) from exclusive class changes.

    Each episode dict needs: admitted_ids (common check), class_A and class_I maps
    workflow_id -> class, wsr_A, wsr_I as Fraction.
    Other outcomes (failed/unfinished) are counted, never dropped.
    """
    n = 0
    sum_d = Fraction(0)
    sum_explained = Fraction(0)
    counts = {
        "late_to_success": 0,
        "success_to_late": 0,
        "failed_to_success": 0,
        "success_to_failed": 0,
        "unfinished_to_success": 0,
        "success_to_unfinished": 0,
        "other_non_success_reclass": 0,
        "unchanged": 0,
        "admission_mismatch_episodes": 0,
        "common_admission_episodes": 0,
    }
    per_episode = []
    for ep in episodes:
        ids_a = set(map(str, ep["admitted_ids_A"]))
        ids_i = set(map(str, ep["admitted_ids_I"]))
        wsr_a = ep["wsr_A"]
        wsr_i = ep["wsr_I"]
        d = wsr_i - wsr_a
        n += 1
        sum_d += d
        if ids_a != ids_i:
            counts["admission_mismatch_episodes"] += 1
            per_episode.append({
                "test_seed": ep.get("test_seed"),
                "admission_mismatch": True,
                "d": str(d),
                "explained": None,
            })
            continue
        counts["common_admission_episodes"] += 1
        adm = len(ids_a)
        if adm <= 0:
            per_episode.append({
                "test_seed": ep.get("test_seed"),
                "admission_mismatch": False,
                "d": str(d),
                "explained": "0",
            })
            continue
        ca = {str(k): v for k, v in ep["class_A"].items()}
        ci = {str(k): v for k, v in ep["class_I"].items()}
        suc_a = suc_i = 0
        explained_num = 0  # net success count change
        flips = []
        for wid in sorted(ids_a):
            a = ca.get(wid, "unfinished")
            b = ci.get(wid, "unfinished")
            if a == "success":
                suc_a += 1
            if b == "success":
                suc_i += 1
            if a == b:
                counts["unchanged"] += 1
                continue
            if a == "late" and b == "success":
                counts["late_to_success"] += 1
            elif a == "success" and b == "late":
                counts["success_to_late"] += 1
            elif a == "failed" and b == "success":
                counts["failed_to_success"] += 1
            elif a == "success" and b == "failed":
                counts["success_to_failed"] += 1
            elif a == "unfinished" and b == "success":
                counts["unfinished_to_success"] += 1
            elif a == "success" and b == "unfinished":
                counts["success_to_unfinished"] += 1
            else:
                counts["other_non_success_reclass"] += 1
            flips.append({"workflow_id": wid, "from": a, "to": b})
        explained_num = suc_i - suc_a
        explained = Fraction(explained_num, adm)
        sum_explained += explained
        per_episode.append({
            "test_seed": ep.get("test_seed"),
            "admission_mismatch": False,
            "admitted": adm,
            "d": str(d),
            "explained": str(explained),
            "match": d == explained,
            "flips": flips,
        })
    macro = (sum_d / n) if n else None
    macro_expl = (sum_explained / n) if n else None
    return {
        "n_episodes": n,
        "macro_d_I_minus_A": None if macro is None else str(macro),
        "macro_d_float": None if macro is None else float(macro),
        "macro_explained": None if macro_expl is None else str(macro_expl),
        "accounting_identity_holds": macro == macro_expl and counts["admission_mismatch_episodes"] == 0,
        "counts": counts,
        "per_episode": per_episode,
    }


def correspondence_majority(
    episodes_with_change: Sequence[Dict[str, Any]],
    snapshot_diff_nonzero_keys: Sequence[str],
) -> Dict[str, Any]:
    """Descriptive mediation check: majority of changed episodes have a resource snapshot difference.

    This is not a causal identification claim.
    """
    n = len(episodes_with_change)
    if n == 0:
        return {"n": 0, "n_nonzero": 0, "majority": False, "keys": list(snapshot_diff_nonzero_keys)}
    n_nz = sum(1 for e in episodes_with_change if e.get("snapshot_diff_nonzero"))
    return {
        "n": n,
        "n_nonzero": n_nz,
        "majority": n_nz * 2 > n,
        "fraction": float(Fraction(n_nz, n)),
        "keys_considered": list(snapshot_diff_nonzero_keys),
        "claim_level": "state-mediation description, not causal identification",
    }


def followup_gate(
    slack3_per_ckpt_mean: Sequence[float],
    slack3_block_dI: Sequence[float],
    accounting_holds: bool,
    correspondence_majority_ok: bool,
    ci: Dict[str, Any],
) -> Dict[str, Any]:
    """Pre-registered stop / continue rule. No training in this function."""
    all_ckpt_pos = all(x > 0 for x in slack3_per_ckpt_mean) and len(slack3_per_ckpt_mean) == 4
    mean4 = sum(slack3_per_ckpt_mean) / 4.0 if slack3_per_ckpt_mean else 0.0
    mean_pos = mean4 > 0
    ci_excludes_0 = ci.get("ci_low") is not None and ci["ci_low"] > 0
    proceed = bool(all_ckpt_pos and mean_pos and ci_excludes_0 and accounting_holds and correspondence_majority_ok)
    reason = []
    if not mean_pos:
        reason.append("slack3_4ckpt_mean_I_minus_A_not_gt_0")
    if not all_ckpt_pos:
        reason.append("slack3_not_all_four_checkpoint_means_gt_0")
    if not ci_excludes_0:
        reason.append("slack3_paired_CI_does_not_lie_entirely_above_0")
    if not accounting_holds:
        reason.append("flip_accounting_identity_failed")
    if not correspondence_majority_ok:
        reason.append("first_arrival_snapshot_correspondence_not_met")
    if proceed:
        reason.append("all_pre_registered_conditions_met")
    return {
        "proceed_to_single_factor_optimization": proceed,
        "stop_no_training": not proceed,
        "reasons": reason,
        "slack3_4ckpt_mean": mean4,
        "slack3_per_ckpt_mean": list(slack3_per_ckpt_mean),
        "n_blocks": len(slack3_block_dI),
        "ci": {k: ci[k] for k in ("n", "df", "mean", "ci_low", "ci_high", "unit") if k in ci},
    }

"""Execute diagnostic policy variants using the existing event environment."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
import torch

from ..archive import _append
from ..environment import Job, Result, ServiceEnvironment
from ..policy import GraphInputs, evaluate
from ..runner import GraphCache
from ..statistics import WINDOWS


@dataclass(frozen=True)
class Group:
    name: str
    actor: bool
    trained_residual: bool
    sample: bool


GROUPS = {
    "A1": Group("Deterministic EFT", False, False, False),
    "A2": Group("Sample EFT, zero residual", False, False, True),
    "A3": Group("Greedy H-DAS, zero residual", True, False, False),
    "A4": Group("Sample trained H-DAS", True, True, True),
    "A5": Group("Greedy trained H-DAS", True, True, False),
}
QUANTILES = (5, 25, 50, 75, 95)
SCORE_COLUMNS = ("eft_seconds", "eft_prior_logit", "residual_logit", "policy_logit",
                 "prior_softmax_probability", "softmax_probability")
CANDIDATE_BINS = ("1", "2–4", "5–16", "17–64", "65+")


def zero_residual_copy(policy):
    actor = deepcopy(policy)
    with torch.no_grad():
        final = actor.residual_head[-1]
        final.weight.zero_()
        final.bias.zero_()
    return actor


def sample_index(probabilities, rng):
    # Same inverse-CDF rule as the original Decision.sample.
    cumulative = np.cumsum(probabilities)
    return min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(cumulative) - 1)


@dataclass
class Rollout:
    metrics: dict
    decisions: list
    executions: list[Job]
    results: list[Result]
    support_sha256: str


def _quantiles(values):
    if not len(values):
        return {f"p{q:02d}": None for q in QUANTILES}
    return {f"p{q:02d}": float(value) for q, value in zip(QUANTILES, np.percentile(values, QUANTILES))}


def _window_metrics(trace, results):
    windows = {}
    for window in WINDOWS:
        rows = [row for row in results if window == "full" or trace.window(row.arrival) == window]
        on_time = [row.residence for row in rows if row.status == "on_time"]
        windows[window] = {
            "requests": len(rows), "on_time": len(on_time), "on_time_rate": len(on_time) / len(rows),
            "timeouts": sum(row.status == "timeout" for row in rows),
            "execution_failures": sum(row.status == "failed" for row in rows),
            "residence_mean_s": float(np.mean([row.residence for row in rows])),
            "delivery_p95_s": float(np.percentile(on_time, 95)) if on_time else None,
        }
    return windows


def _bin_number(n):
    return int(np.searchsorted([1, 4, 16, 64], n))


def _decision_stats(snapshot, action, scores, prior, residual, prior_pmf, pmf, behavior):
    eft = snapshot.eft_seconds
    global_best = eft == eft.min()
    selected_task = snapshot.pairs[action][:2]
    same_task = np.fromiter((candidate[:2] == selected_task for candidate in snapshot.pairs),
                            dtype=np.bool_, count=len(eft))
    node_best = eft[same_task].min()
    return {
        "candidate_count": len(eft),
        "selected_task_node_candidates": int(same_task.sum()),
        "fastest_global": bool(global_best[action]),
        "fastest_node": bool(eft[action] == node_best),
        "global_eft_gap_s": float(eft[action] - eft.min()),
        "node_eft_gap_s": float(eft[action] - node_best),
        "best_eft_softmax_mass": float(pmf[global_best].sum()),
        "pure_prior_best_eft_mass": float(prior_pmf[global_best].sum()),
        "residual_shift_best_eft_mass": float((pmf - prior_pmf)[global_best].sum()),
        "residual_probability_total_variation": float(0.5 * np.abs(pmf - prior_pmf).sum()),
        "selected_behavior_probability": float(behavior[action]),
        "selected_softmax_probability": float(pmf[action]),
        "prior_span": float(np.ptp(prior)),
        "residual_span": float(np.ptp(residual)),
        "top_action_changed": int(np.argmax(scores)) != int(np.argmin(eft)),
    }


def _summarize_decisions(stats):
    means = {key: float(np.mean([row[key] for row in stats])) for key in stats[0]}
    eligible = [row for row in stats if row["selected_task_node_candidates"] >= 2]
    means["fastest_node_multiple_options"] = (
        float(np.mean([row["fastest_node"] for row in eligible])) if eligible else None
    )
    means["dispatches_multiple_node_options"] = len(eligible)
    means["dispatches"] = len(stats)
    means["candidate_count_p95"] = float(np.percentile([row["candidate_count"] for row in stats], 95))
    bins = {name: {"decisions": 0, "global_best": 0, "eft_softmax_mass_sum": 0.0} for name in CANDIDATE_BINS}
    for row in stats:
        target = bins[CANDIDATE_BINS[_bin_number(row["candidate_count"])]]
        target["decisions"] += 1
        target["global_best"] += row["fastest_global"]
        target["eft_softmax_mass_sum"] += row["best_eft_softmax_mass"]
    return means, bins


@torch.no_grad()
def run_group(trace, code, actor, *, eft_scale, archive):
    group = GROUPS[code]
    if group.actor != (actor is not None):
        raise ValueError(f"Wrong actor for diagnostic group {code}")

    env = ServiceEnvironment(trace, update_estimates=False)
    rng = np.random.default_rng(np.random.SeedSequence((*trace.seed, 91)))
    cache = GraphCache(actor, GraphInputs.from_trace(trace)) if actor is not None else None
    hidden = actor.initial_hidden() if actor is not None else None
    decisions, executions, stats, score_rows = [], [], [], []
    supports = hashlib.sha256()
    snapshot, feedback = env.seek_decision()
    if feedback.execution or feedback.results:
        _append(archive, {"type": "before_first_decision", "feedback": asdict(feedback)})
        executions.extend(feedback.execution)

    while snapshot is not None:
        eft = torch.from_numpy(snapshot.eft_seconds)
        prior = -eft_scale * eft
        if actor is not None:
            evaluated = evaluate(actor, snapshot, hidden, cache.for_snapshot(snapshot))
            hidden = evaluated.hidden_after
            residual = actor.residual_head(evaluated.encoded).squeeze(-1).to(dtype=torch.float64)
            scores = evaluated.logits
            if not torch.equal(prior + residual, scores):
                raise AssertionError(f"{code}: actor scoring disagrees with recorded prior and residual")
        else:
            residual = torch.zeros_like(prior)
            scores = prior
        if not group.trained_residual and torch.count_nonzero(residual):
            raise AssertionError(f"{code}: residual must be zero")
        pmf = torch.softmax(scores, dim=0).numpy()
        prior_pmf = pmf if not group.trained_residual else torch.softmax(prior, dim=0).numpy()
        if group.sample:
            action = sample_index(pmf, rng)
            behavior = pmf
        else:
            action = int(np.argmin(snapshot.eft_seconds)) if code == "A1" else int(torch.argmax(scores))
            behavior = np.zeros_like(pmf)
            behavior[action] = 1.0

        pair = snapshot.pairs[action]
        decision = _decision_stats(snapshot, action, scores.numpy(), prior.numpy(), residual.numpy(),
                                   prior_pmf, pmf, behavior)
        stats.append(decision)
        data = np.column_stack((eft.numpy(), prior.numpy(), residual.numpy(), scores.numpy(), prior_pmf, pmf))
        score_rows.append(data)
        supports.update(json.dumps((snapshot.time, snapshot.pairs, snapshot.eft_seconds.tolist()),
                                   separators=(",", ":"), allow_nan=False).encode("utf-8"))
        decisions.append((snapshot.time, pair))
        env.dispatch(pair, behavior_version=0)
        next_snapshot, feedback = env.seek_decision()
        executions.extend(feedback.execution)
        _append(archive, {
            "type": "dispatch", "event": len(decisions) - 1, "decision_time_s": snapshot.time,
            "ready": snapshot.ready, "mask": snapshot.mask.tolist(), "legal_pairs": snapshot.pairs,
            "columns": SCORE_COLUMNS, "scores": data.tolist(), "behavior_probability": behavior.tolist(),
            "action_index": action, "action": pair, "statistics": decision, "feedback": asdict(feedback),
        })
        snapshot = next_snapshot

    results = sorted(env.results.values(), key=lambda row: row.request)
    identity = [(r.request, r.arrival, r.deadline) for r in results]
    if identity != [(r.index, r.arrival, r.deadline) for r in trace.requests]:
        raise AssertionError(f"{code}: request ledger failed to close")
    if len(decisions) != len(executions) or not decisions:
        raise AssertionError(f"{code}: incomplete dispatch or execution ledger")
    arrays = np.concatenate(score_rows)
    means, bins = _summarize_decisions(stats)
    metrics = {
        "windows": _window_metrics(trace, results),
        "task_dispatch_to_finish_s": _quantiles([job.end - job.start for job in executions]),
        "task_compute_s": _quantiles([job.compute_end - job.compute_start for job in executions]),
        "task_dispatch_to_finish_mean_s": float(np.mean([job.end - job.start for job in executions])),
        "task_compute_mean_s": float(np.mean([job.compute_end - job.compute_start for job in executions])),
        "decision": means, "by_candidate_count": bins, "wait_events": env.wait_events,
        "score_distributions": {name: _quantiles(arrays[:, j]) for j, name in enumerate(SCORE_COLUMNS)},
        "candidate_scores": len(arrays), "selected_probability_distribution":
            _quantiles([row["selected_behavior_probability"] for row in stats]),
    }
    return Rollout(metrics, decisions, executions, results, supports.hexdigest())


def _first_difference(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b)) if len(a) != len(b) else None


def parity(eft, actor_zero):
    differences = {
        key: _first_difference(getattr(eft, key), getattr(actor_zero, key))
        for key in ("decisions", "executions", "results")
    }
    return {"identical": eft.support_sha256 == actor_zero.support_sha256
            and all(value is None for value in differences.values()),
            "identical_candidate_sequences": eft.support_sha256 == actor_zero.support_sha256,
            "first_differences": differences,
            "eft_dispatches": len(eft.decisions), "actor_dispatches": len(actor_zero.decisions)}

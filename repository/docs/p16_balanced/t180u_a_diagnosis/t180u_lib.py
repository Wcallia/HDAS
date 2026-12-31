# -*- coding: utf-8 -*-
"""t180u phase-1 diagnostics helpers. No training, no eval launch, no writes to official OUT."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

OUTCOMES = ("success", "late", "failed", "unfinished")
FOURCELLS = ("Aonly", "EFTonly", "both", "neither")
SCENES = ("C0", "slack3", "ratio20", "stress")
A_MODELS = ("A_s1", "A_s2", "A_s3", "A_s4")


def classify_workflow(rec: Mapping[str, Any]) -> dict:
    """Frozen t164/t178 classifier. Classes are intended to be mutually exclusive."""
    completed = bool(rec.get("completed"))
    success = bool(rec.get("success"))
    makespan = rec.get("makespan")
    deadline = rec.get("deadline_relative")
    if deadline is None:
        deadline = rec.get("deadline")
    if makespan is not None and deadline is not None:
        recomputed = bool(completed and float(makespan) <= float(deadline))
        if recomputed != success:
            raise RuntimeError(
                f"success flag mismatch wf={rec.get('workflow_id')} seed={rec.get('test_seed')}"
            )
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
    flags = {
        "success": bool(success),
        "late": bool(late),
        "failed": bool(failed),
        "unfinished": bool(unfinished),
        "completed": bool(completed),
        "makespan": makespan,
        "cdc": rec.get("cdc_kb"),
        "status": status,
    }
    hits = [k for k in OUTCOMES if flags[k]]
    flags["exclusive_ok"] = len(hits) == 1
    flags["classes"] = hits
    flags["class"] = hits[0] if len(hits) == 1 else None
    return flags


def exo_identity_payload(rec: Mapping[str, Any]) -> dict:
    """Exogenous structural identity. Excludes workflow_id, placement, times, status."""
    deadline = rec.get("deadline_relative")
    if deadline is None:
        deadline = rec.get("deadline")
    tasks = rec.get("tasks") or {}
    if isinstance(tasks, dict):
        items = list(tasks.items())
    else:
        items = [(t.get("id") or t.get("task_id") or t.get("name"), t) for t in tasks]
    task_part = []
    for tid, t in sorted(items, key=lambda x: str(x[0])):
        t = t or {}
        preds = t.get("predecessors") or []
        task_part.append(
            {
                "id": str(tid),
                "compute_workload": t.get("compute_workload"),
                "input_size": t.get("input_size"),
                "output_size": t.get("output_size"),
                "predecessors": sorted(str(x) for x in preds),
            }
        )
    edges = rec.get("edges") or []
    norm_edges = sorted([tuple(str(x) for x in e) for e in edges])
    return {
        "create_time": rec.get("create_time"),
        "deadline": deadline,
        "edges": norm_edges,
        "preferred_agent_id": rec.get("preferred_agent_id"),
        "tasks": task_part,
    }


def exo_identity_hash(rec: Mapping[str, Any]) -> str:
    payload = exo_identity_payload(rec)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def workflow_covariates(rec: Mapping[str, Any], reference_frequency: float = 1e10) -> dict:
    tasks = rec.get("tasks") or {}
    vals = list(tasks.values()) if isinstance(tasks, dict) else list(tasks or [])
    compute = 0.0
    inp = 0.0
    out = 0.0
    for t in vals:
        compute += float(t.get("compute_workload") or 0)
        inp += float(t.get("input_size") or 0)
        out += float(t.get("output_size") or 0)
    deadline = rec.get("deadline_relative")
    if deadline is None:
        deadline = rec.get("deadline")
    deadline_f = float(deadline) if deadline is not None else None
    seq = (compute / float(reference_frequency)) if reference_frequency else None
    tightness = (deadline_f / seq) if (deadline_f is not None and seq) else None
    edges = rec.get("edges") or []
    return {
        "n_tasks": len(vals),
        "n_edges": len(edges),
        "total_compute": compute,
        "total_input_size": inp,
        "total_output_size": out,
        "deadline": deadline_f,
        "create_time": rec.get("create_time"),
        "arrival_slot": rec.get("arrival_slot"),
        "preferred_agent_id": rec.get("preferred_agent_id"),
        "seq_time_proxy_s": seq,
        "deadline_over_seq_proxy": tightness,
    }


def as_fraction(success: int, admitted: int) -> Fraction:
    if admitted == 0:
        raise ValueError("zero_admitted")
    if success < 0 or admitted < 0 or success > admitted:
        raise ValueError("invalid_success_admitted")
    return Fraction(success, admitted)


def equal_mean(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise ValueError("empty_mean")
    return sum(values, Fraction(0)) / len(values)


def pooled_wsr(pairs: Sequence[tuple[int, int]]) -> Fraction | None:
    success = sum(s for s, _a in pairs)
    admitted = sum(a for _s, a in pairs)
    if admitted == 0:
        return None
    return Fraction(success, admitted)


def fourcell(a_success: bool, eft_success: bool) -> str:
    if a_success and eft_success:
        return "both"
    if a_success and not eft_success:
        return "Aonly"
    if (not a_success) and eft_success:
        return "EFTonly"
    return "neither"


def empty_fourcell() -> dict:
    return {k: 0 for k in FOURCELLS}


def add_fourcell(dst: dict, key: str, n: int = 1) -> None:
    dst[key] = dst.get(key, 0) + n


def first_action_vector_fork(actions_a: Sequence[Mapping], actions_e: Sequence[Mapping]) -> dict:
    """First slot where the 10-agent action vectors differ. Unbound actions are not skipped."""
    map_a = {int(r["slot"]): list(r["actions"]) for r in actions_a}
    map_e = {int(r["slot"]): list(r["actions"]) for r in actions_e}
    slots_a = sorted(map_a)
    slots_e = sorted(map_e)
    common = sorted(set(map_a) & set(map_e))
    only_a = sorted(set(map_a) - set(map_e))
    only_e = sorted(set(map_e) - set(map_a))
    fork = None
    for sl in common:
        if map_a[sl] != map_e[sl]:
            agents = [i for i, (x, y) in enumerate(zip(map_a[sl], map_e[sl])) if x != y]
            # length mismatch
            if len(map_a[sl]) != len(map_e[sl]):
                agents = list(range(max(len(map_a[sl]), len(map_e[sl]))))
            fork = {
                "slot": sl,
                "differing_agents": agents,
                "a_actions": map_a[sl],
                "e_actions": map_e[sl],
            }
            break
    return {
        "first_action_fork_slot": None if fork is None else fork["slot"],
        "differing_agents": None if fork is None else fork["differing_agents"],
        "a_actions": None if fork is None else fork["a_actions"],
        "e_actions": None if fork is None else fork["e_actions"],
        "identical_on_common_slots": fork is None,
        "n_slots_a": len(slots_a),
        "n_slots_e": len(slots_e),
        "n_common_slots": len(common),
        "n_slots_only_a": len(only_a),
        "n_slots_only_e": len(only_e),
        "min_slot_a": slots_a[0] if slots_a else None,
        "min_slot_e": slots_e[0] if slots_e else None,
    }


def bound_agents_by_slot(decisions: Sequence[Mapping]) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for r in decisions:
        sl = int(r["slot"])
        out.setdefault(sl, set()).add(int(r["agent_id"]))
    return out


def first_bound_record_fork(
    recs_a: Sequence[Mapping],
    recs_e: Sequence[Mapping],
    keys: Sequence[str],
) -> dict:
    """First slot where the set of bound records (decisions or assignments) differs."""

    def bag(recs):
        by = {}
        for r in recs:
            sl = int(r["slot"])
            tup = tuple((k, r.get(k)) for k in keys)
            by.setdefault(sl, []).append(tup)
        for sl in by:
            by[sl] = sorted(by[sl])
        return by

    ba, be = bag(recs_a), bag(recs_e)
    common = sorted(set(ba) | set(be))
    for sl in common:
        if ba.get(sl) != be.get(sl):
            return {"first_bound_fork_slot": sl, "identical": False}
    return {"first_bound_fork_slot": None, "identical": True}


def annotate_fork_binding(fork: dict, decisions_a, decisions_e, assignments_a, assignments_e, first_arrival_slot) -> dict:
    out = dict(fork)
    out["first_arrival_slot"] = first_arrival_slot
    slot = fork.get("first_action_fork_slot")
    if slot is None:
        out["fork_before_first_arrival"] = None
        out["differing_agents_bound_in_either_decision_log"] = None
        out["differing_agents_unbound_in_both_decision_logs"] = None
        out["same_state_comparable_at_action_fork"] = True  # no fork
        out["binding_note"] = "no_action_vector_fork_on_common_slots"
        return out
    bound_a = bound_agents_by_slot(decisions_a).get(slot, set())
    bound_e = bound_agents_by_slot(decisions_e).get(slot, set())
    agents = list(fork.get("differing_agents") or [])
    bound_either = [i for i in agents if i in bound_a or i in bound_e]
    unbound_both = [i for i in agents if i not in bound_a and i not in bound_e]
    out["differing_agents_bound_in_either_decision_log"] = bound_either
    out["differing_agents_unbound_in_both_decision_logs"] = unbound_both
    out["n_differing_bound"] = len(bound_either)
    out["n_differing_unbound"] = len(unbound_both)
    out["fork_before_first_arrival"] = (
        None if first_arrival_slot is None else bool(slot < int(first_arrival_slot))
    )
    # Same-state comparable only if no earlier action-vector fork (this IS the first)
    # and we are comparing the action at this slot. Resource state is still unobserved.
    out["same_prefix_until_this_slot"] = True
    out["resource_state_observed"] = False
    out["binding_note"] = (
        "first_action_fork_has_bound_decision_on_a_differing_agent"
        if bound_either
        else "first_action_fork_all_differing_agents_unbound_in_decision_logs"
    )
    dec_fork = first_bound_record_fork(
        decisions_a,
        decisions_e,
        ("agent_id", "workflow_id", "subtask_id", "proposed", "post_repair", "exec_device"),
    )
    asg_fork = first_bound_record_fork(
        assignments_a,
        assignments_e,
        ("workflow_id", "subtask_id", "assigned_agent_id", "preferred_agent_id"),
    )
    out["first_decision_record_fork_slot"] = dec_fork["first_bound_fork_slot"]
    out["first_assignment_record_fork_slot"] = asg_fork["first_bound_fork_slot"]
    if out["first_decision_record_fork_slot"] is not None and slot is not None:
        out["decision_fork_after_action_fork"] = out["first_decision_record_fork_slot"] > slot
    else:
        out["decision_fork_after_action_fork"] = None
    return out


def quantile_edges(values: Sequence[float], q: Sequence[float]) -> list[float]:
    if not values:
        return []
    xs = sorted(float(v) for v in values)
    n = len(xs)
    edges = []
    for p in q:
        if p <= 0:
            edges.append(xs[0])
            continue
        if p >= 1:
            edges.append(xs[-1])
            continue
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        edges.append(xs[idx])
    # unique monotone
    out = []
    for e in edges:
        if not out or e > out[-1]:
            out.append(e)
    return out


def bucket(value: float | None, edges: Sequence[float]) -> str:
    if value is None or not edges:
        return "na"
    for i, e in enumerate(edges):
        if value <= e:
            return f"le_{i+1}_of_{len(edges)}_{e:.6g}"
    return f"gt_{len(edges)}_{edges[-1]:.6g}"


def frac_json(x: Fraction | None) -> dict | None:
    if x is None:
        return None
    return {"fraction": f"{x.numerator}/{x.denominator}", "float": float(x)}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

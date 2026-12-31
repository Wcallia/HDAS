# -*- coding: utf-8 -*-
"""P10 per-decision read-only diagnostics (HDAS_P10_DECISION_DIAG=1).

Does not alter actions, rewards, observations, or training. Only records
decision-time state for first submission of each real DAG subtask.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


def enabled() -> bool:
    return os.environ.get("HDAS_P10_DECISION_DIAG", "") == "1"


def _finite(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _queue_load(node) -> Dict[str, Any]:
    ps = getattr(node, "priority_server", None)
    if ps is None:
        return {"queue_tasks": None, "wait_time": None}
    n_q = sum(len(q) for q in ps.priority_queues.values())
    n_proc = len(getattr(ps, "currently_processing", None) or [])
    n_buf = len(getattr(node, "batch_buffer", None) or [])
    n_bp = len(getattr(node, "batch_processing", None) or [])
    wait = None
    try:
        # prefer env helpers when present
        wait = None
    except Exception:
        wait = None
    return {
        "queue_tasks": int(n_q + n_proc + n_buf + n_bp),
        "n_queued": int(n_q),
        "n_processing": int(n_proc),
    }


def candidate_snapshot(world, agent, avail) -> List[Dict[str, Any]]:
    """Decision-time EFT / availability for local, each edge, cloud (same projector as HEFT)."""
    avail = np.asarray(avail).ravel()
    n = int(avail.shape[0])
    now = float(world.time) * float(world.slot_time)
    out = []
    for a in range(n):
        available = bool(int(avail[a]) == 1)
        row = {"action": int(a), "available": available, "eft": None, "finish_abs": None, "kind": None, "queue": None, "channel": None}
        if a == 0:
            row["kind"] = "local"
        elif a <= len(world.servers):
            row["kind"] = "edge"
            s = world.servers[a - 1]
            row["node_id"] = int(s.id)
            q = _queue_load(s)
            try:
                q["wait_time"] = float(world._edge_queue_wait_time(s))
            except Exception:
                pass
            row["queue"] = q
            try:
                g = None
                if agent.state.power_gain and s.id in agent.state.power_gain:
                    g = float(agent.state.power_gain[s.id])
                row["channel"] = {"power_gain": g}
            except Exception:
                pass
        else:
            row["kind"] = "cloud"
            ci = a - len(world.servers) - 1
            if 0 <= ci < len(world.clouds):
                c = world.clouds[ci]
                row["node_id"] = int(c.id)
                q = _queue_load(c)
                try:
                    q["wait_time"] = float(world._cloud_queue_wait_time(c))
                except Exception:
                    pass
                row["queue"] = q
        if available:
            try:
                eft = float(world._projected_completion_time(agent, a))
                if np.isfinite(eft):
                    row["eft"] = eft
                    row["finish_abs"] = now + eft
            except Exception:
                pass
        out.append(row)
    return out


def critical_path_info(wf, st) -> Dict[str, Any]:
    """Best-effort critical-path-ish fields already on the workflow/subtask objects."""
    info = {
        "n_tasks": None,
        "n_predecessors": None,
        "n_successors": None,
        "upward_rank_if_cached": None,
    }
    if wf is None or st is None:
        return info
    try:
        info["n_tasks"] = len(wf.tasks)
        info["n_predecessors"] = len(getattr(st, "predecessors", []) or [])
        info["n_successors"] = len(getattr(st, "successors", []) or [])
        # deadline / create already logged elsewhere; CP length if present
        if hasattr(wf, "critical_path_time"):
            info["critical_path_time"] = float(wf.critical_path_time)
        if hasattr(st, "upward_rank"):
            info["upward_rank_if_cached"] = float(st.upward_rank)
    except Exception:
        pass
    return info


def classify_row(kind: str) -> str:
    """dag_first_submit | idle_or_background | unassigned_other"""
    return kind


class P10Logger:
    def __init__(self, evaluation_dir: Path, test_seed: int, method: str, training_seed=None, scenario=None):
        self.evaluation_dir = Path(evaluation_dir)
        self.test_seed = int(test_seed)
        self.method = method
        self.training_seed = training_seed
        self.scenario = scenario
        self.rows: List[Dict[str, Any]] = []
        self.non_dag_rows: List[Dict[str, Any]] = []
        self._seen_dag: Set[Tuple[str, str]] = set()  # (workflow_id, subtask_id) first-submit logged
        self._pending_outcome: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def maybe_log(
        self,
        *,
        world,
        aid: int,
        slot: int,
        action: int,
        avail,
        probs=None,
        heft_action=None,
        hdas_action=None,
        is_baseline_heft: bool = False,
    ) -> None:
        if not enabled():
            return
        agent = world.agents[aid]
        st, wf = world._current_agent_subtasks.get(agent.id, (None, None))
        now = float(world.time) * float(world.slot_time)
        cands = candidate_snapshot(world, agent, avail)

        if st is None or wf is None:
            # idle / background — separate stream, not in DAG denominator
            self.non_dag_rows.append({
                "category": "idle_or_background",
                "test_seed": self.test_seed,
                "method": self.method,
                "training_seed": self.training_seed,
                "scenario": self.scenario,
                "slot": int(slot),
                "world_time": float(world.time),
                "now": now,
                "agent_id": int(aid),
                "action": int(action),
                "heft_action": None if heft_action is None else int(heft_action),
                "candidates": cands,
            })
            return

        wid = str(wf.workflow_id)
        sid = str(getattr(st, "task_id", ""))
        key = (wid, sid)
        if key in self._seen_dag:
            return  # only first submission decision
        self._seen_dag.add(key)

        abs_dl = float(wf.create_time) + float(wf.deadline)
        rem_dl = abs_dl - now
        compute = float(getattr(st, "compute_workload", getattr(st, "exe_data", 0.0)) or 0.0)

        # edge-faster & on-time flags at decision time (for later analysis; not used to change action)
        edge_cands = [c for c in cands if c["kind"] == "edge" and c["available"] and c["eft"] is not None]
        cloud_cands = [c for c in cands if c["kind"] == "cloud" and c["available"] and c["eft"] is not None]
        best_edge = min(edge_cands, key=lambda c: c["eft"]) if edge_cands else None
        best_cloud = min(cloud_cands, key=lambda c: c["eft"]) if cloud_cands else None
        edge_faster_than_cloud = (
            best_edge is not None and best_cloud is not None and best_edge["eft"] < best_cloud["eft"] - 1e-12
        )
        edge_ontime = (
            best_edge is not None and best_edge["finish_abs"] is not None and best_edge["finish_abs"] <= abs_dl + 1e-9
        )

        row = {
            "category": "dag_first_submit",
            "test_seed": self.test_seed,
            "method": self.method,
            "training_seed": self.training_seed,
            "scenario": self.scenario,
            "slot": int(slot),
            "world_time": float(world.time),
            "now": now,
            "agent_id": int(aid),
            "workflow_id": wid,
            "subtask_id": sid,
            "owner_agent_preferred": getattr(wf, "preferred_agent_id", None),
            "remaining_deadline": rem_dl,
            "abs_deadline": abs_dl,
            "create_time": float(wf.create_time),
            "deadline_relative": float(wf.deadline),
            "compute_workload": compute,
            "critical_path": critical_path_info(wf, st),
            "candidates": cands,
            "hdas_or_policy_action": int(action) if not is_baseline_heft else (None if hdas_action is None else int(hdas_action)),
            "action_probs": probs,
            "heft_action": int(heft_action) if heft_action is not None else (int(action) if is_baseline_heft else None),
            "actual_action": int(action),
            "edge_faster_than_cloud": bool(edge_faster_than_cloud),
            "best_edge_ontime": bool(edge_ontime),
            "edge_faster_and_ontime": bool(edge_faster_than_cloud and edge_ontime),
            "chose_cloud": bool(cands[action]["kind"] == "cloud") if 0 <= action < len(cands) else None,
            "chose_edge": bool(cands[action]["kind"] == "edge") if 0 <= action < len(cands) else None,
            "chose_local": bool(cands[action]["kind"] == "local") if 0 <= action < len(cands) else None,
            # outcome filled later — must not backfill decision fields
            "outcome": None,
            "subtask_final_status": None,
        }
        self.rows.append(row)
        self._pending_outcome[key] = row

    def attach_outcomes(self, world, admitted_workflows) -> None:
        """After episode: associate final subtask/workflow outcome without rewriting decision-time fields."""
        # Build task status from admitted workflows
        for wf in admitted_workflows:
            wid = str(wf.workflow_id)
            wf_success = False
            try:
                complete = bool(wf.is_complete()) if hasattr(wf, "is_complete") else str(getattr(wf, "status", "")) == "completed"
                if complete:
                    ms = float(wf.get_makespan())
                    wf_success = ms <= float(wf.deadline) + 1e-9
                    wf_late = complete and not wf_success
                else:
                    wf_late = False
                wf_failed = str(getattr(wf, "status", "")) == "failed"
                wf_unfinished = (not complete) and (not wf_failed)
            except Exception:
                complete, wf_success, wf_late, wf_failed, wf_unfinished = False, False, False, False, True
            for tid, t in wf.tasks.items():
                key = (wid, str(tid))
                row = self._pending_outcome.get(key)
                if row is None:
                    continue
                st = str(getattr(t, "status", ""))
                if st == "finished" or st == "completed":
                    # subtask finished; workflow-level on-time/late
                    if wf_success:
                        outcome = "on_time"
                    elif wf_late or (complete and not wf_success):
                        outcome = "late"
                    else:
                        outcome = "finished_unknown_wf"
                elif st == "failed" or wf_failed:
                    outcome = "failed"
                else:
                    outcome = "unfinished"
                row["outcome"] = outcome
                row["subtask_final_status"] = st
                row["workflow_success"] = bool(wf_success)
                row["workflow_completed"] = bool(complete)

    def flush(self) -> None:
        self.evaluation_dir.mkdir(parents=True, exist_ok=True)
        dag_path = self.evaluation_dir / ("p10_decisions_seed%d.jsonl" % self.test_seed)
        with dag_path.open("w", encoding="utf-8") as f:
            for row in self.rows:
                f.write(json.dumps(row, default=str) + "\n")
        other = self.evaluation_dir / ("p10_non_dag_seed%d.jsonl" % self.test_seed)
        with other.open("w", encoding="utf-8") as f:
            for row in self.non_dag_rows:
                f.write(json.dumps(row, default=str) + "\n")

"""Frozen exogenous workflow traces for fair multi-method evaluation.

Format version 1 JSON per test_seed. When installed on a MecWorld, arrivals and
DAG content come from the file (independent of args.seed / training seed and of
policy).

Device semantics (IMPORTANT):
  (a) External source device: not modeled as a separate physical origin in this
      env. Trace field preferred_agent_id is AUDIT-ONLY metadata sampled at
      generation time; it is NOT forced at replay and is NOT an external source.
  (b) Environment admission / assignment: MecWorld._assign_dag_tasks maps ready
      subtasks to currently-idle agents (idle set is policy-dependent). Under the
      trace flag every (slot, workflow_id, subtask_id, agent_id) is logged; we do
      NOT rebind preferred_agent_id because it is not an external source.
  (c) Policy execution device: local / edge / cloud placement chosen by the
      method after physical repair()/mask. May differ across methods.

Dedicated test_seed-derived RNGs under the flag (do not consume global streams):
  assign shuffle, Task.type, mobility (Gauss-Markov noise), channel Rayleigh.
  Optional exo_log / assignment_log buffers for paired acceptance.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np

from .dag_workflow import DAGWorkflow

TRACE_FORMAT_VERSION = 1
ARRIVAL_STREAM_OFFSET = 900000
ASSIGN_STREAM_OFFSET = 700000
TASK_TYPE_STREAM_OFFSET = 800000
DAG_STREAM_OFFSET = 0  # DAGGenerator seed = test_seed + DAG_STREAM_OFFSET
MOBILITY_STREAM_OFFSET = 600000
CHANNEL_STREAM_OFFSET = 500000
INIT_POS_STREAM_OFFSET = 400000


def trace_path(trace_dir: Path | str, test_seed: int) -> Path:
    return Path(trace_dir) / f"test_seed_{int(test_seed)}.json"


def content_payload(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Fields that define exogenous workflow content (hashed)."""
    return {
        "format_version": trace.get("format_version"),
        "test_seed": trace.get("test_seed"),
        "episode_length": trace.get("episode_length"),
        "dag_ratio": trace.get("dag_ratio"),
        "dag_type": trace.get("dag_type"),
        "dag_num_tasks": trace.get("dag_num_tasks"),
        "deadline_slack": trace.get("deadline_slack"),
        "reference_frequency": trace.get("reference_frequency"),
        "slot_time": trace.get("slot_time"),
        "workflows": trace.get("workflows"),
    }


def content_sha256(trace: Dict[str, Any]) -> str:
    blob = json.dumps(content_payload(trace), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_trace(path: Path | str, trace: Dict[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = content_sha256(trace)
    trace = dict(trace)
    trace["content_sha256"] = digest
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return digest


def load_trace(path: Path | str) -> Dict[str, Any]:
    path = Path(path)
    trace = json.loads(path.read_text(encoding="utf-8"))
    if int(trace.get("format_version", -1)) != TRACE_FORMAT_VERSION:
        raise ValueError(f"unsupported trace format_version in {path}: {trace.get('format_version')}")
    digest = content_sha256(trace)
    stored = trace.get("content_sha256")
    if stored and stored != digest:
        raise ValueError(f"content_sha256 mismatch in {path}: stored={stored} computed={digest}")
    return trace


def workflow_from_record(rec: Dict[str, Any]) -> DAGWorkflow:
    """Rebuild a DAGWorkflow from a frozen record. Deadline comes from the trace."""
    dag = nx.DiGraph()
    tasks = rec["tasks"]
    for tid, t in tasks.items():
        dag.add_node(
            str(tid),
            compute_workload=float(t["compute_workload"]),
            input_size=float(t["input_size"]),
            output_size=float(t["output_size"]),
        )
    for u, v in rec.get("edges") or []:
        dag.add_edge(str(u), str(v))
    # Ensure predecessor lists in nodes match edges (DAGWorkflow reads graph)
    wf = DAGWorkflow(
        workflow_id=str(rec["workflow_id"]),
        dag=dag,
        deadline=float(rec["deadline"]),
        priority=int(rec.get("priority", 1)),
    )
    return wf


def _annotate_critical_path(world, wf: DAGWorkflow) -> None:
    from .critical_path import compute_critical_path

    freq = getattr(world, "server_freq_ghz", 20.0)
    exec_times = {}
    for tid, t in wf.tasks.items():
        base_est = t.compute_workload / (freq * 1e9)
        ewma_val = world.dag_task_ewma.get(str(t.task_id), base_est)
        exec_times[tid] = ewma_val
    try:
        cp, est, lst = compute_critical_path(wf.dag, exec_times)
        for tid in cp:
            wf.tasks[tid].is_critical = True
        for tid, e in est.items():
            if tid in wf.tasks:
                wf.tasks[tid].est = e
        for tid, l in lst.items():
            if tid in wf.tasks:
                wf.tasks[tid].lst = l
    except Exception:
        pass


def install_trace_replay(world, trace_dir: Path | str, test_seed: int) -> Dict[str, Any]:
    """Replace arrival/DAG generation with a frozen trace for this episode.

    Also installs dedicated RNGs (test_seed-keyed, never touch global streams):
      assign shuffle: random.Random(test_seed + ASSIGN_STREAM_OFFSET)
      Task.type:      np.random.RandomState(test_seed + TASK_TYPE_STREAM_OFFSET)
      mobility:       np.random.RandomState(test_seed + MOBILITY_STREAM_OFFSET)
      channel:        np.random.RandomState(test_seed + CHANNEL_STREAM_OFFSET)
      init positions: np.random.RandomState(test_seed + INIT_POS_STREAM_OFFSET)

    preferred_agent_id is AUDIT-ONLY and is NOT forced (see module docstring).
    Enables world._assignment_log and world._exo_log buffers for paired acceptance.
    """
    path = trace_path(trace_dir, test_seed)
    trace = load_trace(path)
    if int(trace["test_seed"]) != int(test_seed):
        raise ValueError(f"trace test_seed {trace['test_seed']} != requested {test_seed}")

    by_slot: Dict[int, List[Dict[str, Any]]] = {}
    for rec in trace["workflows"]:
        slot = int(rec["arrival_slot"])
        by_slot.setdefault(slot, []).append(rec)

    world._workflow_trace = trace
    world._workflow_trace_by_slot = by_slot
    world._workflow_trace_path = str(path)
    world._assign_rng = random.Random(int(test_seed) + ASSIGN_STREAM_OFFSET)
    world._task_type_rng = np.random.RandomState(int(test_seed) + TASK_TYPE_STREAM_OFFSET)
    world._mobility_rng = np.random.RandomState(int(test_seed) + MOBILITY_STREAM_OFFSET)
    world._channel_rng = np.random.RandomState(int(test_seed) + CHANNEL_STREAM_OFFSET)
    world._init_pos_rng = np.random.RandomState(int(test_seed) + INIT_POS_STREAM_OFFSET)
    world._assignment_log = []
    world._exo_log = []
    world._exo_log_enabled = True
    world._decision_log = []
    world._decision_seen = set()
    world._reward_comp_log = []
    world._use_workflow_trace = True

    def generate_from_trace():
        if world.time > int(trace.get("arrival_horizon", 200)):
            return
        for rec in world._workflow_trace_by_slot.get(int(world.time), []):
            # Prefer manager id sequence but force the frozen id for fingerprint stability.
            _ = world.workflow_manager.next_workflow_id()
            wf = workflow_from_record(rec)
            # Keep frozen id (next_workflow_id already advanced counter).
            wf.workflow_id = str(rec["workflow_id"])
            # Re-key if manager used a different id during construction — rebuild tasks map keys stay tid.
            wf.create_time = float(world.time) * float(world.slot_time)
            # Deadline already from trace (relative seconds).
            # Stash preferred_agent_id for audit (never used as forced assignment).
            try:
                setattr(wf, "preferred_agent_id", rec.get("preferred_agent_id"))
            except Exception:
                pass
            world.workflow_manager.add_workflow(wf)
            _annotate_critical_path(world, wf)

    world._generate_dag_workflows = generate_from_trace
    return trace


def uninstall_trace_replay(world, original_generate=None) -> None:
    world._use_workflow_trace = False
    world._workflow_trace = None
    world._workflow_trace_by_slot = None
    world._workflow_trace_path = None
    world._assign_rng = None
    world._task_type_rng = None
    world._mobility_rng = None
    world._channel_rng = None
    world._init_pos_rng = None
    world._assignment_log = None
    world._exo_log = None
    world._exo_log_enabled = False
    world._decision_log = None
    world._decision_seen = None
    world._reward_comp_log = None
    if original_generate is not None:
        world._generate_dag_workflows = original_generate


def install_no_trace_eval_streams(world, test_seed: int) -> None:
    """Isolate no-trace official-eval exogenous streams from args.seed and global RNG.

    Uses the same offsets as install_trace_replay. Does not load traces and does
    not change min-EFT placement semantics. Re-seeds DAGGenerator.rng to
    test_seed + DAG_STREAM_OFFSET so both compared arms share DAG content.
    Call after env.seed(test_seed) and before env.reset(). When frozen traces
    are installed, use install_trace_replay instead (this function is a no-op
    if world._use_workflow_trace is already true). Also enables the same
    _assignment_log / _exo_log buffers used under traces, for paired-acceptance
    artifacts only; this does not change stream seeding or environment dynamics.
    """
    if getattr(world, "_use_workflow_trace", False):
        return
    ts = int(test_seed)
    world._assign_rng = random.Random(ts + ASSIGN_STREAM_OFFSET)
    world._task_type_rng = np.random.RandomState(ts + TASK_TYPE_STREAM_OFFSET)
    world._mobility_rng = np.random.RandomState(ts + MOBILITY_STREAM_OFFSET)
    world._channel_rng = np.random.RandomState(ts + CHANNEL_STREAM_OFFSET)
    world._init_pos_rng = np.random.RandomState(ts + INIT_POS_STREAM_OFFSET)
    gen = getattr(world, "_dag_generator", None)
    if gen is not None and hasattr(gen, "rng"):
        gen.rng = np.random.RandomState(ts + DAG_STREAM_OFFSET)
    # Logging only (same buffers as install_trace_replay). Does not touch RNGs,
    # transitions, or training. Lets official no-trace eval write exo/assignment
    # artifacts for input-pairing checks.
    world._assignment_log = []
    world._exo_log = []
    world._exo_log_enabled = True


def snapshot_exo_state(world) -> dict:
    """Compact exogenous state for pairing: positions, channels, faults (not queues)."""
    import hashlib
    import json as _json
    agents = []
    for a in world.agents:
        pos = [float(x) for x in a.state.p_pos]
        vel = [float(x) for x in a.state.p_vel]
        gains = {str(k): float(v) for k, v in (getattr(a.state, "power_gain", None) or {}).items()}
        agents.append({"id": int(a.id), "pos": pos, "vel": vel, "gains": gains})
    faults = []
    for s in world.servers:
        if getattr(s, "_is_faulted", False):
            faults.append(int(s.id))
    payload = {"slot": int(world.time), "agents": agents, "faulted_servers": faults}
    blob = _json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["hash16"] = hashlib.sha256(blob).hexdigest()[:16]
    return payload


def fingerprint_workflows_from_trace(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for rec in trace["workflows"]:
        tasks = []
        for tid in sorted(rec["tasks"].keys(), key=str):
            t = rec["tasks"][tid]
            tasks.append({
                "tid": str(tid),
                "compute": float(t["compute_workload"]),
                "input": float(t["input_size"]),
                "output": float(t["output_size"]),
                "preds": list(t.get("predecessors") or []),
                "task_type": int(t.get("task_type", 0)),
            })
        rows.append({
            "workflow_id": rec["workflow_id"],
            "arrival_slot": int(rec["arrival_slot"]),
            "create_time": float(rec["create_time"]),
            "deadline": float(rec["deadline"]),
            "priority": int(rec.get("priority", 1)),
            "n_edges": len(rec.get("edges") or []),
            "edges": [list(e) for e in (rec.get("edges") or [])],
            "tasks": tasks,
            "preferred_agent_id": rec.get("preferred_agent_id"),
        })
    return rows

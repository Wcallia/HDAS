# -*- coding: utf-8 -*-
"""Read-only / intervention hooks for t181u. Official onpolicy files are not edited.

Install by importing this module before tools.revision_experiment evaluate.
Modes (HDAS_T181U_MODE):
  observe  - log proposed action, EFT substitute, submits, first-arrival snapshot;
             do not change actions, RNG, admission, generation, or scoring.
  intervene - same logs; only pre-first-DAG actual background submits use frozen
              min_eft_placement_action; from first arrival onward, original A.
  null     - walk the rewrite path but apply the original proposed index (identity).

RNN / actor stepping remains in official evaluate; this module never calls the
policy and does not bind extra tasks (bind would consume _sample_task_type).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from t181u_lib import apply_decode_flags, should_intervene_submit

_INSTALLED = False
_ORIG: Dict[str, Any] = {}
_MODE = "observe"
_LOGDIR: Optional[Path] = None


def mode() -> str:
    return os.environ.get("HDAS_T181U_MODE", _MODE) or "observe"


def logdir() -> Optional[Path]:
    raw = os.environ.get("HDAS_T181U_LOGDIR") or ""
    return Path(raw) if raw else _LOGDIR


def _owner_kind(agent) -> Optional[str]:
    task = getattr(agent, "task", None)
    owner = getattr(task, "owner", None) if task is not None else None
    return getattr(owner, "kind", None)


def _dag_bound(world, agent) -> bool:
    cur = getattr(world, "_current_agent_subtasks", None) or {}
    return agent.id in cur and cur[agent.id][0] is not None


def _is_inflight(world, agent) -> bool:
    ex = getattr(world, "execution", None)
    if ex is None:
        return False
    return bool(ex.is_inflight(agent))


def _task_state(agent) -> Optional[int]:
    task = getattr(agent, "task", None)
    if task is None:
        return None
    return int(getattr(task, "_state", 0) or 0)


def snapshot_resources(world) -> Dict[str, Any]:
    """First-DAG-arrival snapshot. Units are explicit in the record.

    remaining_computation: task-queue cycle units (same field used by official
    wait-time helpers). power/freq: cycles per second. slot_time: seconds.
    backhaul_mbps: megabits per second. _link_free_t and backlog: seconds
    (now_t = current_slot * slot_time; backlog = max(0, _link_free_t - now_t)).
    upload sizes elsewhere are kilobytes.
    """
    slot = int(getattr(world, "time", 0) or 0)
    slot_time = float(getattr(world, "slot_time", 0.0) or 0.0)
    now_t = slot * slot_time
    edges = []
    for server in list(getattr(world, "servers", []) or []):
        ps = server.priority_server
        queues = []
        rem = 0.0
        nq = 0
        for pri, queue in (ps.priority_queues or {}).items():
            qrem = 0.0
            items = []
            for item in queue:
                task = item.get("task") if isinstance(item, dict) else item
                rc = float(getattr(task, "remaining_computation", 0.0) or 0.0)
                qrem += rc
                items.append({
                    "task_id": str(getattr(task, "task_id", getattr(task, "id", ""))),
                    "remaining_computation_cycles": rc,
                    "owner_kind": str(getattr(getattr(task, "owner", None), "kind", None)),
                })
            rem += qrem
            nq += len(queue)
            queues.append({"priority": pri, "n": len(queue), "remaining_computation_cycles": qrem, "items": items})
        power = float(getattr(ps, "total_computation_power", getattr(server, "freq", 0.0)))
        edges.append({
            "server_id": int(getattr(server, "id", 0)),
            "n_queued": nq,
            "remaining_computation_cycles": rem,
            "compute_power_cycles_per_s": power,
            "remaining_compute_seconds": rem / max(power, 1e-9),
            "faulted": bool(getattr(server, "_is_faulted", False)),
            "queues": queues,
        })
    clouds = []
    for cloud in list(getattr(world, "clouds", []) or []):
        rem = 0.0
        buf = []
        for item in list(getattr(cloud, "batch_buffer", []) or []):
            task = item.get("task") if isinstance(item, dict) else item
            rc = float(getattr(task, "remaining_computation", 0.0) or 0.0)
            rem += rc
            buf.append({
                "task_id": str(getattr(task, "task_id", getattr(task, "id", ""))),
                "remaining_computation_cycles": rc,
                "ready_slot": item.get("ready_slot") if isinstance(item, dict) else None,
                "owner_kind": str(getattr(getattr(task, "owner", None), "kind", None)),
            })
        proc = []
        for task in list(getattr(cloud, "batch_processing", []) or []):
            rc = float(getattr(task, "remaining_computation", 0.0) or 0.0)
            rem += rc
            proc.append({
                "task_id": str(getattr(task, "task_id", getattr(task, "id", ""))),
                "remaining_computation_cycles": rc,
                "owner_kind": str(getattr(getattr(task, "owner", None), "kind", None)),
            })
        ps = cloud.priority_server
        power = float(getattr(cloud, "freq", getattr(ps, "total_computation_power", 0.0)))
        mbps = float(getattr(cloud, "backhaul_mbps", 0.0) or 0.0)
        link_free = float(getattr(cloud, "_link_free_t", 0.0) or 0.0)
        backlog = max(0.0, link_free - now_t) if mbps > 0 else 0.0
        clouds.append({
            "cloud_id": int(getattr(cloud, "id", 0)),
            "n_batch_buffer": len(buf),
            "n_batch_processing": len(proc),
            "remaining_computation_cycles": rem,
            "compute_power_cycles_per_s": power,
            "remaining_compute_seconds": rem / max(power, 1e-9),
            "backhaul_mbps": mbps,
            "link_free_t_seconds": link_free,
            "now_t_seconds": now_t,
            "backhaul_backlog_seconds": backlog,
            "max_concurrency": int(getattr(cloud, "max_concurrency", 0) or 0),
            "batch_buffer": buf,
            "batch_processing": proc,
        })
    return {
        "slot": slot,
        "slot_time_seconds": slot_time,
        "now_t_seconds": now_t,
        "units": {
            "remaining_computation": "cycles",
            "compute_power": "cycles_per_second",
            "slot_time": "seconds",
            "link_free_t": "seconds",
            "backhaul_backlog": "seconds",
            "backhaul_mbps": "megabits_per_second",
            "input_data": "kilobytes",
        },
        "edge": edges,
        "cloud": clouds,
        "edge_remaining_computation_cycles_sum": sum(e["remaining_computation_cycles"] for e in edges),
        "cloud_remaining_computation_cycles_sum": sum(c["remaining_computation_cycles"] for c in clouds),
        "cloud_backhaul_backlog_seconds_sum": sum(c["backhaul_backlog_seconds"] for c in clouds),
    }


def _apply_index(world, agent, action_idx: int) -> None:
    world._set_agent_action_index(agent, int(action_idx))
    flags = apply_decode_flags(world.num_servers, action_idx)
    agent._offload_to_cloud = bool(flags["offload_to_cloud"])
    agent._cloud_idx = int(flags["cloud_idx"])
    agent.cur_server_id = int(flags["cur_server_id"])


def _eft_index(world, agent) -> Optional[int]:
    from onpolicy.utils.eft_rule_placement import min_eft_placement_action
    avail = getattr(agent, "avail_action", None)
    if avail is None:
        return None
    n = len(avail)
    try:
        idx = int(min_eft_placement_action(world, agent, avail, n))
    except Exception as exc:
        return None
    if not world._is_action_available(agent, idx):
        return None
    return idx


def _ensure_buffers(world) -> None:
    if not hasattr(world, "_t181_first_dag_arrived"):
        world._t181_first_dag_arrived = False
        world._t181_first_dag_arrival_slot = None
        world._t181_first_dag_ids = []
        world._t181_arrival_snapshot = None
        world._t181_action_log = []
        world._t181_n_changed_placements = 0
        world._t181_n_slots_changed = 0
        world._t181_submit_log = []


def _ensure_generate_wrap(world) -> None:
    _ensure_buffers(world)
    gen = getattr(world, "_generate_dag_workflows", None)
    if gen is None or getattr(gen, "_t181_wrapped", False):
        return

    def wrapped():
        wm = getattr(world, "workflow_manager", None)
        before = set(map(str, wm.active_workflows.keys())) if wm is not None else set()
        gen()
        if getattr(world, "_t181_first_dag_arrived", False):
            return
        after = set(map(str, wm.active_workflows.keys())) if wm is not None else set()
        new = sorted(after - before)
        if not new:
            return
        world._t181_first_dag_arrived = True
        world._t181_first_dag_arrival_slot = int(world.time)
        world._t181_first_dag_ids = new
        world._t181_arrival_snapshot = snapshot_resources(world)
        world._t181_action_log.append({
            "event": "first_dag_arrival",
            "slot": int(world.time),
            "workflow_ids": new,
            "snapshot": world._t181_arrival_snapshot,
        })

    wrapped._t181_wrapped = True
    world._generate_dag_workflows = wrapped


def maybe_rewrite(world) -> None:
    """Called after all agents have official action decode and before costs.

    Same-slot rule: if generate already admitted the first DAG at the start of
    this slot (assign_before or not), first_dag_arrived is True and no rewrite
    occurs, even if the policy chose unbound actions. If the first arrival is
    only peeked at the end of this slot, first_dag_arrived is still False
    during this function, so this slot's actual background submits may be
    rewritten; the peek then sets the flag for subsequent slots.
    """
    _ensure_buffers(world)
    _ensure_generate_wrap(world)
    md = mode()
    slot = int(getattr(world, "time", 0) or 0)
    changed_this_slot = False
    for agent in list(getattr(world, "agents", []) or []):
        proposed = int(world._selected_action_index(agent))
        inflight = _is_inflight(world, agent)
        kind = _owner_kind(agent)
        dag = _dag_bound(world, agent)
        state = _task_state(agent)
        first = bool(getattr(world, "_t181_first_dag_arrived", False))
        eligible = should_intervene_submit(first, inflight, kind, state, dag)
        eft = None
        applied = proposed
        changed = False
        # Eligible or observe/null may still compute EFT for a would-be submit.
        compute_eft = (not inflight) and state not in (2, 3) and (eligible or md in ("observe", "null", "intervene"))
        if compute_eft and eligible:
            eft = _eft_index(world, agent)
        if eligible and md == "intervene" and eft is not None and int(eft) != proposed:
            _apply_index(world, agent, int(eft))
            applied = int(eft)
            changed = True
        elif eligible and md == "null":
            # Identity path: re-apply the proposed index (must be a no-op).
            _apply_index(world, agent, proposed)
            applied = proposed
            changed = False
        rec = {
            "event": "placement",
            "slot": slot,
            "agent_id": int(getattr(agent, "id", -1)),
            "first_dag_arrived": first,
            "eligible_prearrival_background_submit": bool(eligible),
            "is_inflight": bool(inflight),
            "owner_kind": kind,
            "dag_bound": bool(dag),
            "task_state": state,
            "proposed_A": proposed,
            "eft_substitute": eft,
            "applied": applied,
            "changed": changed,
            "mode": md,
        }
        world._t181_action_log.append(rec)
        if changed:
            world._t181_n_changed_placements += 1
            changed_this_slot = True
    if changed_this_slot:
        world._t181_n_slots_changed += 1


def _wrap_execution_emit():
    """Record actual submit events (read-only)."""
    from onpolicy.envs.my.execution_lifecycle import ExecutionLifecycle
    if getattr(ExecutionLifecycle.emit, "_t181_wrapped", False):
        return
    orig = ExecutionLifecycle.emit

    def emit(self, event, **fields):
        orig(self, event, **fields)
        world = getattr(self, "world", None)
        if world is None or event not in ("submit", "bind", "cancel", "terminal"):
            return
        _ensure_buffers(world)
        rec = {"event": event, "slot": int(getattr(world, "time", 0) or 0)}
        rec.update({k: fields[k] for k in fields if k != "owner"})
        if "owner" in fields:
            owner = fields["owner"]
            rec["owner"] = owner if isinstance(owner, dict) else {
                "kind": getattr(owner, "kind", None),
                "workflow": getattr(owner, "workflow", None),
                "subtask": getattr(owner, "subtask", None),
            }
        world._t181_submit_log.append(rec)

    emit._t181_wrapped = True
    ExecutionLifecycle.emit = emit
    _ORIG["ExecutionLifecycle.emit"] = orig


def _flush_episode(world) -> None:
    dest = logdir()
    if dest is None or world is None:
        return
    dest.mkdir(parents=True, exist_ok=True)
    seed = None
    trace = getattr(world, "_workflow_trace", None) or {}
    if "test_seed" in trace:
        seed = int(trace["test_seed"])
    rec = {
        "test_seed": seed,
        "mode": mode(),
        "first_dag_arrival_slot": getattr(world, "_t181_first_dag_arrival_slot", None),
        "first_dag_ids": getattr(world, "_t181_first_dag_ids", []),
        "arrival_snapshot": getattr(world, "_t181_arrival_snapshot", None),
        "n_changed_placements": int(getattr(world, "_t181_n_changed_placements", 0) or 0),
        "n_slots_changed": int(getattr(world, "_t181_n_slots_changed", 0) or 0),
        "n_action_records": len(getattr(world, "_t181_action_log", []) or []),
        "n_submit_records": len(getattr(world, "_t181_submit_log", []) or []),
        "actions": getattr(world, "_t181_action_log", []),
        "submits": getattr(world, "_t181_submit_log", []),
    }
    path = dest / f"episode_{seed if seed is not None else 'unknown'}.json"
    path.write_text(json.dumps(rec, ensure_ascii=False, default=str), encoding="utf-8")
    # compact episode index line
    idx = dest / "episode_index.jsonl"
    slim = {k: rec[k] for k in (
        "test_seed", "mode", "first_dag_arrival_slot", "first_dag_ids",
        "n_changed_placements", "n_slots_changed", "n_action_records", "n_submit_records",
    )}
    slim["arrival_snapshot_summary"] = None
    snap = rec.get("arrival_snapshot")
    if isinstance(snap, dict):
        slim["arrival_snapshot_summary"] = {
            "slot": snap.get("slot"),
            "edge_remaining_computation_cycles_sum": snap.get("edge_remaining_computation_cycles_sum"),
            "cloud_remaining_computation_cycles_sum": snap.get("cloud_remaining_computation_cycles_sum"),
            "cloud_backhaul_backlog_seconds_sum": snap.get("cloud_backhaul_backlog_seconds_sum"),
        }
    with idx.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(slim, ensure_ascii=False, default=str) + "\n")


def install(mode_name: Optional[str] = None) -> None:
    global _INSTALLED, _MODE
    if mode_name:
        os.environ["HDAS_T181U_MODE"] = str(mode_name)
        _MODE = str(mode_name)
    if _INSTALLED:
        return
    from onpolicy.envs.my.core import MecWorld
    from onpolicy.envs.my.environment import MultiAgentMecEnv
    MECEnv = MultiAgentMecEnv  # factory in MY_env.py returns this class

    _ORIG["MecWorld.step"] = MecWorld.step
    _ORIG["MecWorld.update_agent_action_state"] = MecWorld.update_agent_action_state
    _ORIG["MECEnv.close"] = getattr(MECEnv, "close", None)
    _ORIG["MECEnv.reset"] = MECEnv.reset

    orig_update = MecWorld.update_agent_action_state

    def update_agent_action_state(self, agent):
        orig_update(self, agent)
        agents = list(getattr(self, "agents", []) or [])
        if agents and agent is agents[-1]:
            maybe_rewrite(self)

    orig_step = MecWorld.step

    def step(self):
        _ensure_generate_wrap(self)
        return orig_step(self)

    orig_reset = MECEnv.reset

    def reset(self):
        out = orig_reset(self)
        world = getattr(self, "world", None)
        if world is not None:
            # New episode on this env (evaluate usually builds a fresh env).
            world._t181_first_dag_arrived = False
            world._t181_first_dag_arrival_slot = None
            world._t181_first_dag_ids = []
            world._t181_arrival_snapshot = None
            world._t181_action_log = []
            world._t181_n_changed_placements = 0
            world._t181_n_slots_changed = 0
            world._t181_submit_log = []
            _ensure_generate_wrap(world)
        return out

    orig_close = _ORIG["MECEnv.close"]

    def close(self):
        try:
            _flush_episode(getattr(self, "world", None))
        finally:
            if orig_close is not None:
                return orig_close(self)

    MecWorld.update_agent_action_state = update_agent_action_state
    MecWorld.step = step
    MECEnv.reset = reset
    MECEnv.close = close
    _wrap_execution_emit()
    _INSTALLED = True


def install_from_env() -> None:
    install(os.environ.get("HDAS_T181U_MODE", "observe"))


def uninstall() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    from onpolicy.envs.my.core import MecWorld
    from onpolicy.envs.my.environment import MultiAgentMecEnv
    MECEnv = MultiAgentMecEnv  # factory in MY_env.py returns this class
    from onpolicy.envs.my.execution_lifecycle import ExecutionLifecycle
    MecWorld.step = _ORIG["MecWorld.step"]
    MecWorld.update_agent_action_state = _ORIG["MecWorld.update_agent_action_state"]
    MECEnv.close = _ORIG["MECEnv.close"]
    MECEnv.reset = _ORIG["MECEnv.reset"]
    if "ExecutionLifecycle.emit" in _ORIG:
        ExecutionLifecycle.emit = _ORIG["ExecutionLifecycle.emit"]
    if _ORIG.get("MECEnv.close") is not None:
        MECEnv.close = _ORIG["MECEnv.close"]
    elif hasattr(MECEnv, "close"):
        try:
            delattr(MECEnv, "close")
        except Exception:
            pass
    _INSTALLED = False

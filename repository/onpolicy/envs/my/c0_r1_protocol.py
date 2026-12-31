# -*- coding: utf-8 -*-
"""C0-R1 training protocol helpers (opt-in).

Training episode: stop new arrivals after slot `arrival_horizon` (default 200),
keep stepping admitted workflows until each completes/fails or the drain
horizon (max admitted deadline slot) is reached, then mark true terminal.

WSR diagnostic reward: each admitted workflow contributes 1/N once on on-time
success (else 0). N is the admitted count after arrivals stop. Completions
before N is locked defer their 1/N credit until lock (slot arrival_horizon).
N is used ONLY for reward scaling — never written into observations.

Default C0 behavior is unchanged unless world/args flags enable this module.
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Set, Tuple


def enabled(args_or_world) -> bool:
    if args_or_world is None:
        return False
    return bool(getattr(args_or_world, "c0_r1_protocol", False) or getattr(args_or_world, "_c0_r1_protocol", False))


def install_on_world(world, args) -> None:
    """Call once after env construction / on each reset when protocol is on."""
    world._c0_r1_protocol = True
    world._c0_r1_arrival_horizon = int(getattr(args, "c0_r1_arrival_horizon", 200))
    world._c0_r1_episode_done = False
    world._c0_r1_drain_end_slot = None
    world._c0_r1_admitted_ids = set()  # type: Set[str]
    world._c0_r1_N = None  # locked after arrivals stop
    world._c0_r1_N_locked = False
    world._c0_r1_credited = set()  # workflow_ids already paid 1/N
    world._c0_r1_pending_success = []  # ids succeeded before N lock
    world._c0_r1_team_return = 0.0  # undiscounted team sum (count once)
    world._c0_r1_success_count = 0
    world._c0_r1_log = []  # diagnostic rows
    # Wrap current generation to stop arrivals after horizon + track admissions.
    # Always re-wrap so this remains effective after install_trace_replay replaces generate.
    current = world._generate_dag_workflows

    def generate():
        horizon = int(getattr(world, "_c0_r1_arrival_horizon", 200))
        if int(world.time) > horizon:
            return
        current()
        if getattr(world, "workflow_manager", None) is not None:
            for wid in list(world.workflow_manager.active_workflows.keys()):
                world._c0_r1_admitted_ids.add(str(wid))
            for wf in list(getattr(world.workflow_manager, "completed_workflows", []) or []):
                world._c0_r1_admitted_ids.add(str(wf.workflow_id))

    world._generate_dag_workflows = generate
    world._c0_r1_gen_wrapped = True


def on_reset(world, args) -> None:
    if not enabled(args) and not enabled(world):
        return
    install_on_world(world, args)
    world._c0_r1_episode_done = False
    world._c0_r1_drain_end_slot = None
    world._c0_r1_admitted_ids = set()
    world._c0_r1_N = None
    world._c0_r1_N_locked = False
    world._c0_r1_credited = set()
    world._c0_r1_pending_success = []
    world._c0_r1_team_return = 0.0
    world._c0_r1_success_count = 0
    world._c0_r1_log = []


def _lock_N_if_needed(world) -> None:
    horizon = int(getattr(world, "_c0_r1_arrival_horizon", 200))
    if world._c0_r1_N_locked:
        return
    if int(world.time) < horizon:
        return
    # Refresh admitted from manager
    if getattr(world, "workflow_manager", None) is not None:
        for wid in world.workflow_manager.active_workflows.keys():
            world._c0_r1_admitted_ids.add(str(wid))
        for wf in world.workflow_manager.completed_workflows:
            world._c0_r1_admitted_ids.add(str(wf.workflow_id))
    N = max(len(world._c0_r1_admitted_ids), 1)
    world._c0_r1_N = N
    world._c0_r1_N_locked = True
    # Drain end from admitted deadlines
    slot_time = float(getattr(world, "slot_time", 0.05) or 0.05)
    end_slot = horizon
    wfs = []
    wfs.extend(world.workflow_manager.active_workflows.values())
    wfs.extend(world.workflow_manager.completed_workflows)
    for wf in wfs:
        create = float(getattr(wf, "create_time", 0.0) or 0.0)
        rel = float(getattr(wf, "deadline", 0.0) or 0.0)
        abs_dl = create + rel
        end_slot = max(end_slot, int(math.ceil(float(abs_dl) / slot_time)) + 1)
    world._c0_r1_drain_end_slot = int(end_slot)


def _workflow_ontime_success(wf, world) -> bool:
    # Match revision_experiment.workflow_record: success = complete and makespan <= wf.deadline
    complete = False
    if hasattr(wf, "is_complete"):
        try:
            complete = bool(wf.is_complete())
        except Exception:
            complete = False
    if not complete:
        complete = str(getattr(wf, "status", "")) == "completed"
    if not complete:
        return False
    try:
        ms = float(wf.get_makespan())
    except Exception:
        return False
    rel = float(getattr(wf, "deadline", 0.0) or 0.0)
    return ms <= rel + 1e-9


def collect_wsr_step_reward(world) -> Tuple[float, Dict[str, Any]]:
    """Return per-agent reward value (broadcast scalar) and diag info for this step.

    Team credit 1/N is counted once into world._c0_r1_team_return; each agent
    receives the same scalar for PPO (broadcast). Callers must NOT multiply by
    num_agents when logging team return.
    """
    info = {"issued": [], "deferred_flush": [], "N": world._c0_r1_N, "N_locked": world._c0_r1_N_locked}
    if getattr(world, "workflow_manager", None) is None:
        return 0.0, info

    _lock_N_if_needed(world)

    # Discover newly completed successes
    for wf in list(world.workflow_manager.completed_workflows):
        wid = str(wf.workflow_id)
        world._c0_r1_admitted_ids.add(wid)
        if wid in world._c0_r1_credited:
            continue
        if wid in world._c0_r1_pending_success:
            continue
        if not _workflow_ontime_success(wf, world):
            # mark credited as 0 so we don't reconsider
            world._c0_r1_credited.add(wid)
            continue
        if not world._c0_r1_N_locked:
            world._c0_r1_pending_success.append(wid)
        else:
            # pay immediately
            pass  # handled below with pending flush together

    r = 0.0
    N = world._c0_r1_N
    if world._c0_r1_N_locked and N:
        # flush pending + any new successes this step
        to_pay = []
        for wid in list(world._c0_r1_pending_success):
            if wid not in world._c0_r1_credited:
                to_pay.append(wid)
        world._c0_r1_pending_success = []
        for wf in list(world.workflow_manager.completed_workflows):
            wid = str(wf.workflow_id)
            if wid in world._c0_r1_credited:
                continue
            if _workflow_ontime_success(wf, world):
                to_pay.append(wid)
            else:
                world._c0_r1_credited.add(wid)
        # unique
        seen = set()
        for wid in to_pay:
            if wid in seen or wid in world._c0_r1_credited:
                continue
            seen.add(wid)
            credit = 1.0 / float(N)
            r += credit
            world._c0_r1_team_return += credit
            world._c0_r1_success_count += 1
            world._c0_r1_credited.add(wid)
            info["issued"].append({"workflow_id": wid, "credit": credit})

    # Episode terminal check after reward accounting
    update_episode_done(world)
    info["team_return"] = world._c0_r1_team_return
    info["success_count"] = world._c0_r1_success_count
    info["N"] = world._c0_r1_N
    info["episode_done"] = world._c0_r1_episode_done
    info["drain_end_slot"] = world._c0_r1_drain_end_slot
    world._c0_r1_log.append({"slot": int(world.time), **{k: info[k] for k in info if k != "issued"}, "n_issued": len(info["issued"])})
    return float(r), info


def update_episode_done(world) -> bool:
    horizon = int(getattr(world, "_c0_r1_arrival_horizon", 200))
    if int(world.time) < horizon:
        world._c0_r1_episode_done = False
        return False
    _lock_N_if_needed(world)
    end_slot = world._c0_r1_drain_end_slot
    if end_slot is None:
        world._c0_r1_episode_done = False
        return False
    # True terminal when past drain horizon (admitted deadlines expired)
    if int(world.time) >= int(end_slot):
        world._c0_r1_episode_done = True
        return True
    # Or earlier if nothing active left after arrivals stopped
    active = len(world.workflow_manager.active_workflows) if world.workflow_manager else 0
    if active == 0 and int(world.time) >= horizon:
        world._c0_r1_episode_done = True
        return True
    world._c0_r1_episode_done = False
    return False


def is_episode_done(world) -> bool:
    return bool(getattr(world, "_c0_r1_episode_done", False))
# -*- coding: utf-8 -*-
"""Opt-in per-episode exogenous scenario mix for training (P5 path A).

When enabled via --train_scenario_mix, each env reset samples one of
{C0, slack3, ratio20, stress} with equal probability 0.25 and applies only
deadline_slack / dag_num_tasks / dag_ratio. Network, obs, reward, and PPO
hyperparams are untouched. Default off: no behavioral change.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

MIX_LABELS: Tuple[str, ...] = ("C0", "slack3", "ratio20", "stress")
MIX_PROBS: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)
MIX_PARAMS: Dict[str, Dict[str, float]] = {
    "C0": {"deadline_slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 10.0},
    "slack3": {"deadline_slack": 3.0, "dag_num_tasks": 8, "dag_ratio": 10.0},
    "ratio20": {"deadline_slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 20.0},
    "stress": {"deadline_slack": 3.0, "dag_num_tasks": 12, "dag_ratio": 20.0},
}
MIX_STREAM_OFFSET = 770_031
BALANCED_STREAM_OFFSET = 870_031

# --- Exploratory (dag_num_tasks, num_servers) grid, all other C0 params fixed ---
# deadline_slack and dag_ratio are pinned to the C0 scene (10, 10); only the DAG
# size and the edge-server count vary.  A single policy covers all four cells via
# the padded interface in grid_interface.py (--max_servers 8).
GRID_LABELS: Tuple[str, ...] = ("n8_M4", "n20_M4", "n8_M8", "n20_M8")
GRID_CELLS: Dict[str, Dict[str, float]] = {
    "n8_M4": {"deadline_slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 10.0, "num_servers": 4},
    "n20_M4": {"deadline_slack": 10.0, "dag_num_tasks": 20, "dag_ratio": 10.0, "num_servers": 4},
    "n8_M8": {"deadline_slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 10.0, "num_servers": 8},
    "n20_M8": {"deadline_slack": 10.0, "dag_num_tasks": 20, "dag_ratio": 10.0, "num_servers": 8},
}
GRID_STREAM_OFFSET = 970_031
GRID_BALANCED_STREAM_OFFSET = 980_031


def enabled(args_or_world) -> bool:
    if args_or_world is None:
        return False
    return bool(
        getattr(args_or_world, "train_scenario_mix", False)
        or getattr(args_or_world, "_train_scenario_mix", False)
    )


def _rng(world, args) -> Any:
    import numpy as np

    seed = int(getattr(args, "seed", getattr(world, "_scenario_seed", 1)) or 1)
    ep = int(getattr(world, "_train_mix_episode_idx", 0))
    return np.random.RandomState(seed + MIX_STREAM_OFFSET + ep * 9973)


def grid_enabled(args_or_world) -> bool:
    if args_or_world is None:
        return False
    return bool(
        getattr(args_or_world, "train_grid_mix", False)
        or getattr(args_or_world, "_train_grid_mix", False)
    )


def _apply_grid_on_reset(world, args) -> Optional[str]:
    """Sample and apply one of the four (DAG size, edge count) grid cells."""
    world._train_grid_mix = True
    if not hasattr(world, "_train_mix_episode_idx"):
        world._train_mix_episode_idx = 0
    else:
        world._train_mix_episode_idx = int(world._train_mix_episode_idx) + 1

    ep = int(world._train_mix_episode_idx)
    balanced = bool(getattr(args, "train_grid_balanced", False)) and ep > 0
    if balanced:
        import numpy as np
        seed = int(getattr(args, "seed", getattr(world, "_scenario_seed", 1)) or 1)
        block, position = divmod(ep - 1, len(GRID_LABELS))
        order = np.random.RandomState(
            seed + GRID_BALANCED_STREAM_OFFSET + block * 9973
        ).permutation(len(GRID_LABELS))
        label = GRID_LABELS[int(order[position])]
        u = None
    else:
        import numpy as np
        seed = int(getattr(args, "seed", getattr(world, "_scenario_seed", 1)) or 1)
        rng = np.random.RandomState(seed + GRID_STREAM_OFFSET + ep * 9973)
        u = float(rng.random())
        label = GRID_LABELS[min(int(u * len(GRID_LABELS)), len(GRID_LABELS) - 1)]

    cell = GRID_CELLS[label]
    slack = float(cell["deadline_slack"])
    ntasks = int(cell["dag_num_tasks"])
    ratio = float(cell["dag_ratio"])
    num_servers = int(cell["num_servers"])

    max_servers = int(getattr(args, "max_servers", 0) or getattr(world, "_max_servers", 0) or 0)
    if max_servers < num_servers:
        raise RuntimeError(
            "train_grid_mix cell %s needs --max_servers >= %d (got %d); refusing an "
            "unpadded policy that would silently change the action layout" %
            (label, num_servers, max_servers)
        )

    world._dag_num_tasks = ntasks
    world._dag_ratio = ratio
    gen = getattr(world, "_dag_generator", None)
    if gen is not None:
        gen.deadline_slack = slack
    if args is not None:
        try:
            args.deadline_slack = slack
            args.dag_num_tasks = ntasks
            args.dag_ratio = ratio
        except Exception:
            pass
    if int(getattr(world, "num_servers", 0)) != num_servers:
        from onpolicy.envs.my.grid_interface import rebuild_servers
        rebuild_servers(world, num_servers)

    row = {
        "episode_idx": int(world._train_mix_episode_idx),
        "label": label,
        "deadline_slack": slack,
        "dag_num_tasks": ntasks,
        "dag_ratio": ratio,
        "num_servers": num_servers,
        "u": u,
    }
    log = getattr(world, "_train_scenario_mix_log", None)
    if log is None:
        world._train_scenario_mix_log = []
        log = world._train_scenario_mix_log
    log.append(row)
    world._train_grid_label = label
    world._train_scenario_mix_label = label

    mix_path = os.environ.get("HDAS_TRAIN_GRID_LOG", "").strip()
    if mix_path:
        try:
            with open(mix_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass
    return label


def apply_on_reset(world, args) -> Optional[str]:
    """Sample and apply mix params. No-op if disabled. Returns label or None."""
    if grid_enabled(args) or grid_enabled(world):
        return _apply_grid_on_reset(world, args)
    if not enabled(args) and not enabled(world):
        return None
    world._train_scenario_mix = True
    if not hasattr(world, "_train_mix_episode_idx"):
        world._train_mix_episode_idx = 0
    else:
        world._train_mix_episode_idx = int(world._train_mix_episode_idx) + 1

    ep = int(world._train_mix_episode_idx)
    if bool(getattr(args, "train_scenario_balanced", False)) and ep > 0:
        import numpy as np
        # make_world performs reset 0 before network initialization. The first
        # sampled training episode starts at warmup reset 1; only these episodes
        # consume the balanced sequence. A private generator leaves global task,
        # channel and policy RNG states untouched.
        seed = int(getattr(args, "seed", getattr(world, "_scenario_seed", 1)) or 1)
        block, position = divmod(ep - 1, len(MIX_LABELS))
        order = np.random.RandomState(seed + BALANCED_STREAM_OFFSET + block * 9973).permutation(len(MIX_LABELS))
        label = MIX_LABELS[int(order[position])]
        u = None
    else:
        rng = _rng(world, args)
        u = float(rng.random())
        cum = 0.0
        label = MIX_LABELS[-1]
        for lab, p in zip(MIX_LABELS, MIX_PROBS):
            cum += float(p)
            if u <= cum:
                label = lab
                break
    params = MIX_PARAMS[label]
    slack = float(params["deadline_slack"])
    ntasks = int(params["dag_num_tasks"])
    ratio = float(params["dag_ratio"])

    world._dag_num_tasks = ntasks
    world._dag_ratio = ratio
    gen = getattr(world, "_dag_generator", None)
    if gen is not None:
        gen.deadline_slack = slack

    if args is not None:
        try:
            args.deadline_slack = slack
            args.dag_num_tasks = ntasks
            args.dag_ratio = ratio
        except Exception:
            pass

    row = {
        "episode_idx": int(world._train_mix_episode_idx),
        "label": label,
        "deadline_slack": slack,
        "dag_num_tasks": ntasks,
        "dag_ratio": ratio,
        "u": u,
    }
    log = getattr(world, "_train_scenario_mix_log", None)
    if log is None:
        world._train_scenario_mix_log = []
        log = world._train_scenario_mix_log
    log.append(row)
    world._train_scenario_mix_label = label

    mix_path = os.environ.get("HDAS_TRAIN_MIX_LOG", "").strip()
    if mix_path:
        try:
            with open(mix_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass
    return label

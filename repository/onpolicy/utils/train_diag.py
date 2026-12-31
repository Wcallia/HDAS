# -*- coding: utf-8 -*-
"""Optional training diagnostics (HDAS_TRAIN_DIAG=1). Read-only w.r.t. RNG/training semantics.

Enable with env HDAS_TRAIN_DIAG=1. Optional HDAS_TRAIN_DIAG_DIR overrides output directory
(default: <run_dir>/train_diag). All writes are append-only JSONL; no seeding, no torch
RNG draws, no in-place mutation of tensors used for learning.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def enabled() -> bool:
    return os.environ.get("HDAS_TRAIN_DIAG", "") == "1"


def diag_dir(run_dir) -> Optional[Path]:
    if not enabled():
        return None
    override = os.environ.get("HDAS_TRAIN_DIAG_DIR", "").strip()
    d = Path(override) if override else Path(str(run_dir)) / "train_diag"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _append(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def log_step_actions(
    run_dir,
    *,
    total_slots: int,
    actions,
    decision_masks=None,
    n_actions: int = 6,
) -> None:
    """Histogram actions among true-decision agents only (decision_mask==1 if provided).

    `actions` expected shape [n_agents] or [n_threads, n_agents, ...] — we ravel per-agent ints.
    Does not consume RNG.
    """
    d = diag_dir(run_dir)
    if d is None:
        return
    import numpy as np

    act = np.asarray(actions).reshape(-1)
    if decision_masks is not None:
        dm = np.asarray(decision_masks).reshape(-1)
        if dm.shape[0] == act.shape[0]:
            act = act[dm > 0.5]
        else:
            # mismatch: still log all but mark
            pass
    counts = {str(i): 0 for i in range(n_actions)}
    for a in act.tolist():
        key = str(int(a))
        if key in counts:
            counts[key] += 1
        else:
            counts[key] = counts.get(key, 0) + 1
    row = {
        "total_slots": int(total_slots),
        "n_decision_actions": int(act.shape[0]),
        "action_counts": counts,
        "decision_masks_used": decision_masks is not None,
    }
    _append(d / "action_props_steps.jsonl", row)


def log_episode(
    run_dir,
    *,
    total_slots: int,
    team_R,
    N,
    success_count,
    episode_done,
    true_episodes: int,
) -> None:
    d = diag_dir(run_dir)
    if d is None:
        return
    N_f = float(N) if N not in (None, "None") else None
    suc = int(success_count) if success_count is not None else None
    wsr = (100.0 * suc / N_f) if (N_f and suc is not None and N_f > 0) else None
    row = {
        "total_slots": int(total_slots),
        "true_episodes": int(true_episodes),
        "team_R": float(team_R) if team_R is not None else None,
        "N": N_f,
        "success_count": suc,
        "WSR": wsr,
        "episode_done": bool(episode_done),
    }
    _append(d / "episode_metrics.jsonl", row)


def log_ppo_update(run_dir, *, update_idx: int, env_steps: int, agents_info, action_prop_chunk=None) -> None:
    """Mirror PPO diagnostics already in training.jsonl; optional chunk action props."""
    d = diag_dir(run_dir)
    if d is None:
        return
    row = {
        "update": int(update_idx),
        "env_steps": int(env_steps),
        "agents": agents_info,
    }
    if action_prop_chunk is not None:
        row["action_prop_chunk"] = action_prop_chunk
    # Extract common scalars mean over agents for convenience
    if agents_info:
        keys = [
            "approx_kl",
            "clip_fraction",
            "actor_grad_norm",
            "critic_grad_norm",
            "dist_entropy",
            "adv_mean",
            "adv_std",
            "adv_abs_mean",
        ]
        means = {}
        for k in keys:
            vals = [float(a[k]) for a in agents_info if isinstance(a, dict) and k in a and a[k] is not None]
            if vals:
                means[k + "_mean"] = sum(vals) / len(vals)
        row["means"] = means
    _append(d / "ppo_updates.jsonl", row)

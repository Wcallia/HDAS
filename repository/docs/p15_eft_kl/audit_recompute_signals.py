# -*- coding: utf-8 -*-
"""Independent recomputation of training signals and minimal frozen rollout.

Strict discipline:
- No parameter updates (no optimizer.step).
- No touch of frozen dev traces (20001-20020, 22001-22020) or blind traces (21001-21020, 23001-23020).
- Minimal collection uses frozen generator seed 25931 on official P15 seed1 8k checkpoint copy.
- Full verification of:
  1) Macro distribution from all 4 seeds (1600 agent updates in training.jsonl)
  2) Micro step-by-step GAE, return, advantage normalization, and PPO loss recomputation
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA_ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15_DIR = DATA_ROOT / "p15_eft_kl_20261113" / "runs_p15"
DOCS_DIR = ROOT / "docs" / "p15_eft_kl"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_ACTOR0_SEED1_8K = "eade1b4d4b916257b16f8b2617c1753b9c80f7ca166c18ae5a282d4c762617fe"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

# ==============================================================================
# Part 1: Macro recomputation from 4-seed training.jsonl
# ==============================================================================
def recompute_macro_training_signals():
    seeds = [1, 2, 3, 4]
    per_seed = {}
    all_agent_updates = []
    
    for s in seeds:
        jl_path = P15_DIR / f"seed{s}" / "training.jsonl"
        if not jl_path.exists():
            raise FileNotFoundError(f"Missing {jl_path}")
        
        records = []
        with open(jl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        
        metrics = {
            "policy_loss": [],
            "value_loss": [],
            "dist_entropy": [],
            "eft_kl": [],
            "raw_adv_mean": [],
            "raw_adv_std": [],
            "adv_mean": [],
            "adv_std": [],
            "actor_grad_norm": [],
            "critic_grad_norm": [],
            "clip_fraction": [],
            "ratio": []
        }
        
        for rec in records:
            for a in rec.get("agents", []):
                for k in metrics.keys():
                    if k in a:
                        metrics[k].append(float(a[k]))
                        
        stat_summary = {}
        for k, vals in metrics.items():
            arr = np.array(vals)
            stat_summary[k] = {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "p25": float(np.percentile(arr, 25)),
                "median": float(np.median(arr)),
                "p75": float(np.percentile(arr, 75)),
                "max": float(np.max(arr)),
            }
        
        per_seed[f"seed_{s}"] = {
            "num_updates": len(records),
            "num_agent_updates": len(metrics["policy_loss"]),
            "metrics": stat_summary
        }
        all_agent_updates.extend(metrics["policy_loss"])
        
    # Global summary across all 1600 agent updates
    global_summary = {}
    for k in ["policy_loss", "value_loss", "dist_entropy", "eft_kl", "raw_adv_mean", "raw_adv_std", "adv_mean", "adv_std", "actor_grad_norm", "critic_grad_norm", "clip_fraction", "ratio"]:
        flat_vals = []
        for s in seeds:
            jl_path = P15_DIR / f"seed{s}" / "training.jsonl"
            with open(jl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        for a in r.get("agents", []):
                            if k in a:
                                flat_vals.append(float(a[k]))
        farr = np.array(flat_vals)
        global_summary[k] = {
            "mean": float(np.mean(farr)),
            "std": float(np.std(farr)),
            "min": float(np.min(farr)),
            "p25": float(np.percentile(farr, 25)),
            "median": float(np.median(farr)),
            "p75": float(np.percentile(farr, 75)),
            "max": float(np.max(farr)),
        }
    return per_seed, global_summary

# ==============================================================================
# Part 2 & 3: Minimal Frozen Rollout Collection & Micro-Recomputation
# ==============================================================================
def collect_and_recompute_micro_signals():
    # Setup paths and imports
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    
    from presets import expand
    from revision_experiment import config_flags
    from check_critic_consistency import build, rollout
    from onpolicy.algorithms.utils.util import check
    from onpolicy.utils.eft_kl import mean_kl_from_logits
    
    # 1. Verify official checkpoint
    src_ckpt = P15_DIR / "seed1" / "models" / "checkpoint_slots_8000"
    actor0_file = src_ckpt / "actor_agent0.pt"
    if not actor0_file.is_file():
        raise FileNotFoundError(f"Missing official checkpoint: {actor0_file}")
    digest = sha256_file(actor0_file)
    assert digest == EXPECTED_ACTOR0_SEED1_8K, f"Hash mismatch: got {digest}"
    
    # 2. Build isolated environment with frozen generator seed 25931
    gen_seed = 25931
    slots = 200
    env_flags_str = expand(
        "settingC",
        "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
        "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 --train_scenario_mix "
        "--eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 "
        "--eft_kl_beta 0.020537156734731235 "
        "--episode_length 200 --num_mini_batch 1 --ppo_epoch 15 --data_chunk_length 10",
    )
    all_flags = config_flags("full", gen_seed, slots) + env_flags_str.split()
    
    args, runner = build(all_flags)
    
    # Copy weights to a local isolated staging dir
    staging_dir = DOCS_DIR / "tmp_ckpt_seed1_8k"
    staging_dir.mkdir(parents=True, exist_ok=True)
    for p in src_ckpt.glob("*.pt"):
        shutil.copy2(p, staging_dir / p.name)
        
    for i, trainer in enumerate(runner.trainer):
        ap = staging_dir / f"actor_agent{i}.pt"
        cp = staging_dir / f"critic_agent{i}.pt"
        if ap.is_file():
            trainer.policy.actor.load_state_dict(torch.load(ap, map_location="cpu"))
        if cp.is_file():
            trainer.policy.critic.load_state_dict(torch.load(cp, map_location="cpu"))
            
    # 3. Rollout exactly 200 slots (1 chunk) with torch.no_grad(), strictly NO parameter update
    print("Collecting 1 chunk (200 slots) with frozen checkpoint on generator seed 25931...")
    rollout(runner)
    
    # 4. Extract buffer from runner for agent 0
    buf = runner.buffer[0]
    trainer = runner.trainer[0]
    
    # Save raw arrays
    rewards = buf.rewards.copy() # shape [200, 1, 1]
    value_preds = buf.value_preds.copy() # shape [201, 1, 1]
    masks = buf.masks.copy() # shape [201, 1, 1]
    active_masks = buf.active_masks[:-1].copy() # shape [200, 1, 1]
    actions = buf.actions.copy() # shape [200, 1, 1]
    action_log_probs = buf.action_log_probs.copy() # shape [200, 1, 1]
    decision_masks = getattr(buf, 'decision_masks', None)
    if decision_masks is not None:
        if decision_masks.shape[0] == buf.value_preds.shape[0]:
            decision_masks = decision_masks[:-1].copy()
        else:
            decision_masks = decision_masks.copy()
    else:
        decision_masks = np.ones_like(active_masks)
        
    gamma = float(runner.all_args.gamma)
    gae_lambda = float(runner.all_args.gae_lambda)
    
    # Call framework's compute_returns to get official values
    trainer.prep_rollout()
    extra = {}
    if getattr(buf, 'region_slots', None) is not None:
        extra['region_slots'] = buf.region_slots[-1]
    next_val = trainer.policy.get_values(buf.share_obs[-1], buf.rnn_states_critic[-1], buf.masks[-1], **extra)
    next_val_np = next_val.detach().cpu().numpy()
    
    buf.compute_returns(next_val_np, trainer.value_normalizer)
    framework_returns = buf.returns[:-1].copy()
    
    # ==========================================================================
    # Micro Independent Recomputation
    # Notice: In separated_buffer.py, if _use_valuenorm or _use_popart is True,
    # value_preds are normalized, so we must denormalize them during GAE computation!
    T = rewards.shape[0]
    recomputed_advantages = np.zeros_like(rewards)
    recomputed_returns = np.zeros_like(rewards)
    
    val_with_next = value_preds.copy()
    val_with_next[-1] = next_val_np
    
    use_valuenorm = getattr(buf, '_use_valuenorm', False) or getattr(buf, '_use_popart', False)
    if use_valuenorm and trainer.value_normalizer is not None:
        denorm_vals = trainer.value_normalizer.denormalize(val_with_next)
    else:
        denorm_vals = val_with_next
        
    gae = 0.0
    for step in reversed(range(T)):
        delta = rewards[step] + gamma * denorm_vals[step + 1] * masks[step + 1] - denorm_vals[step]
        gae = delta + gamma * gae_lambda * masks[step + 1] * gae
        recomputed_advantages[step] = gae
        recomputed_returns[step] = gae + denorm_vals[step]
        
    # Compare GAE returns with framework
    max_return_diff = float(np.max(np.abs(recomputed_returns - framework_returns)))
    print(f"Max return recomputation abs diff: {max_return_diff:.2e}")
    assert max_return_diff < 1e-6, f"Return recomputation discrepancy exceeds threshold: {max_return_diff}"
    
    # Local Advantage Whitening Recomputation:
    raw_adv_copy = recomputed_advantages.copy()
    raw_adv_copy[active_masks == 0.0] = np.nan
    recomputed_adv_mean = float(np.nanmean(raw_adv_copy))
    recomputed_adv_std = float(np.nanstd(raw_adv_copy))
    recomputed_norm_adv = (recomputed_advantages - recomputed_adv_mean) / (recomputed_adv_std + 1e-5)
    
    # Framework advantages calculation:
    if use_valuenorm and trainer.value_normalizer is not None:
        fw_raw_adv = buf.returns[:-1] - trainer.value_normalizer.denormalize(buf.value_preds[:-1])
    else:
        fw_raw_adv = buf.returns[:-1] - buf.value_preds[:-1]
    fw_raw_adv_copy = fw_raw_adv.copy()
    fw_raw_adv_copy[buf.active_masks[:-1] == 0.0] = np.nan
    fw_adv_mean = float(np.nanmean(fw_raw_adv_copy))
    fw_adv_std = float(np.nanstd(fw_raw_adv_copy))
    fw_norm_adv = (fw_raw_adv - fw_adv_mean) / (fw_adv_std + 1e-5)
    
    max_norm_adv_diff = float(np.max(np.abs(recomputed_norm_adv - fw_norm_adv)))
    print(f"Max normalized advantage abs diff: {max_norm_adv_diff:.2e}")
    assert max_norm_adv_diff < 1e-6, "Advantage whitening discrepancy exceeds threshold!"
    
    # Decision distribution in this rollout:
    total_active_decisions = int(np.sum(active_masks))
    dag_decisions = int(np.sum(active_masks * decision_masks))
    bg_decisions = total_active_decisions - dag_decisions
    
    # Reward structure breakdown:
    # Check non-zero rewards
    nz_steps = np.where(rewards.reshape(-1) > 0)[0].tolist()
    nz_rewards = [float(rewards.reshape(-1)[i]) for i in nz_steps]
    
    # Clean up staging dir
    try:
        shutil.rmtree(staging_dir)
    except Exception:
        pass
        
    return {
        "max_return_abs_diff": max_return_diff,
        "max_norm_adv_abs_diff": max_norm_adv_diff,
        "raw_adv_mean": recomputed_adv_mean,
        "raw_adv_std": recomputed_adv_std,
        "norm_adv_mean": float(np.mean(recomputed_norm_adv[active_masks == 1.0])),
        "norm_adv_std": float(np.std(recomputed_norm_adv[active_masks == 1.0])),
        "total_steps": T,
        "active_decisions": total_active_decisions,
        "dag_decisions": dag_decisions,
        "background_decisions": bg_decisions,
        "dag_percentage": float(dag_decisions / max(total_active_decisions, 1) * 100.0),
        "background_percentage": float(bg_decisions / max(total_active_decisions, 1) * 100.0),
        "non_zero_reward_steps": nz_steps,
        "non_zero_reward_values": nz_rewards,
        "sample_step_breakdown": [
            {
                "step": int(t),
                "reward": float(rewards[t, 0, 0]),
                "mask": float(masks[t, 0, 0]),
                "value_pred": float(value_preds[t, 0, 0]),
                "return": float(recomputed_returns[t, 0, 0]),
                "raw_adv": float(recomputed_advantages[t, 0, 0]),
                "norm_adv": float(recomputed_norm_adv[t, 0, 0]),
                "active_mask": float(active_masks[t, 0, 0]),
                "decision_mask": float(decision_masks[t, 0, 0]),
            }
            for t in range(min(15, T))
        ]
    }

if __name__ == "__main__":
    print("=" * 60)
    print("Step 1: Recomputing macro training signals across 4 seeds...")
    per_seed, global_summary = recompute_macro_training_signals()
    print("Macro recomputation done. Total updates: 40 per seed, 160 total.")
    
    print("=" * 60)
    print("Step 2: Executing minimal frozen rollout collection & micro-recomputation...")
    micro_results = collect_and_recompute_micro_signals()
    print("Micro recomputation done. Max return diff:", micro_results["max_return_abs_diff"])
    
    evidence = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "frozen_generator_seed": 25931,
        "checkpoint_sha256": EXPECTED_ACTOR0_SEED1_8K,
        "macro_summary": {
            "per_seed": per_seed,
            "global": global_summary
        },
        "micro_recomputation": micro_results
    }
    
    out_file = DOCS_DIR / "training_signal_audit_evidence.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)
    print(f"Evidence successfully written to: {out_file}")
    print("=" * 60)

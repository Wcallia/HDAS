# -*- coding: utf-8 -*-
"""Audit training signals from existing P15 runs and grad diagnosis minibatches."""
import json
import os
import sys
from pathlib import Path
import numpy as np

def audit_p15_training_logs(runs_dir: Path):
    seeds = [1, 2, 3, 4]
    summary = {}
    
    for seed in seeds:
        jl_path = runs_dir / f"seed{seed}" / "training.jsonl"
        if not jl_path.exists():
            print(f"Missing {jl_path}")
            continue
        
        records = []
        with open(jl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        
        # Aggregate across 40 updates
        pol_loss_all = []
        val_loss_all = []
        kl_all = []
        raw_adv_mean_all = []
        raw_adv_std_all = []
        adv_mean_all = []
        adv_std_all = []
        actor_grad_all = []
        critic_grad_all = []
        
        for rec in records:
            agents = rec.get("agents", [])
            for a in agents:
                pol_loss_all.append(a.get("policy_loss", 0.0))
                val_loss_all.append(a.get("value_loss", 0.0))
                kl_all.append(a.get("eft_kl", 0.0))
                raw_adv_mean_all.append(a.get("raw_adv_mean", 0.0))
                raw_adv_std_all.append(a.get("raw_adv_std", 0.0))
                adv_mean_all.append(a.get("adv_mean", 0.0))
                adv_std_all.append(a.get("adv_std", 1.0))
                actor_grad_all.append(a.get("actor_grad_norm", 0.0))
                critic_grad_all.append(a.get("critic_grad_norm", 0.0))
                
        summary[f"seed{seed}"] = {
            "n_updates": len(records),
            "n_agent_updates": len(pol_loss_all),
            "policy_loss_mean": float(np.mean(pol_loss_all)),
            "policy_loss_std": float(np.std(pol_loss_all)),
            "policy_loss_min": float(np.min(pol_loss_all)),
            "policy_loss_max": float(np.max(pol_loss_all)),
            "value_loss_mean": float(np.mean(val_loss_all)),
            "eft_kl_mean": float(np.mean(kl_all)),
            "eft_kl_max": float(np.max(kl_all)),
            "raw_adv_mean_mean": float(np.mean(raw_adv_mean_all)),
            "raw_adv_mean_min": float(np.min(raw_adv_mean_all)),
            "raw_adv_mean_max": float(np.max(raw_adv_mean_all)),
            "raw_adv_std_mean": float(np.mean(raw_adv_std_all)),
            "adv_mean_mean": float(np.mean(adv_mean_all)),
            "adv_std_mean": float(np.mean(adv_std_all)),
            "actor_grad_norm_mean": float(np.mean(actor_grad_all)),
            "critic_grad_norm_mean": float(np.mean(critic_grad_all)),
        }
    return summary

def audit_minibatch_decisions(minibatch_json: Path):
    if not minibatch_json.exists():
        return {}
    with open(minibatch_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    total_samples = 0
    total_dag = 0
    total_bg = 0
    
    per_seed = {}
    for item in data:
        s = item.get("p15_seed")
        if s not in per_seed:
            per_seed[s] = {"total": 0, "dag": 0, "bg": 0}
        
        ds = item.get("dag_split", {})
        real = ds.get("real_mask_sum", 0.0)
        bg = ds.get("background_mask_sum", 0.0)
        tot = real + bg
        
        per_seed[s]["total"] += tot
        per_seed[s]["dag"] += real
        per_seed[s]["bg"] += bg
        
        total_samples += tot
        total_dag += real
        total_bg += bg
        
    res = {
        "overall": {
            "total_decisions": total_samples,
            "dag_tasks": total_dag,
            "dag_ratio": total_dag / max(total_samples, 1),
            "background_tasks": total_bg,
            "background_ratio": total_bg / max(total_samples, 1),
        },
        "per_seed": {
            s: {
                "total": v["total"],
                "dag": v["dag"],
                "dag_pct": v["dag"] / max(v["total"], 1) * 100.0,
                "bg": v["bg"],
                "bg_pct": v["bg"] / max(v["total"], 1) * 100.0,
            }
            for s, v in per_seed.items()
        }
    }
    return res

def audit_scenario_distribution(seeds=[1, 2, 3, 4], n_episodes=32):
    # Simulate train_scenario_mix RNG stream
    MIX_LABELS = ("C0", "slack3", "ratio20", "stress")
    MIX_PROBS = (0.25, 0.25, 0.25, 0.25)
    MIX_STREAM_OFFSET = 770_031
    
    dist = {}
    for seed in seeds:
        counts = {lab: 0 for lab in MIX_LABELS}
        for ep in range(n_episodes):
            rng = np.random.RandomState(seed + MIX_STREAM_OFFSET + ep * 9973)
            u = float(rng.random())
            cum = 0.0
            chosen = MIX_LABELS[-1]
            for lab, p in zip(MIX_LABELS, MIX_PROBS):
                cum += float(p)
                if u <= cum:
                    chosen = lab
                    break
            counts[chosen] += 1
        dist[f"seed{seed}"] = {
            "counts": counts,
            "pct": {k: v / n_episodes * 100.0 for k, v in counts.items()}
        }
    return dist

if __name__ == "__main__":
    runs_dir = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p15_eft_kl_20261113\runs_p15")
    mb_json = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p15_p14_paired_20261116\grad_diagnosis\selected_minibatches.json")
    
    train_summary = audit_p15_training_logs(runs_dir)
    decision_summary = audit_minibatch_decisions(mb_json)
    scenario_dist = audit_scenario_distribution()
    
    out = {
        "train_summary": train_summary,
        "decision_summary": decision_summary,
        "scenario_dist": scenario_dist
    }
    
    out_path = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p15_eft_kl\training_signal_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Audit written to:", out_path)

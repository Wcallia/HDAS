# -*- coding: utf-8 -*-
"""Export the effective C0 environment configuration from a live args Namespace.

Separates env parameters (C0) from training-protocol fields (steps, optim).
Does not invent values: only reads attributes present on args / known preset expansion.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


C0_ENV_KEYS = [
    "cloud_freq",
    "cloud_max_concurrency",
    "cloud_backhaul_mbps",
    "deadline_slack",
    "fix_edge_queue",
    "assign_before_decision",
    "cdc_count_cloud_transfer",
    "cloud_requires_edge_uplink",
    "fix_cloud_load_obs",
    "dag_ratio",
    "dag_type",
    "dag_num_tasks",
    "episode_length",
    "num_agents",
    "slot_time",
    "workflow_trace_dir",
]

TRAINING_PROTOCOL_KEYS = [
    "num_env_steps",
    "seed",
    "lr",
    "ppo_epoch",
    "num_mini_batch",
]


def _get(args, key, default=None):
    return getattr(args, key, default)


def export_effective_config(args, out_path, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    env = {k: _get(args, k) for k in C0_ENV_KEYS}
    # reference_frequency is a DAGGenerator constructor default, not always on args
    env["reference_frequency_Hz_code_default"] = 10.0e9  # dag_generator.py default; not CLI-exposed
    env["reference_frequency_note"] = (
        "DAGGenerator default reference_frequency=10e9 Hz (10 GHz). "
        "Paper claims f_ref=20 GHz. Not overridden by settingC preset."
    )
    # WSR definition (code path)
    env["WSR_definition"] = (
        "100 * sum(success) / len(all_admitted_workflows); "
        "unfinished (not completed and not failed) count as not-success in the denominator "
        "(revision_experiment.py summary)."
    )
    # Faults
    env["fault_schedule_default"] = "empty / unset unless explicitly injected; settingC preset does not enable faults"
    train = {k: _get(args, k) for k in TRAINING_PROTOCOL_KEYS}
    # Duplicate concurrency note: argparse last-wins
    payload = {
        "schema": "c0_effective_config_v1",
        "env": env,
        "training_protocol": train,
        "units": {
            "cloud_freq": "GHz (code flag --cloud_freq; NOT Mbps)",
            "cloud_backhaul_mbps": "Mbps (code flag --cloud_backhaul_mbps)",
            "deadline_slack": "dimensionless rho_D multiplier on critical-path time",
            "reference_frequency": "Hz in DAGGenerator",
        },
        "paper_vs_code_notes": {
            "cloud_freq": "paper table: Cloud 50 GHz; code settingC: --cloud_freq 20 (GHz)",
            "cloud_backhaul": "paper table: Edge-Cloud Backhaul (One Way) = 30 ms latency; "
                             "code settingC: --cloud_backhaul_mbps 50 (bandwidth Mbps). Different quantities.",
            "deadline_slack": "paper: rho_D=5; code settingC: --deadline_slack 10 (recalib commit 3e37b9a)",
            "f_ref": "paper: 20 GHz; code DAGGenerator default: 10e9 Hz",
            "training_steps": "paper: 8000 env steps; recalib/arch_v2 manifests: num_env_steps=24000 (training protocol, not C0 env)",
        },
        "extra": extra or {},
    }
    Path(out_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main():
    import argparse, sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from onpolicy.config import get_config
    from tools.presets import expand
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="settingC")
    ap.add_argument("--env_flags", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    flags = expand(a.preset, a.env_flags).split()
    parser = get_config()
    # Minimal required args for parse
    args = parser.parse_known_args(flags + ["--env_name", "MyEnv", "--scenario_name", "simple_spread",
                                            "--experiment_name", "c0_export", "--user_name", "c0",
                                            "--algorithm_name", "rmappo", "--seed", "1"])[0]
    # Apply duplicate concurrency last-wins already handled by argparse if both present in flags
    export_effective_config(args, a.out, extra={"preset": a.preset, "expanded_flags": flags})
    print("wrote", a.out)


if __name__ == "__main__":
    main()

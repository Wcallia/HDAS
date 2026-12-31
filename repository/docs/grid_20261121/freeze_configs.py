# -*- coding: utf-8 -*-
"""Freeze the exploratory 2x2 (DAG size x edge-server count) configuration matrix.

Run this ONCE, before any training/evaluation of the grid round.  It reads the
currently effective C0 protocol artefacts, derives the four cell configs from
the frozen P15 H-DAS training flags, and writes configs + SHA-256 manifest.

No training result is read here; choices are a priori (see PARAMETER_CHOICES.md).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
TZ = timezone(timedelta(hours=8))

TRAIN_SEEDS = (1, 2, 3, 4)
TRAIN_STEPS_TOTAL = 32000          # 4 cells x 8000 slots per cell
PER_CELL_STEPS = TRAIN_STEPS_TOTAL // 4
MAX_SERVERS = 8
VAL_SEED_START, VAL_SEED_END = 28001, 28040
VAL_N = VAL_SEED_END - VAL_SEED_START + 1

CELLS = {
    "n8_M4":  {"dag_num_tasks": 8,  "num_servers": 4},
    "n20_M4": {"dag_num_tasks": 20, "num_servers": 4},
    "n8_M8":  {"dag_num_tasks": 8,  "num_servers": 8},
    "n20_M8": {"dag_num_tasks": 20, "num_servers": 8},
}
C0_SLACK = 10.0
C0_RATIO = 10.0


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def derive_training_flags(base_flags: list[str]) -> list[str]:
    """P15 frozen A-arm flags -> unified grid flags (no scenario mix, padded M)."""
    out: list[str] = []
    i = 0
    while i < len(base_flags):
        tok = base_flags[i]
        if tok == "--num_env_steps":
            out += [tok, str(TRAIN_STEPS_TOTAL)]
            i += 2
            continue
        if tok == "--num_servers":
            out += [tok, str(MAX_SERVERS)]
            i += 2
            continue
        if tok == "--train_scenario_mix":
            i += 1
            continue
        out.append(tok)
        # copy value if this token takes one
        if i + 1 < len(base_flags) and not base_flags[i + 1].startswith("--"):
            out.append(base_flags[i + 1])
            i += 2
            continue
        i += 1
    if "--max_servers" not in out:
        out += ["--max_servers", str(MAX_SERVERS)]
    for flag in ("--train_grid_mix", "--train_grid_balanced"):
        if flag not in out:
            out.append(flag)
    # the value must directly follow the flag
    idx = out.index("--max_servers")
    if out[idx + 1] != str(MAX_SERVERS):
        out.insert(idx + 1, str(MAX_SERVERS))
    return out


def per_seed_flags(flags: list[str], seed: int) -> list[str]:
    out = list(flags)
    idx = out.index("--seed")
    out[idx + 1] = str(seed)
    return out


def main() -> None:
    frozen_c0_path = DATA / "fairness_protocol/c0_freeze/C0_effective_config_frozen.json"
    p16_cfg_path = DATA / "p16_balanced_20261117/eval/A_s1_C0/evaluation/effective_config.json"
    p16_manifest_path = DATA / "p16_balanced_20261117/train/A_s1/manifest.json"
    p15_manifest_path = DATA / "p15_eft_kl_20261113/runs_p15/seed1/manifest.json"

    frozen_c0 = load(frozen_c0_path)
    p16_cfg = load(p16_cfg_path)
    p16_manifest = load(p16_manifest_path)
    p15_manifest = load(p15_manifest_path)

    base_flags = list(p15_manifest["flags"])
    training_flags = derive_training_flags(base_flags)
    assert "--train_grid_mix" in training_flags
    assert "--max_servers" in training_flags
    assert "--train_scenario_mix" not in training_flags

    created = datetime.now(TZ).isoformat(timespec="seconds")
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))

    c0_actual = {
        "schema": "c0_actual_effective_v1",
        "created": created,
        "timezone": "Asia/Shanghai (UTC+8)",
        "provenance": {
            "frozen_env_config": str(frozen_c0_path.relative_to(ROOT.parents[1])),
            "frozen_env_config_sha256": sha(frozen_c0_path),
            "p16_eval_effective_config": str(p16_cfg_path.relative_to(ROOT.parents[1])),
            "p16_eval_effective_config_sha256": sha(p16_cfg_path),
            "p16_train_manifest_A_s1": str(p16_manifest_path.relative_to(ROOT.parents[1])),
            "p16_train_manifest_A_s1_sha256": sha(p16_manifest_path),
            "p15_train_manifest_seed1": str(p15_manifest_path.relative_to(ROOT.parents[1])),
            "p15_train_manifest_seed1_sha256": sha(p15_manifest_path),
        },
        "code": {"repo": "code/c0_r1_p0_20261103", "commit": commit,
                 "branch": git("branch", "--show-current"), "dirty": dirty},
        "env": {
            "preset": "settingC",
            "cloud_freq_GHz": frozen_c0["env"]["cloud_freq_GHz"],
            "cloud_max_concurrency": 2,
            "cloud_backhaul_mbps": 50.0,
            "cloud_latency_s_one_way": 0.03,
            "deadline_slack": frozen_c0["env"]["deadline_slack"],
            "dag_ratio": p16_cfg["env"]["dag_ratio"],
            "dag_type": "general",
            "dag_num_tasks": p16_cfg["env"]["dag_num_tasks"],
            "num_servers": 4,
            "num_clouds": 1,
            "num_agents": p16_cfg["env"]["num_agents"],
            "episode_length": 200,
            "reference_frequency_Hz": frozen_c0["env"]["reference_frequency_Hz"],
            "fix_edge_queue": True,
            "assign_before_decision": True,
            "cdc_count_cloud_transfer": True,
            "cloud_requires_edge_uplink": True,
            "fix_cloud_load_obs": True,
            "failures": "off",
        },
        "training_protocol_current": {
            "num_env_steps": p16_manifest["steps"],
            "train_scenario_mix": True,
            "train_scenario_balanced": False,
            "method": "H-DAS P14 (fixed EFT prior + KL) on C0/slack3/ratio20/stress mix",
        },
        "evaluation_protocol_current": {
            "action_selection": "deterministic_argmax",
            "wsr": "100 * sum(success) / len(admitted); unfinished and failed count as not-success",
            "ams": "mean makespan over completed workflows",
            "cdc": "mean placement-based KB over completed workflows",
            "eval_window": "arrivals stop after slot 200; drain until all admitted deadlines expire (cap 2000)",
        },
        "notes": [
            "C0 env values are unchanged from the frozen fairness protocol and the p16 C0 evaluation.",
            "num_servers/num_clouds are recorded from the p16 A_s1 training manifest "
            "(num_servers=4, num_clouds=1); the p16 effective_config export omits them.",
            "Cloud max concurrency is effectively 2 (CLI passes 4 then 2; the later value wins).",
        ],
    }
    out_dir = HERE
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)
    (out_dir / "C0_ACTUAL_EFFECTIVE_20261121.json").write_text(
        json.dumps(c0_actual, indent=2, ensure_ascii=False), encoding="utf-8")

    matrix = {
        "schema": "grid_config_matrix_v1",
        "created": created,
        "status": "EXPLORATORY_NOT_BLIND",
        "design": "2 DAG sizes x 2 edge-server counts, all other parameters = C0",
        "dag_sizes": [8, 20],
        "edge_server_counts": [4, 8],
        "deadline_slack": C0_SLACK,
        "dag_ratio": C0_RATIO,
        "cells": {},
        "training": {
            "method": "same unified H-DAS policy (P14 EFT-KL) trained on all four cells",
            "seeds": list(TRAIN_SEEDS),
            "num_env_steps_total": TRAIN_STEPS_TOTAL,
            "num_env_steps_per_cell": PER_CELL_STEPS,
            "sampling": "balanced within every four consecutive training episodes",
            "max_servers": MAX_SERVERS,
            "stop_rule": "fixed budget only; no early stopping, no result-driven extension",
            "base_flags_source": str(p15_manifest_path.relative_to(ROOT.parents[1])),
            "base_flags_sha256": sha(p15_manifest_path),
            "flags": per_seed_flags(training_flags, TRAIN_SEEDS[0]),
        },
        "validation": {
            "trace_seed_start": VAL_SEED_START,
            "trace_seed_end": VAL_SEED_END,
            "n_inputs_per_cell": VAL_N,
            "traces": {
                "n8": "traces/n8/settingC_28001-28040",
                "n20": "traces/n20/settingC_28001-28040",
            },
            "separation": "training uses online generation only; validation uses frozen traces generated after freeze",
            "baselines": ["heft", "cloud_greedy"],
            "baseline_interface": "native (no padding) rule-based baselines on the same frozen traces",
        },
    }

    for cell_id, cell in CELLS.items():
        flags = per_seed_flags(training_flags, TRAIN_SEEDS[0])
        cfg = {
            "schema": "grid_cell_config_v1",
            "cell_id": cell_id,
            "created": created,
            "role": "C0_baseline_cell" if cell_id == "n8_M4" else "exploratory_cell",
            "env": {
                "preset": "settingC",
                "deadline_slack": C0_SLACK,
                "dag_ratio": C0_RATIO,
                "dag_type": "general",
                "dag_num_tasks": cell["dag_num_tasks"],
                "num_servers": cell["num_servers"],
                "num_clouds": 1,
                "num_agents": 10,
                "episode_length": 200,
                "cloud_freq_GHz": 20.0,
                "cloud_max_concurrency": 2,
                "cloud_backhaul_mbps": 50.0,
                "cloud_latency_s_one_way": 0.03,
                "reference_frequency_Hz": 1.0e10,
                "fix_edge_queue": True,
                "assign_before_decision": True,
                "cdc_count_cloud_transfer": True,
                "cloud_requires_edge_uplink": True,
                "fix_cloud_load_obs": True,
                "failures": "off",
            },
            "interface": {
                "max_servers": MAX_SERVERS,
                "obs_dim": 4 + MAX_SERVERS + 1 + 4,
                "action_dim": 1 + MAX_SERVERS + 1,
                "note": "padded edge slots are always masked; cloud action index is max_servers+1",
            },
            "training": {
                "seeds": list(TRAIN_SEEDS),
                "num_env_steps": TRAIN_STEPS_TOTAL,
                "per_cell_slots": PER_CELL_STEPS,
                "flags": flags,
                "checkpoint": "final save at num_env_steps (models/)",
            },
            "evaluation": {
                "trace_dir": matrix["validation"]["traces"]["n8" if cell["dag_num_tasks"] == 8 else "n20"],
                "eval_seed_base": VAL_SEED_START,
                "eval_episodes": VAL_N,
                "flags_override": {
                    "num_servers": cell["num_servers"],
                    "max_servers": MAX_SERVERS,
                    "remove": ["--train_grid_mix", "--train_grid_balanced", "--train_scenario_mix"],
                    "add_trace": True,
                },
            },
        }
        matrix["cells"][cell_id] = cfg
        (out_dir / "configs" / f"{cell_id}.json").write_text(
            json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    (out_dir / "CONFIG_MATRIX.json").write_text(
        json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")

    # hashes: configs, matrix, code files touched by the interface
    files = [out_dir / "CONFIG_MATRIX.json", out_dir / "C0_ACTUAL_EFFECTIVE_20261121.json"]
    files += sorted((out_dir / "configs").glob("*.json"))
    files += [ROOT / "onpolicy/envs/my/grid_interface.py",
              ROOT / "onpolicy/envs/my/environment.py",
              ROOT / "onpolicy/envs/my/train_scenario_mix.py",
              ROOT / "onpolicy/envs/my/scenarios/simple_spread.py",
              ROOT / "onpolicy/config.py",
              ROOT / "onpolicy/utils/actor_context.py",
              ROOT / "onpolicy/algorithms/r_mappo/algorithm/r_actor_critic.py",
              ROOT / "tools/revision_experiment.py",
              ROOT / "tools/generate_workflow_traces.py"]
    lines = [f"{sha(p)}  {p.relative_to(ROOT)}" for p in files]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"configs": len(matrix["cells"]), "commit": commit,
                      "sha256sums": len(lines)}, ensure_ascii=False))
    print("FREEZE_OK")


if __name__ == "__main__":
    main()


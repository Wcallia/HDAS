# -*- coding: utf-8 -*-
"""Train one unified H-DAS policy on the frozen 2x2 grid (one independent seed).

Usage:
  D:\\python\\python.exe docs/grid_20261121/run_train.py <seed> <output_dir>

Reads the frozen CONFIG_MATRIX.json (never modifies it) and appends the frozen
env flags to revision_experiment's canonical prefix.  Effective flags are
asserted before training starts; the run aborts if they differ from the freeze.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"),
                str(ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages")]
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

torch.set_num_threads(1)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

import revision_experiment as revision


def main() -> None:
    seed = int(sys.argv[1])
    out = Path(sys.argv[2])
    if out.exists():
        raise SystemExit("refusing to overwrite existing run dir: %s" % out)
    matrix = json.loads((HERE / "CONFIG_MATRIX.json").read_text(encoding="utf-8"))
    frozen = list(matrix["training"]["flags"])
    frozen[frozen.index("--seed") + 1] = str(seed)
    steps = int(matrix["training"]["num_env_steps_total"])

    prefix = revision.config_flags("full", seed, steps)
    # The frozen flag list starts with this canonical prefix except that it pins
    # --num_servers to the padded width; env_flags are everything after the prefix.
    head = frozen[:len(prefix)]
    tail = frozen[len(prefix):]
    assert head[head.index("--num_env_steps") + 1] == str(steps)
    assert head[head.index("--seed") + 1] == str(seed)
    assert "--max_servers" in tail and tail[tail.index("--max_servers") + 1] == "8"
    # config_flags pins --num_servers 4; re-append the padded edge count so the
    # later value wins (same convention as the historical duplicated flags).
    tail = tail + ["--num_servers", "8"]

    out.parent.mkdir(parents=True, exist_ok=True)
    os.environ["HDAS_TRAIN_GRID_LOG"] = str(out / "grid_mix.jsonl")
    os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"
    cli = SimpleNamespace(case="full", seed=seed, steps=steps, output=out,
                          device="cuda", env_flags=" ".join(tail))

    observed = {}
    original_build = revision.build

    def build_checked(argv, run_dir, device):
        args, runner = original_build(argv, run_dir=run_dir, device=device)
        observed.update({
            "flags": list(argv),
            "num_env_steps": int(args.num_env_steps),
            "num_servers": int(args.num_servers),
            "max_servers": int(args.max_servers),
            "train_grid_mix": bool(args.train_grid_mix),
            "train_grid_balanced": bool(args.train_grid_balanced),
            "train_scenario_mix": bool(getattr(args, "train_scenario_mix", False)),
            "deadline_slack": float(args.deadline_slack),
            "dag_ratio": float(args.dag_ratio),
            "action_dim": int(runner.envs.envs[0].action_space[0].n),
            "env_obs_dim": int(runner.envs.envs[0].observation_space[0].shape[0]),
        })
        assert observed["num_env_steps"] == steps, observed
        assert observed["num_servers"] == 8 and observed["max_servers"] == 8, observed
        assert observed["train_grid_mix"] and observed["train_grid_balanced"], observed
        assert not observed["train_scenario_mix"], observed
        assert observed["deadline_slack"] == 10.0 and observed["dag_ratio"] == 10.0, observed
        assert observed["env_obs_dim"] == 17 and observed["action_dim"] == 10, observed
        if os.environ.get("GRID_DRY_RUN") == "1":
            print("GRID_DRY_OK", json.dumps(observed), flush=True)
            raise SystemExit(0)
        return args, runner

    revision.build = build_checked
    revision.train(cli)
    payload = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    (out / "RUN_PROTOCOL.json").write_text(json.dumps({
        "run": "grid_unified_hdas_seed%d" % seed,
        "seed": seed,
        "steps": steps,
        "config_matrix_sha256": revision.sha(HERE / "CONFIG_MATRIX.json"),
        "frozen_flags": frozen,
        "env_flags": cli.env_flags,
        "observed_effective": observed,
        "manifest_flags": payload.get("flags"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("GRID_TRAIN_COMPLETE", seed, flush=True)


if __name__ == "__main__":
    main()

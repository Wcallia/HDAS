# -*- coding: utf-8 -*-
"""Dry verification of the frozen training flags (build only, no optimisation).

Asserts the frozen flag list parses to the intended configuration and that the
padded interface is active.  Writes evidence/frozen_flags_check.json.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"),
                str(ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages")]
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"

import numpy as np


def main() -> None:
    matrix = json.loads((HERE / "CONFIG_MATRIX.json").read_text(encoding="utf-8"))
    flags = matrix["training"]["flags"]
    from check_critic_consistency import build
    args, runner = build(flags, run_dir=Path(tempfile.mkdtemp(prefix="frozen_flags_")),
                         device="cpu")
    env = runner.envs.envs[0]
    row = {
        "num_env_steps": int(args.num_env_steps),
        "seed": int(args.seed),
        "num_servers_cli": int(args.num_servers),
        "max_servers": int(args.max_servers),
        "train_grid_mix": bool(args.train_grid_mix),
        "train_grid_balanced": bool(args.train_grid_balanced),
        "train_scenario_mix": bool(getattr(args, "train_scenario_mix", False)),
        "eft_fixed_prior": bool(args.eft_fixed_prior),
        "eft_kl_beta": float(args.eft_kl_beta),
        "deadline_slack": float(args.deadline_slack),
        "dag_ratio": float(args.dag_ratio),
        "obs_dim": int(np.asarray(env.observation_space[0].shape)[0]),
        "action_dim": int(env.action_space[0].n),
        "initial_cell": getattr(env.world, "_train_grid_label", None),
        "initial_servers": int(env.world.num_servers),
    }
    checks = {
        "steps_32000": row["num_env_steps"] == 32000,
        "max_servers_8": row["max_servers"] == 8,
        "grid_mix_on": row["train_grid_mix"] and row["train_grid_balanced"],
        "legacy_mix_off": not row["train_scenario_mix"],
        "obs_17": row["obs_dim"] == 17,
        "action_10": row["action_dim"] == 10,
        "c0_slack_ratio": row["deadline_slack"] == 10.0 and row["dag_ratio"] == 10.0,
        "cell_legal": row["initial_cell"] in ("n8_M4", "n20_M4", "n8_M8", "n20_M8"),
    }
    runner.envs.close()
    runner.writter.close()
    payload = {"pass_": all(checks.values()), "checks": checks, "observed": row}
    (HERE / "evidence").mkdir(exist_ok=True)
    (HERE / "evidence" / "frozen_flags_check.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print("FROZEN_FLAGS_OK" if payload["pass_"] else "FROZEN_FLAGS_FAIL")
    if not payload["pass_"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

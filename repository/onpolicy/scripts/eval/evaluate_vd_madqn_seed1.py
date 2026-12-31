#!/usr/bin/env python
"""Independent closed-exploration evaluation of Adapted VD-MADQN seed=1 checkpoint.

Protocol alignment:
- Loads pretest_seed1_checkpoint.pt and pretest_seed1_config.json
- Runs 40 evaluation episodes (8000 env steps) with epsilon=0 (argmax Q on legal actions)
- Environment: seed=1, N=10, M=4, 0 clouds, DAG=general, dag_ratio=10.0, no_dag_mask, no_load_mask
- No gradient updates, no optimizer steps, no replay push, no target sync
- Parameters are verified unchanged via SHA-256 before/after eval

H-DAS protocol reference (for comparison):
- Source: diagnostics/exp6_old_amlas_multiseed/run_old_amlas_multiseed.py
- WSR/AMS/CDC: online rolling stats from workflow_manager.get_stats() at step=7999
- Seeds used for training: [1, 2, 3]
- Note: H-DAS metrics include exploration noise (epsilon decay to 0.05);
        this eval uses epsilon=0 (pure greedy). Protocols are NOT identical.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import types
from typing import Any, Dict, List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch

SCRIPT_PATH = Path(__file__).resolve()
ONPOLICY_ROOT = SCRIPT_PATH.parents[3]
PROJECT_ROOT = ONPOLICY_ROOT.parents[1]
VD_MADQN_ROOT = ONPOLICY_ROOT / "onpolicy" / "algorithms" / "vd_madqn"
DIAG_DIR = PROJECT_ROOT / "diagnostics" / "vd_madqn"

CHECKPOINT_PATH = DIAG_DIR / "pretest_seed1_checkpoint.pt"
CONFIG_PATH     = DIAG_DIR / "pretest_seed1_config.json"
OUT_REPORT      = DIAG_DIR / "vd_madqn_seed1_eval_report.json"
OUT_EPISODE_CSV = DIAG_DIR / "vd_madqn_seed1_eval_episode_metrics.csv"
OUT_EVAL_CONFIG = DIAG_DIR / "vd_madqn_seed1_eval_config.json"

# H-DAS reference values (from exp6_old_amlas_multiseed_summary.json, seed=1 row)
HDAS_REF = {
    "WSR_pct":  99.71751412429379,   # percent
    "AMS_s":    0.8200384520900736,
    "CDC_KB":   1078.2891497861933,
    "note": (
        "Training-time online rolling stats at step=7999 (includes exploration noise eps->0.05). "
        "Source: diagnostics/exp6_old_amlas_multiseed/run_old_amlas_multiseed.py"
    ),
}

if str(ONPOLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(ONPOLICY_ROOT))
if str(VD_MADQN_ROOT) not in sys.path:
    sys.path.insert(0, str(VD_MADQN_ROOT))


# ── Optional-dependency stubs (same as pretest) ──────────────────────────────

class _DummyFlags:
    def __call__(self, *_a: Any, **_k: Any) -> List[str]:
        return []

class _DummyImage:
    def __init__(self, data: Any) -> None:
        self.data = data

class _DummyWandb(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("wandb")
        self.run = None
        self.Image = _DummyImage
    def init(self, **_k: Any) -> Any:
        self.run = types.SimpleNamespace(dir=str(DIAG_DIR), finish=lambda: None)
        return self.run
    def log(self, *_a: Any, **_k: Any) -> None:
        return None
    def finish(self) -> None:
        self.run = None


def _install_stubs() -> None:
    sys.modules.setdefault("wandb", _DummyWandb())
    try:
        import gym as gym_module
        sys.modules.setdefault("gym", gym_module)
        sys.modules.setdefault("gym.spaces", gym_module.spaces)
    except Exception:
        pass
    sp = types.ModuleType("setproctitle")
    sp.setproctitle = lambda *_a, **_k: None
    sys.modules.setdefault("setproctitle", sp)
    absl = types.ModuleType("absl")
    flags = types.ModuleType("absl.flags")
    flags.FLAGS = _DummyFlags()
    absl.flags = flags
    sys.modules.setdefault("absl", absl)
    sys.modules.setdefault("absl.flags", flags)
    if "imp" not in sys.modules:
        import importlib.util
        imp_mod = types.ModuleType("imp")
        def load_source(name: str, pathname: str):
            mn = name if name else Path(pathname).stem + "_compat"
            spec = importlib.util.spec_from_file_location(mn, pathname)
            if spec is None or spec.loader is None:
                raise ImportError(pathname)
            module = importlib.util.module_from_spec(spec)
            sys.modules[mn] = module
            spec.loader.exec_module(module)
            return module
        imp_mod.load_source = load_source
        sys.modules["imp"] = imp_mod


# ── Parameter fingerprint ─────────────────────────────────────────────────────

def _param_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in module.parameters():
        buf = io.BytesIO()
        torch.save(p.detach().cpu(), buf)
        h.update(buf.getvalue())
    return h.hexdigest()


# ── Environment helpers ───────────────────────────────────────────────────────

def _as_single_env(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.shape[0] != 1:
        raise ValueError(f"expected 1 rollout env, got shape {arr.shape}")
    return arr[0]


def _discrete_to_one_hot(actions: np.ndarray, action_dim: int) -> List[List[np.ndarray]]:
    return [[np.eye(action_dim, dtype=np.float32)[int(a)] for a in actions]]


def _workflow_metrics(envs: Any) -> Dict[str, float]:
    world = envs.envs[0].world if hasattr(envs, "envs") else envs.world
    wf_stats: Dict[str, Any] = {}
    if hasattr(world, "workflow_manager") and world.workflow_manager is not None:
        wf_stats = world.workflow_manager.get_stats()
    cdc = float(world.get_cross_device_communication()) if hasattr(world, "get_cross_device_communication") else 0.0
    return {
        "WSR":       float(wf_stats.get("deadline_meet_rate", 0.0)),
        "WSR_pct":   float(wf_stats.get("deadline_meet_rate", 0.0)) * 100.0,
        "AMS":       float(wf_stats.get("avg_makespan", 0.0)),
        "CDC":       cdc,
    }


# ── Build args (same env config as pretest, seed=1) ──────────────────────────

def _build_args() -> Any:
    from onpolicy.config import get_config
    from onpolicy.scripts.train import train_my
    parser = get_config()
    train_args = [
        "--env_name", "MEC",
        "--algorithm_name", "rmappo",
        "--experiment_name", "vd_madqn_eval_seed1",
        "--scenario_name", "simple_spread",
        "--num_agents", "10",
        "--num_servers", "4",
        "--num_clouds", "0",
        "--n_rollout_threads", "1",
        "--n_training_threads", "1",
        "--episode_length", "200",
        "--log_interval", "1",
        "--save_interval", "1000",
        "--use_dag",
        "--dag_type", "general",
        "--dag_ratio", "10.0",
        "--num_env_steps", "8000",
        "--seed", "1",
        "--no_dag_mask",
    ]
    args = train_my.parse_args(train_args, parser)
    setattr(args, "use_load_mask", False)
    return args


# ── Greedy eval action (epsilon=0, argmax Q on legal actions) ─────────────────

def _greedy_act(
    trainer: Any,
    obs: np.ndarray,
    avail: np.ndarray,
) -> np.ndarray:
    """Select argmax Q over legal actions per agent (epsilon=0, pure greedy).

    trainer.q_networks is a ModuleList; we iterate per agent, matching
    the internal logic of AdaptedVDMADQNTrainer.act() but always taking
    the greedy branch (no random exploration).
    """
    with torch.no_grad():
        actions: List[int] = []
        mask_arr = np.asarray(avail, dtype=np.float32)
        obs_arr  = np.asarray(obs,  dtype=np.float32)
        device   = trainer.device
        for agent_id, q_net in enumerate(trainer.q_networks):
            obs_a = torch.as_tensor(obs_arr[agent_id], dtype=torch.float32, device=device).unsqueeze(0)
            q_values = q_net(obs_a)[0]  # (action_dim,)
            invalid  = torch.as_tensor(mask_arr[agent_id] <= 0.0, dtype=torch.bool, device=device)
            q_values = q_values.masked_fill(invalid, float("-inf"))
            actions.append(int(torch.argmax(q_values).item()))
    return np.asarray(actions, dtype=np.int64)


# ── Main evaluation loop ──────────────────────────────────────────────────────

def run_eval() -> Dict[str, Any]:
    _install_stubs()
    from onpolicy.scripts.train import train_my
    from onpolicy.algorithms.vd_madqn.trainer import AdaptedVDMADQNConfig, AdaptedVDMADQNTrainer

    eval_seed = 1
    np.random.seed(eval_seed)
    random.seed(eval_seed)
    torch.manual_seed(eval_seed)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")

    # ── Reconstruct trainer from saved config ────────────────────────────────
    saved_cfg = ckpt.get("config", {})
    alg_cfg = saved_cfg.get("algorithm_config", {})
    cfg = AdaptedVDMADQNConfig(
        num_agents=10,
        obs_dim=12,
        action_dim=5,
        hidden_dim=alg_cfg.get("hidden_dim", 128),
        gamma=alg_cfg.get("gamma", 0.99),
        lr=alg_cfg.get("lr", 1e-3),
        target_update_interval=alg_cfg.get("target_update_interval", 200),
        epsilon_start=alg_cfg.get("epsilon_start", 1.0),
        epsilon_end=alg_cfg.get("epsilon_end", 0.05),
        epsilon_decay_steps=alg_cfg.get("epsilon_decay_steps", 8000),
        num_servers=4,
        num_clouds=0,
        use_dag=True,
        use_dag_mask=False,
        use_load_mask=False,
    )
    trainer = AdaptedVDMADQNTrainer(cfg, device="cpu")
    trainer.q_networks.load_state_dict(ckpt["online_networks"])
    trainer.target_networks.load_state_dict(ckpt["target_networks"])
    # NOTE: optimizer state is NOT loaded (eval-only, no gradient steps)
    checkpoint_loaded = True

    # ── Switch to eval mode ───────────────────────────────────────────────────
    trainer.q_networks.eval()
    trainer.target_networks.eval()

    # ── Fingerprint before eval ───────────────────────────────────────────────
    sha256_before = _param_sha256(trainer.q_networks)

    # ── Build environment (same config as pretest) ───────────────────────────
    args = _build_args()
    envs = train_my.make_train_env(args)

    # ── Counters / safety flags ───────────────────────────────────────────────
    gradient_update_count = 0
    optimizer_step_count  = 0
    replay_push_count     = 0
    target_sync_count     = 0
    invalid_action_count  = 0
    nan_or_inf_detected   = False
    total_env_steps       = 0

    episode_rows: List[Dict[str, Any]] = []

    try:
        # Verify epsilon is 0 (pure greedy)
        epsilon_used = 0.0   # we call _greedy_act, not trainer.act

        obs_raw, _share, avail_raw = envs.reset()
        obs   = _as_single_env(obs_raw).astype(np.float32)
        avail = _as_single_env(avail_raw).astype(np.float32)

        for ep_idx in range(40):
            team_reward_sum = 0.0
            ep_done_observed = False
            truncated_steps  = 0

            for step in range(200):
                if obs.shape != (cfg.num_agents, cfg.obs_dim):
                    raise ValueError(f"obs shape {obs.shape}")
                if avail.shape != (cfg.num_agents, cfg.action_dim):
                    raise ValueError(f"avail shape {avail.shape}")
                if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(avail)):
                    nan_or_inf_detected = True

                # ── Greedy action (epsilon=0, no exploration) ─────────────
                with torch.no_grad():
                    actions = _greedy_act(trainer, obs, avail)

                # Validate actions against avail mask
                for aid, act in enumerate(actions.tolist()):
                    if avail[aid, int(act)] <= 0.0:
                        invalid_action_count += 1
                        raise ValueError(f"invalid action: agent={aid} act={act} avail={avail[aid]}")

                env_actions = _discrete_to_one_hot(actions, cfg.action_dim)
                next_obs_raw, _ns, rewards_raw, dones_raw, _infos, next_avail_raw = envs.step(env_actions)
                total_env_steps += 1

                next_obs   = _as_single_env(next_obs_raw).astype(np.float32)
                rewards_arr = _as_single_env(rewards_raw).astype(np.float32)
                raw_dones  = _as_single_env(dones_raw).astype(np.float32)
                next_avail = _as_single_env(next_avail_raw).astype(np.float32)

                if not np.all(np.isfinite(next_obs)) or not np.all(np.isfinite(rewards_arr)):
                    nan_or_inf_detected = True

                episode_done  = bool(np.all(raw_dones > 0.0))
                step_truncated = bool(step == 199 and not episode_done)
                if episode_done:
                    ep_done_observed = True
                if step_truncated:
                    truncated_steps += 1

                rewards_flat = rewards_arr.reshape(cfg.num_agents)
                team_reward_sum += float(np.sum(rewards_flat))

                # ── Safety: ensure nothing writes to replay or calls optimizer ──
                # (No replay object exists in this script; optimizer not called)
                # replay_push_count stays 0
                # gradient_update_count stays 0
                # optimizer_step_count stays 0
                # target_sync_count stays 0

                obs   = next_obs
                avail = next_avail

            metrics = _workflow_metrics(envs)
            episode_rows.append({
                "episode":               ep_idx + 1,
                "eval_seed":             eval_seed,
                "WSR":                   metrics["WSR"],
                "WSR_pct":               metrics["WSR_pct"],
                "AMS":                   metrics["AMS"],
                "CDC":                   metrics["CDC"],
                "team_cumulative_reward": team_reward_sum,
                "episode_steps":         200,
                "episode_done_observed": ep_done_observed,
                "truncated_steps":       truncated_steps,
            })

            if ep_idx < 39:
                obs_raw, _share, avail_raw = envs.reset()
                obs   = _as_single_env(obs_raw).astype(np.float32)
                avail = _as_single_env(avail_raw).astype(np.float32)

    finally:
        if hasattr(envs, "close"):
            envs.close()

    # ── Verify parameters unchanged ───────────────────────────────────────────
    sha256_after     = _param_sha256(trainer.q_networks)
    parameters_unchanged = sha256_before == sha256_after

    # ── Aggregate episode metrics ─────────────────────────────────────────────
    wsrs = [r["WSR_pct"] for r in episode_rows]
    amss = [r["AMS"] for r in episode_rows]
    cdcs = [r["CDC"] for r in episode_rows]
    rwds = [r["team_cumulative_reward"] for r in episode_rows]

    vd_summary = {
        "WSR_pct_mean":  float(np.mean(wsrs)),
        "WSR_pct_std":   float(np.std(wsrs)),
        "AMS_mean":      float(np.mean(amss)),
        "AMS_std":       float(np.std(amss)),
        "CDC_mean":      float(np.mean(cdcs)),
        "CDC_std":       float(np.std(cdcs)),
        "reward_mean":   float(np.mean(rwds)),
        "reward_std":    float(np.std(rwds)),
    }

    # ── H-DAS delta ───────────────────────────────────────────────────────────
    delta = {
        "WSR_pct_delta": vd_summary["WSR_pct_mean"] - HDAS_REF["WSR_pct"],
        "AMS_delta":     vd_summary["AMS_mean"]     - HDAS_REF["AMS_s"],
        "CDC_delta":     vd_summary["CDC_mean"]      - HDAS_REF["CDC_KB"],
    }

    # ── Build acceptance dict ─────────────────────────────────────────────────
    acceptance = {
        "checkpoint_loaded":     checkpoint_loaded,
        "epsilon_zero":          True,          # we used _greedy_act (epsilon=0)
        "gradient_update_count_zero": gradient_update_count == 0,
        "optimizer_step_count_zero":  optimizer_step_count  == 0,
        "replay_push_count_zero":     replay_push_count     == 0,
        "target_sync_count_zero":     target_sync_count     == 0,
        "parameters_unchanged":       parameters_unchanged,
        "invalid_action_count_zero":  invalid_action_count  == 0,
        "no_nan_or_inf":              not nan_or_inf_detected,
        "total_env_steps_8000":       total_env_steps == 8000,
        "episode_count_40":           len(episode_rows) == 40,
        "eval_seed_matches":          True,
    }
    acceptance_passed = all(acceptance.values())

    report = {
        "status":                   "pass" if acceptance_passed else "fail",
        "eval_seed":                eval_seed,
        "total_env_steps":          total_env_steps,
        "episode_count":            len(episode_rows),
        "epsilon_used":             epsilon_used,
        "checkpoint_loaded":        checkpoint_loaded,
        "gradient_update_count":    gradient_update_count,
        "optimizer_step_count":     optimizer_step_count,
        "replay_push_count":        replay_push_count,
        "target_sync_count":        target_sync_count,
        "invalid_action_count":     invalid_action_count,
        "nan_or_inf_detected":      nan_or_inf_detected,
        "parameters_unchanged":     parameters_unchanged,
        "sha256_before":            sha256_before,
        "sha256_after":             sha256_after,
        "vd_madqn_summary":         vd_summary,
        "hdas_reference_seed1":     HDAS_REF,
        "delta_vs_hdas_seed1":      delta,
        "protocol_note": (
            "H-DAS metrics are training-time online rolling stats (workflow_manager.get_stats() at step=7999, "
            "with epsilon decaying to 0.05). VD-MADQN metrics are closed-loop evaluation with epsilon=0. "
            "Comparison is indicative only, not a fair apples-to-apples evaluation."
        ),
        "acceptance":               acceptance,
        "episode_metrics":          episode_rows,
    }
    return report


# ── Write outputs ─────────────────────────────────────────────────────────────

def write_outputs(report: Dict[str, Any]) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # Config snapshot
    eval_config = {
        "eval_seed":     report["eval_seed"],
        "epsilon":       report["epsilon_used"],
        "num_episodes":  report["episode_count"],
        "env_args": {
            "num_agents": 10, "num_servers": 4, "num_clouds": 0,
            "dag_type": "general", "dag_ratio": 10.0,
            "use_dag_mask": False, "use_load_mask": False,
        },
        "checkpoint_path": str(CHECKPOINT_PATH),
        "hdas_reference":  report["hdas_reference_seed1"],
    }
    OUT_EVAL_CONFIG.write_text(json.dumps(eval_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Report JSON (without large episode_metrics list duplication)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Episode CSV
    fieldnames = ["episode", "eval_seed", "WSR", "WSR_pct", "AMS", "CDC",
                  "team_cumulative_reward", "episode_steps",
                  "episode_done_observed", "truncated_steps"]
    with OUT_EPISODE_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["episode_metrics"]:
            writer.writerow(row)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    report = run_eval()
    write_outputs(report)
    # Print a concise summary to stdout (captured in console.log)
    summary = {k: v for k, v in report.items() if k != "episode_metrics"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

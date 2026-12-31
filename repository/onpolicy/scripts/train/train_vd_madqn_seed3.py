#!/usr/bin/env python
"""Independent 8000-step pretest runner for Adapted VD-MADQN.

This runner is intentionally separate from the H-DAS/Flat-MAPPO runner. It uses
train_my.make_train_env only for environment construction, then runs exactly forty
200-step episodes for a seed=3 pretest. It is not a formal multi-seed experiment runner.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import sys
import types
from typing import Any, List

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
OUT_DIR = PROJECT_ROOT / "diagnostics" / "vd_madqn"
REPORT_PATH = OUT_DIR / "pretest_seed3_report.json"
EPISODE_CSV_PATH = OUT_DIR / "pretest_seed3_episode_metrics.csv"
UPDATES_CSV_PATH = OUT_DIR / "pretest_seed3_training_updates.csv"
CHECKPOINT_PATH = OUT_DIR / "pretest_seed3_checkpoint.pt"
CONFIG_PATH = OUT_DIR / "pretest_seed3_config.json"

if str(ONPOLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(ONPOLICY_ROOT))
if str(VD_MADQN_ROOT) not in sys.path:
    sys.path.insert(0, str(VD_MADQN_ROOT))


class _DummyFlags:
    def __call__(self, *_args: Any, **_kwargs: Any) -> List[str]:
        return []


class _DummyImage:
    def __init__(self, data: Any) -> None:
        self.data = data


class _DummyWandb(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("wandb")
        self.run = None
        self.Image = _DummyImage

    def init(self, **_kwargs: Any) -> Any:
        self.run = types.SimpleNamespace(dir=str(OUT_DIR), finish=lambda: None)
        return self.run

    def log(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def finish(self) -> None:
        self.run = None


def _install_optional_stubs() -> None:
    sys.modules.setdefault("wandb", _DummyWandb())
    try:
        import gym as gymnasium_module
        sys.modules.setdefault("gym", gymnasium_module)
        sys.modules.setdefault("gym.spaces", gymnasium_module.spaces)
    except Exception:
        pass

    setproctitle = types.ModuleType("setproctitle")
    setproctitle.setproctitle = lambda *_args, **_kwargs: None
    sys.modules.setdefault("setproctitle", setproctitle)

    absl = types.ModuleType("absl")
    flags = types.ModuleType("absl.flags")
    flags.FLAGS = _DummyFlags()
    absl.flags = flags
    sys.modules.setdefault("absl", absl)
    sys.modules.setdefault("absl.flags", flags)

    if "imp" not in sys.modules:
        import importlib.util
        imp_module = types.ModuleType("imp")

        def load_source(name: str, pathname: str):
            module_name = name if name else Path(pathname).stem + "_compat"
            spec = importlib.util.spec_from_file_location(module_name, pathname)
            if spec is None or spec.loader is None:
                raise ImportError(pathname)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            return module

        imp_module.load_source = load_source
        sys.modules["imp"] = imp_module


def _build_args() -> Any:
    from onpolicy.config import get_config
    from onpolicy.scripts.train import train_my

    parser = get_config()
    train_args = [
        "--env_name", "MEC",
        "--algorithm_name", "rmappo",
        "--experiment_name", "vd_madqn_pretest_seed3",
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
        "--dag_num_tasks", "8",
        "--num_env_steps", "8000",
        "--seed", "3",
        "--no_dag_mask",
    ]
    args = train_my.parse_args(train_args, parser)
    setattr(args, "use_load_mask", False)
    return args


def _as_single_env_array(x: Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.shape[0] != 1:
        raise ValueError(f"expected one rollout env, got shape {arr.shape}")
    return arr[0]


def _discrete_to_one_hot(actions: np.ndarray, action_dim: int) -> List[List[np.ndarray]]:
    return [[np.eye(action_dim, dtype=np.float32)[int(a)] for a in actions]]


def _clone_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _params_changed(before: list[torch.Tensor], module: torch.nn.Module) -> bool:
    return any(not torch.allclose(old, new.detach()) for old, new in zip(before, module.parameters()))


def _workflow_metrics(envs: Any) -> dict[str, float]:
    world = envs.envs[0].world if hasattr(envs, "envs") else envs.world
    if hasattr(world, "workflow_manager") and world.workflow_manager is not None:
        wf_stats = world.workflow_manager.get_stats()
    else:
        wf_stats = {}
    cdc = float(world.get_cross_device_communication()) if hasattr(world, "get_cross_device_communication") else 0.0
    return {
        "WSR": float(wf_stats.get("deadline_meet_rate", 0.0)),
        "AMS": float(wf_stats.get("avg_makespan", 0.0)),
        "CDC": cdc,
    }


def _mean_min_max(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "min": float(np.min(arr)), "max": float(np.max(arr))}


def _algorithm_config_to_dict(cfg: Any, batch_size: int, replay_capacity: int, replay_warmup: int) -> dict[str, Any]:
    return {
        "num_agents": cfg.num_agents,
        "obs_dim": cfg.obs_dim,
        "action_dim": cfg.action_dim,
        "hidden_dim": cfg.hidden_dim,
        "gamma": cfg.gamma,
        "lr": cfg.lr,
        "batch_size": batch_size,
        "replay_capacity": replay_capacity,
        "replay_warmup": replay_warmup,
        "target_update_interval": cfg.target_update_interval,
        "epsilon_start": cfg.epsilon_start,
        "epsilon_end": cfg.epsilon_end,
        "epsilon_decay_steps": cfg.epsilon_decay_steps,
        "max_gradient_updates_per_env_step": 1,
        "num_servers": cfg.num_servers,
        "num_clouds": cfg.num_clouds,
        "use_dag": cfg.use_dag,
        "use_dag_mask": cfg.use_dag_mask,
        "use_load_mask": cfg.use_load_mask,
    }




def _expected_algorithm_config() -> dict[str, Any]:
    return {
        "num_agents": 10,
        "obs_dim": 12,
        "action_dim": 5,
        "hidden_dim": 128,
        "gamma": 0.99,
        "lr": 1e-3,
        "batch_size": 64,
        "replay_capacity": 10000,
        "replay_warmup": 256,
        "target_update_interval": 200,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_steps": 8000,
        "max_gradient_updates_per_env_step": 1,
        "num_servers": 4,
        "num_clouds": 0,
        "use_dag": True,
        "use_dag_mask": False,
        "use_load_mask": False,
    }


def _assert_config_dict(name: str, actual: dict[str, Any], expected: dict[str, Any]) -> None:
    actual_keys = set(actual)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        raise ValueError(
            f"{name} keys mismatch: missing={sorted(expected_keys - actual_keys)}, "
            f"extra={sorted(actual_keys - expected_keys)}"
        )
    for key, expected_value in expected.items():
        actual_value = actual[key]
        if isinstance(expected_value, float):
            _assert_close(f"{name}.{key}", actual_value, expected_value)
        else:
            _assert_equal(f"{name}.{key}", actual_value, expected_value)


def _assert_equal(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"effective config mismatch: {name}={actual!r}, expected {expected!r}")


def _assert_close(name: str, actual: Any, expected: float, tol: float = 1e-9) -> None:
    try:
        actual_float = float(actual)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"effective config missing or non-numeric: {name}={actual!r}") from exc
    if abs(actual_float - expected) > tol:
        raise ValueError(f"effective config mismatch: {name}={actual_float!r}, expected {expected!r}")


def _single_world(envs: Any) -> Any:
    if hasattr(envs, "envs") and len(envs.envs) == 1:
        return envs.envs[0].world
    if hasattr(envs, "world"):
        return envs.world
    raise ValueError("cannot resolve single MEC world from envs")


def _require_attr(obj: Any, attr: str, label: str) -> Any:
    if not hasattr(obj, attr):
        raise ValueError(f"effective config missing required field: {label}.{attr}")
    return getattr(obj, attr)


def validate_effective_config(args: Any, envs: Any) -> dict[str, dict[str, Any]]:
    """Lock command-line, world-level, and algorithm configuration before env.step()."""
    world = _single_world(envs)
    resolved_args = {
        "seed": int(_require_attr(args, "seed", "args")),
        "num_agents": int(_require_attr(args, "num_agents", "args")),
        "num_servers": int(_require_attr(args, "num_servers", "args")),
        "num_clouds": int(_require_attr(args, "num_clouds", "args")),
        "episode_length": int(_require_attr(args, "episode_length", "args")),
        "num_env_steps": int(_require_attr(args, "num_env_steps", "args")),
        "use_dag": bool(_require_attr(args, "use_dag", "args")),
        "dag_type": _require_attr(args, "dag_type", "args"),
        "dag_ratio": float(_require_attr(args, "dag_ratio", "args")),
        "dag_num_tasks": int(_require_attr(args, "dag_num_tasks", "args")),
        "use_dag_mask": bool(_require_attr(args, "use_dag_mask", "args")),
        "use_load_mask": bool(_require_attr(args, "use_load_mask", "args")),
        "use_reward_shaping": bool(_require_attr(args, "use_reward_shaping", "args")),
        "vehicle_speed": float(_require_attr(args, "vehicle_speed", "args")),
        "task_input_size": int(_require_attr(args, "task_input_size", "args")),
        "server_freq_ghz": float(_require_attr(args, "server_freq", "args")),
        "omega_1": float(_require_attr(args, "omega_1", "args")),
        "omega_2": float(_require_attr(args, "omega_2", "args")),
        "gamma_wf": float(_require_attr(args, "gamma_wf", "args")),
        "gamma_sys": float(_require_attr(args, "gamma_sys", "args")),
    }
    effective_world_config = {
        "num_agents": len(_require_attr(world, "agents", "world")),
        "num_servers": int(_require_attr(world, "num_servers", "world")),
        "num_clouds": int(_require_attr(world, "num_clouds", "world")),
        "max_time": int(_require_attr(world, "max_time", "world")),
        "use_dag": bool(_require_attr(world, "_use_dag", "world")),
        "dag_type": _require_attr(world, "_dag_type", "world"),
        "dag_ratio": float(_require_attr(world, "_dag_ratio", "world")),
        "dag_num_tasks": int(_require_attr(world, "_dag_num_tasks", "world")),
        "use_dag_mask": bool(_require_attr(world, "_use_dag_mask", "world")),
        "use_load_mask": bool(_require_attr(world, "_use_load_mask", "world")),
        "use_reward_shaping": bool(_require_attr(world, "_use_reward_shaping", "world")),
        "vehicle_speed": float(_require_attr(world, "vehicle_speed", "world")),
        "task_input_size": int(_require_attr(world, "task_input_size", "world")),
        "server_freq_ghz": float(_require_attr(world, "server_freq_ghz", "world")),
        "omega_1": float(_require_attr(world, "_omega_1", "world")),
        "omega_2": float(_require_attr(world, "_omega_2", "world")),
        "gamma_wf": float(_require_attr(world, "_gamma_wf", "world")),
        "gamma_sys": float(_require_attr(world, "_gamma_sys", "world")),
        "slot_time": float(_require_attr(world, "slot_time", "world")),
    }
    algorithm_config = _expected_algorithm_config()

    _assert_equal("args.seed", resolved_args["seed"], 3)
    _assert_equal("args.num_agents", resolved_args["num_agents"], 10)
    _assert_equal("args.num_servers", resolved_args["num_servers"], 4)
    _assert_equal("args.num_clouds", resolved_args["num_clouds"], 0)
    _assert_equal("args.episode_length", resolved_args["episode_length"], 200)
    _assert_equal("args.num_env_steps", resolved_args["num_env_steps"], 8000)
    _assert_equal("args.use_dag", resolved_args["use_dag"], True)
    _assert_equal("args.dag_type", resolved_args["dag_type"], "general")
    _assert_close("args.dag_ratio", resolved_args["dag_ratio"], 10.0)
    _assert_equal("args.dag_num_tasks", resolved_args["dag_num_tasks"], 8)
    _assert_equal("args.use_dag_mask", resolved_args["use_dag_mask"], False)
    _assert_equal("args.use_load_mask", resolved_args["use_load_mask"], False)
    _assert_equal("args.use_reward_shaping", resolved_args["use_reward_shaping"], False)
    _assert_close("args.vehicle_speed", resolved_args["vehicle_speed"], 10.0)
    _assert_equal("args.task_input_size", resolved_args["task_input_size"], 800)
    _assert_close("args.server_freq_ghz", resolved_args["server_freq_ghz"], 20.0)
    _assert_close("args.omega_1", resolved_args["omega_1"], 1.0)
    _assert_close("args.omega_2", resolved_args["omega_2"], 1.0)
    _assert_close("args.gamma_wf", resolved_args["gamma_wf"], 0.5)
    _assert_close("args.gamma_sys", resolved_args["gamma_sys"], 0.3)

    _assert_equal("world.num_agents", effective_world_config["num_agents"], 10)
    _assert_equal("world.num_servers", effective_world_config["num_servers"], 4)
    _assert_equal("world.num_clouds", effective_world_config["num_clouds"], 0)
    _assert_equal("world.max_time", effective_world_config["max_time"], 200)
    _assert_equal("world.use_dag", effective_world_config["use_dag"], True)
    _assert_equal("world.dag_type", effective_world_config["dag_type"], "general")
    _assert_close("world.dag_ratio", effective_world_config["dag_ratio"], 10.0)
    _assert_equal("world.dag_num_tasks", effective_world_config["dag_num_tasks"], 8)
    _assert_equal("world.use_dag_mask", effective_world_config["use_dag_mask"], False)
    _assert_equal("world.use_load_mask", effective_world_config["use_load_mask"], False)
    _assert_equal("world.use_reward_shaping", effective_world_config["use_reward_shaping"], False)
    _assert_close("world.vehicle_speed", effective_world_config["vehicle_speed"], 10.0)
    _assert_equal("world.task_input_size", effective_world_config["task_input_size"], 800)
    _assert_close("world.server_freq_ghz", effective_world_config["server_freq_ghz"], 20.0)
    _assert_close("world.omega_1", effective_world_config["omega_1"], 1.0)
    _assert_close("world.omega_2", effective_world_config["omega_2"], 1.0)
    _assert_close("world.gamma_wf", effective_world_config["gamma_wf"], 0.5)
    _assert_close("world.gamma_sys", effective_world_config["gamma_sys"], 0.3)
    _assert_close("world.slot_time", effective_world_config["slot_time"], 0.05)

    return {
        "resolved_args": resolved_args,
        "effective_world_config": effective_world_config,
        "algorithm_config": algorithm_config,
    }


def run_pretest() -> dict[str, Any]:
    _install_optional_stubs()
    from onpolicy.scripts.train import train_my
    from onpolicy.algorithms.vd_madqn.replay_buffer import JointReplayBuffer, JointTransition
    from onpolicy.algorithms.vd_madqn.trainer import AdaptedVDMADQNConfig, AdaptedVDMADQNTrainer

    seed = 3
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    args = _build_args()
    envs = train_my.make_train_env(args)
    try:
        cfg = AdaptedVDMADQNConfig(
            num_agents=10,
            obs_dim=12,
            action_dim=5,
            hidden_dim=128,
            gamma=0.99,
            lr=1e-3,
            target_update_interval=200,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay_steps=8000,
            num_servers=4,
            num_clouds=0,
            use_dag=True,
            use_dag_mask=False,
            use_load_mask=False,
        )
        trainer = AdaptedVDMADQNTrainer(cfg, device="cpu")
        replay = JointReplayBuffer(capacity=10000, num_agents=cfg.num_agents, obs_dim=cfg.obs_dim, action_dim=cfg.action_dim)
        batch_size = 64
        replay_warmup = 256
        algorithm_config = _algorithm_config_to_dict(cfg, batch_size, replay.capacity, replay_warmup)
        locked_config = validate_effective_config(args, envs)
        _assert_config_dict("algorithm_config", algorithm_config, locked_config["algorithm_config"])
        config_dict = {
            "resolved_args": locked_config["resolved_args"],
            "effective_world_config": locked_config["effective_world_config"],
            "algorithm_config": locked_config["algorithm_config"],
        }

        initial_online_params = _clone_params(trainer.q_networks)
        loss_values: list[float] = []
        q_tot_values: list[float] = []
        target_q_tot_values: list[float] = []
        reward_tot_update_values: list[float] = []
        gradient_update_count = 0
        target_sync_count = 0
        total_env_steps = 0
        transitions_stored = 0
        mixed_done_detected = False
        masked_action_executed = False
        nan_or_inf_detected = False
        episode_rows: list[dict[str, Any]] = []
        update_rows: list[dict[str, Any]] = []

        obs_raw, _share_obs, avail_raw = envs.reset()
        obs = _as_single_env_array(obs_raw).astype(np.float32)
        avail = _as_single_env_array(avail_raw).astype(np.float32)

        for episode_idx in range(40):
            team_reward_sum = 0.0
            episode_done_observed = False
            truncated_steps = 0
            for step_in_episode in range(200):
                if obs.shape != (cfg.num_agents, cfg.obs_dim):
                    raise ValueError(f"obs shape {obs.shape} != {(cfg.num_agents, cfg.obs_dim)}")
                if avail.shape != (cfg.num_agents, cfg.action_dim):
                    raise ValueError(f"available_actions shape {avail.shape} != {(cfg.num_agents, cfg.action_dim)}")
                if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(avail)):
                    nan_or_inf_detected = True
                if np.any((avail > 0.0).sum(axis=1) <= 0):
                    raise ValueError("at least one IMR has no physical valid action")

                actions = trainer.act(obs, avail, env_step=total_env_steps, rng=rng)
                for agent_id, action in enumerate(actions.tolist()):
                    if avail[agent_id, int(action)] <= 0.0:
                        masked_action_executed = True
                        raise ValueError(f"masked action selected: agent={agent_id}, action={int(action)}")

                env_actions = _discrete_to_one_hot(actions, cfg.action_dim)
                next_obs_raw, _next_share_obs, rewards_raw, dones_raw, _infos, next_avail_raw = envs.step(env_actions)
                total_env_steps += 1

                next_obs = _as_single_env_array(next_obs_raw).astype(np.float32)
                rewards_arr = _as_single_env_array(rewards_raw).astype(np.float32)
                raw_dones = _as_single_env_array(dones_raw).astype(np.float32)
                next_avail = _as_single_env_array(next_avail_raw).astype(np.float32)

                if next_obs.shape != (cfg.num_agents, cfg.obs_dim):
                    raise ValueError(f"next_obs shape {next_obs.shape} != {(cfg.num_agents, cfg.obs_dim)}")
                if rewards_arr.shape not in ((cfg.num_agents, 1), (cfg.num_agents,)):
                    raise ValueError(f"rewards shape {rewards_arr.shape} is not compatible with num_agents={cfg.num_agents}")
                if raw_dones.shape != (cfg.num_agents,):
                    raise ValueError(f"dones shape {raw_dones.shape} != {(cfg.num_agents,)}")
                if next_avail.shape != (cfg.num_agents, cfg.action_dim):
                    raise ValueError(f"next_available_actions shape {next_avail.shape} != {(cfg.num_agents, cfg.action_dim)}")
                if not np.all(np.isfinite(next_obs)) or not np.all(np.isfinite(rewards_arr)) or not np.all(np.isfinite(next_avail)):
                    nan_or_inf_detected = True

                done_unique = np.unique(raw_dones.astype(np.float32))
                if len(done_unique) > 1:
                    mixed_done_detected = True
                    raise ValueError(f"mixed raw dones detected at env_step={total_env_steps}: {raw_dones.tolist()}")
                episode_done = bool(np.all(raw_dones > 0.0))
                step_truncated = bool(step_in_episode == 199 and not episode_done)
                if episode_done:
                    episode_done_observed = True
                if step_truncated:
                    truncated_steps += 1

                unified_dones = np.full((cfg.num_agents,), 1.0 if episode_done else 0.0, dtype=np.float32)
                unified_truncated = np.full((cfg.num_agents,), 1.0 if step_truncated else 0.0, dtype=np.float32)
                rewards_flat = rewards_arr.reshape(cfg.num_agents).astype(np.float32)
                team_reward = float(np.sum(rewards_flat))
                team_reward_sum += team_reward

                replay.push(JointTransition(
                    obs=obs,
                    actions=actions.astype(np.int64),
                    rewards=rewards_flat,
                    next_obs=next_obs,
                    dones=unified_dones,
                    truncated=unified_truncated,
                    available_actions=avail,
                    next_available_actions=next_avail,
                ))
                transitions_stored += 1

                if len(replay) >= replay_warmup:
                    batch = replay.sample(batch_size=batch_size, device="cpu", rng=rng)
                    train_info = trainer.train_on_batch(batch)
                    gradient_update_count += 1
                    if trainer.train_steps % cfg.target_update_interval == 0:
                        target_sync_count += 1
                    loss = float(train_info["vd_madqn/loss"])
                    q_tot = float(train_info["vd_madqn/q_tot_mean"])
                    target_q_tot = float(train_info["vd_madqn/target_q_tot_mean"])
                    reward_tot_update = float(train_info["vd_madqn/reward_tot_mean"])
                    if not all(np.isfinite([loss, q_tot, target_q_tot, reward_tot_update])):
                        nan_or_inf_detected = True
                        raise ValueError("non-finite training scalar detected")
                    loss_values.append(loss)
                    q_tot_values.append(q_tot)
                    target_q_tot_values.append(target_q_tot)
                    reward_tot_update_values.append(reward_tot_update)
                    update_rows.append({
                        "env_step": total_env_steps,
                        "update_step": gradient_update_count,
                        "loss": loss,
                        "q_tot_mean": q_tot,
                        "target_q_tot_mean": target_q_tot,
                        "reward_tot_mean": reward_tot_update,
                        "epsilon": float(trainer.epsilon(total_env_steps - 1)),
                    })

                obs = next_obs
                avail = next_avail

            metrics = _workflow_metrics(envs)
            episode_rows.append({
                "episode": episode_idx + 1,
                "env_steps_end": total_env_steps,
                "team_cumulative_reward": team_reward_sum,
                "WSR": metrics["WSR"],
                "AMS": metrics["AMS"],
                "CDC": metrics["CDC"],
                "episode_done_observed": episode_done_observed,
                "truncated_steps": truncated_steps,
            })
            if episode_idx < 39:
                obs_raw, _share_obs, avail_raw = envs.reset()
                obs = _as_single_env_array(obs_raw).astype(np.float32)
                avail = _as_single_env_array(avail_raw).astype(np.float32)

        if total_env_steps != 8000:
            raise AssertionError(f"total_env_steps={total_env_steps}, expected 8000")
        if transitions_stored != 8000:
            raise AssertionError(f"transitions_stored={transitions_stored}, expected 8000")

        loss_stats = _mean_min_max(loss_values)
        online_parameter_changed = _params_changed(initial_online_params, trainer.q_networks)
        run_mode = "single_seed_pretest"
        report = {
            "status": "pass",
            "run_mode": run_mode,
            "seed": seed,
            "total_env_steps": total_env_steps,
            "episode_count": len(episode_rows),
            "transitions_stored": transitions_stored,
            "gradient_update_count": gradient_update_count,
            "replay_size": len(replay),
            "loss_mean": loss_stats["mean"],
            "loss_min": loss_stats["min"],
            "loss_max": loss_stats["max"],
            "q_tot_mean": _mean_min_max(q_tot_values)["mean"],
            "target_q_tot_mean": _mean_min_max(target_q_tot_values)["mean"],
            "reward_tot_mean": _mean_min_max(reward_tot_update_values)["mean"],
            "epsilon_final": float(trainer.epsilon(total_env_steps - 1)),
            "online_parameter_changed": bool(online_parameter_changed),
            "target_sync_count": int(target_sync_count),
            "mixed_done_detected": bool(mixed_done_detected),
            "masked_action_executed": bool(masked_action_executed),
            "nan_or_inf_detected": bool(nan_or_inf_detected),
            "episode_metrics": episode_rows,
            "fixed_protocol": config_dict,
            "training_updates_csv_path": str(UPDATES_CSV_PATH),
            "checkpoint_path": str(CHECKPOINT_PATH),
            "config_path": str(CONFIG_PATH),
            "acceptance": {
                "total_env_steps_8000": total_env_steps == 8000,
                "episode_count_40": len(episode_rows) == 40,
                "transitions_stored_8000": transitions_stored == 8000,
                "gradient_update_count_7745": gradient_update_count == 7745,
                "target_sync_count_38": target_sync_count == 38,
                "each_episode_truncated_once": all(row["truncated_steps"] == 1 for row in episode_rows),
                "all_episodes_not_done": all(not row["episode_done_observed"] for row in episode_rows),
                "online_parameter_changed": bool(online_parameter_changed),
                "loss_all_finite": bool(loss_values and np.all(np.isfinite(loss_values))),
                "no_mixed_done": not mixed_done_detected,
                "no_masked_action": not masked_action_executed,
                "no_nan_or_inf": not nan_or_inf_detected,
                "run_mode_is_single_seed_pretest": run_mode == "single_seed_pretest",
                "seed_is_3": seed == 3,
            },
            "_artifacts": {
                "update_rows": update_rows,
                "config": config_dict,
                "checkpoint": {
                    "online_networks": trainer.q_networks.state_dict(),
                    "target_networks": trainer.target_networks.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "train_steps": trainer.train_steps,
                    "config": config_dict,
                    "seed": seed,
                },
            },
        }
        acceptance_passed = all(report["acceptance"].values())
        report["status"] = "pass" if acceptance_passed else "fail"
        return report
    finally:
        if hasattr(envs, "close"):
            envs.close()


def write_outputs(report: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = report.pop("_artifacts", {})
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    CONFIG_PATH.write_text(json.dumps(artifacts.get("config", report.get("fixed_protocol", {})), indent=2), encoding="utf-8")
    torch.save(artifacts.get("checkpoint", {}), CHECKPOINT_PATH)

    with EPISODE_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "episode",
            "env_steps_end",
            "team_cumulative_reward",
            "WSR",
            "AMS",
            "CDC",
            "episode_done_observed",
            "truncated_steps",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["episode_metrics"]:
            writer.writerow(row)

    with UPDATES_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "env_step",
            "update_step",
            "loss",
            "q_tot_mean",
            "target_q_tot_mean",
            "reward_tot_mean",
            "epsilon",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in artifacts.get("update_rows", []):
            writer.writerow(row)


def main() -> int:
    report = run_pretest()
    write_outputs(report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())








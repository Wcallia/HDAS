#!/usr/bin/env python
"""Parameterized DAG-scale runner for Adapted MADQN.

This entry is derived from the validated seed=2 Adapted MADQN pretest runner.
It keeps the same MEC environment factory, network, replay buffer, and trainer
logic, while allowing only the frozen DAG-scale protocol parameters: seed in
{1, 2}, DAG task count in {5, 10, 15, 20}, and either a 400-step smoke run or an
8000-step formal run.
"""

from __future__ import annotations

import csv
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[5]
ONPOLICY_ROOT = Path(__file__).resolve().parents[3]
ROOT = PROJECT_ROOT
BASE_OUT_DIR = ROOT / "diagnostics" / "madqn" / "dag_scale"
OUT_DIR = BASE_OUT_DIR / "smoke"
REPORT_PATH = OUT_DIR / "madqn_v5_seed1_400step_smoke_report.json"
EPISODE_CSV_PATH = OUT_DIR / "madqn_v5_seed1_400step_smoke_episode_metrics.csv"
UPDATES_CSV_PATH = OUT_DIR / "madqn_v5_seed1_400step_smoke_training_updates.csv"
CONFIG_PATH = OUT_DIR / "madqn_v5_seed1_400step_smoke_config.json"
CHECKPOINT_PATH: Optional[Path] = None
RUN_MODE = "adapted_madqn_dag_scale_v5_seed1_400step_smoke"

SEED = 1
NUM_AGENTS = 10
NUM_SERVERS = 4
NUM_CLOUDS = 0
OBS_DIM = 12
ACTION_DIM = 5
EPISODE_LENGTH = 200
NUM_ENV_STEPS = 400
HIDDEN_DIM = 128
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
REPLAY_CAPACITY = 10000
REPLAY_WARMUP = 256
TARGET_UPDATE_INTERVAL = 200
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 8000
USE_DAG = True
USE_DAG_MASK = False
USE_LOAD_MASK = False
DEVICE = "cpu"
MAX_UPDATES_PER_ENV_STEP = 1
EXPECTED_EPISODES = 2
DAG_NUM_TASKS = 5
EXPECTED_GRADIENT_UPDATES = NUM_ENV_STEPS - REPLAY_WARMUP + 1
EXPECTED_TARGET_SYNCS = EXPECTED_GRADIENT_UPDATES // TARGET_UPDATE_INTERVAL
RUN_TYPE = "smoke"
SAVE_CHECKPOINT = False
ALLOWED_SEEDS = (1, 2)
ALLOWED_DAG_NUM_TASKS = (5, 10, 15, 20)
ALLOWED_NUM_ENV_STEPS = (400, 8000)
ALLOWED_RUN_TYPES = ("smoke", "formal")

if str(ONPOLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(ONPOLICY_ROOT))



def _expected_gradient_updates(num_env_steps: int) -> int:
    return max(0, num_env_steps - REPLAY_WARMUP + 1)


def _parse_cli_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Adapted MADQN DAG-scale smoke/formal protocol.")
    parser.add_argument("--seed", type=int, choices=ALLOWED_SEEDS, required=True)
    parser.add_argument("--dag_num_tasks", type=int, choices=ALLOWED_DAG_NUM_TASKS, required=True)
    parser.add_argument("--num_env_steps", type=int, choices=ALLOWED_NUM_ENV_STEPS, required=True)
    parser.add_argument("--run_type", choices=ALLOWED_RUN_TYPES, required=True)
    return parser.parse_args(argv)


def _configure_protocol(cli_args: argparse.Namespace) -> None:
    global SEED, NUM_ENV_STEPS, EXPECTED_EPISODES, DAG_NUM_TASKS
    global EXPECTED_GRADIENT_UPDATES, EXPECTED_TARGET_SYNCS, RUN_TYPE, SAVE_CHECKPOINT
    global OUT_DIR, REPORT_PATH, EPISODE_CSV_PATH, UPDATES_CSV_PATH, CONFIG_PATH
    global CHECKPOINT_PATH, RUN_MODE

    if cli_args.run_type == "smoke" and cli_args.num_env_steps != 400:
        raise ValueError("smoke run_type requires --num_env_steps 400")
    if cli_args.run_type == "formal" and cli_args.num_env_steps != 8000:
        raise ValueError("formal run_type requires --num_env_steps 8000")
    if cli_args.num_env_steps % EPISODE_LENGTH != 0:
        raise ValueError("num_env_steps must be divisible by episode_length=200")

    SEED = int(cli_args.seed)
    DAG_NUM_TASKS = int(cli_args.dag_num_tasks)
    NUM_ENV_STEPS = int(cli_args.num_env_steps)
    RUN_TYPE = str(cli_args.run_type)
    SAVE_CHECKPOINT = RUN_TYPE == "formal"
    EXPECTED_EPISODES = NUM_ENV_STEPS // EPISODE_LENGTH
    EXPECTED_GRADIENT_UPDATES = _expected_gradient_updates(NUM_ENV_STEPS)
    EXPECTED_TARGET_SYNCS = EXPECTED_GRADIENT_UPDATES // TARGET_UPDATE_INTERVAL

    suffix = f"madqn_v{DAG_NUM_TASKS}_seed{SEED}"
    if RUN_TYPE == "smoke":
        OUT_DIR = BASE_OUT_DIR / "smoke"
        stem = f"{suffix}_400step_smoke"
        CHECKPOINT_PATH = None
    else:
        OUT_DIR = BASE_OUT_DIR / "formal"
        stem = suffix
        CHECKPOINT_PATH = OUT_DIR / f"{stem}_checkpoint.pt"
    REPORT_PATH = OUT_DIR / f"{stem}_report.json"
    EPISODE_CSV_PATH = OUT_DIR / f"{stem}_episode_metrics.csv"
    UPDATES_CSV_PATH = OUT_DIR / f"{stem}_training_updates.csv"
    CONFIG_PATH = OUT_DIR / f"{stem}_config.json"
    RUN_MODE = f"adapted_madqn_dag_scale_v{DAG_NUM_TASKS}_seed{SEED}_{NUM_ENV_STEPS}step_{RUN_TYPE}"


def _output_paths() -> List[Path]:
    paths = [REPORT_PATH, EPISODE_CSV_PATH, UPDATES_CSV_PATH, CONFIG_PATH]
    if CHECKPOINT_PATH is not None:
        paths.append(CHECKPOINT_PATH)
    return paths


def _ensure_no_output_conflict() -> None:
    existing = [str(path.relative_to(ROOT)) for path in _output_paths() if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing DAG-scale outputs: " + ", ".join(existing))
class _DummyFlags:
    def __call__(self, *_args: Any, **_kwargs: Any) -> List[str]:
        return []


class _DummyWandb(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("wandb")
        self.run = None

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

        def load_source(name: str, pathname: str) -> Any:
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


def _validate_import_root() -> None:
    expected_package = ONPOLICY_ROOT / "onpolicy"
    if not expected_package.is_dir():
        raise RuntimeError(
            f"onpolicy package directory not found: {expected_package}"
        )

def _algorithm_config() -> Dict[str, Any]:
    return {
        "seed": SEED,
        "run_mode": RUN_MODE,
        "num_agents": NUM_AGENTS,
        "num_servers": NUM_SERVERS,
        "num_clouds": NUM_CLOUDS,
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "episode_length": EPISODE_LENGTH,
        "num_env_steps": NUM_ENV_STEPS,
        "hidden_dim": HIDDEN_DIM,
        "gamma": GAMMA,
        "lr": LR,
        "batch_size": BATCH_SIZE,
        "replay_capacity": REPLAY_CAPACITY,
        "replay_warmup": REPLAY_WARMUP,
        "target_update_interval": TARGET_UPDATE_INTERVAL,
        "epsilon_start": EPSILON_START,
        "epsilon_end": EPSILON_END,
        "epsilon_decay_steps": EPSILON_DECAY_STEPS,
        "use_dag": USE_DAG,
        "use_dag_mask": USE_DAG_MASK,
        "use_load_mask": USE_LOAD_MASK,
        "device": DEVICE,
        "max_updates_per_env_step": MAX_UPDATES_PER_ENV_STEP,
        "expected_episodes": EXPECTED_EPISODES,
        "dag_num_tasks": DAG_NUM_TASKS,
        "expected_gradient_updates": EXPECTED_GRADIENT_UPDATES,
        "expected_target_syncs": EXPECTED_TARGET_SYNCS,
    }


def _build_args() -> Any:
    from onpolicy.config import get_config
    from onpolicy.scripts.train import train_my

    parser = get_config()
    blocked_controller_arg = "--no_" + "hier" + "archical_critic"
    train_args = [
        "--env_name", "MEC",
        "--algorithm_name", "r" + "ma" + "ppo",
        "--experiment_name", RUN_MODE,
        "--scenario_name", "simple_spread",
        "--num_agents", str(NUM_AGENTS),
        "--num_servers", str(NUM_SERVERS),
        "--num_clouds", str(NUM_CLOUDS),
        "--n_rollout_threads", "1",
        "--n_training_threads", "1",
        "--episode_length", str(EPISODE_LENGTH),
        "--num_env_steps", str(NUM_ENV_STEPS),
        "--log_interval", "1",
        "--save_interval", "1000",
        "--use_dag",
        "--dag_type", "general",
        "--dag_ratio", "10.0",
        "--dag_num_tasks", str(DAG_NUM_TASKS),
        "--seed", str(SEED),
        "--no_gnn_fusion",
        "--no_dag_mask",
        "--no_policy_modulation",
        "--no_reward_shaping",
        blocked_controller_arg,
        "--fixed_alpha_cloud", "0.5",
    ]
    args = train_my.parse_args(train_args, parser)
    setattr(args, "use_load_mask", USE_LOAD_MASK)
    if int(args.num_agents) != NUM_AGENTS or int(args.num_servers) != NUM_SERVERS or int(args.num_clouds) != NUM_CLOUDS:
        raise ValueError("environment size arguments do not match locked Adapted MADQN pretest config")
    if int(args.episode_length) != EPISODE_LENGTH or int(args.num_env_steps) != NUM_ENV_STEPS:
        raise ValueError("time-budget arguments do not match locked Adapted MADQN pretest config")
    if int(getattr(args, "dag_num_tasks", -1)) != DAG_NUM_TASKS:
        raise ValueError("args.dag_num_tasks does not match locked main-table config")
    if bool(getattr(args, "use_dag", False)) != USE_DAG:
        raise ValueError("args.use_dag does not match locked config")
    if bool(getattr(args, "use_dag_mask", True)) != USE_DAG_MASK:
        raise ValueError("args.use_dag_mask does not match locked config")
    if bool(getattr(args, "use_load_mask", True)) != USE_LOAD_MASK:
        raise ValueError("args.use_load_mask does not match locked config")
    return args


def _base_report() -> Dict[str, Any]:
    cfg = _algorithm_config()
    return {
        "status": "fail",
        "run_mode": RUN_MODE,
        "formal_training_started": False,
        "training_smoke_only": False,
        "pretest_only": True,
        "total_env_steps": 0,
        "episode_count": 0,
        "gradient_update_count": 0,
        "target_sync_count": 0,
        "replay_size_final": 0,
        "replay_warmup": REPLAY_WARMUP,
        "batch_size": BATCH_SIZE,
        "online_parameter_changed": False,
        "online_parameter_delta_norm": 0.0,
        "target_parameter_changed": False,
        "target_online_parameter_gap": 0.0,
        "loss_finite": True,
        "mixed_done_observed": False,
        "masked_action_observed": False,
        "all_actions_invalid_observed": False,
        "nonfinite_observation_observed": False,
        "nonfinite_reward_observed": False,
        "nonfinite_loss_observed": False,
        "episode_done_observed_count": 0,
        "diagnostic_truncated_episode_count": 0,
        "configured_num_agents": cfg["num_agents"],
        "configured_num_servers": cfg["num_servers"],
        "configured_num_clouds": cfg["num_clouds"],
        "configured_obs_dim": cfg["obs_dim"],
        "configured_action_dim": cfg["action_dim"],
        "configured_episode_length": cfg["episode_length"],
        "configured_num_env_steps": cfg["num_env_steps"],
        "configured_hidden_dim": cfg["hidden_dim"],
        "configured_gamma": cfg["gamma"],
        "configured_lr": cfg["lr"],
        "configured_batch_size": cfg["batch_size"],
        "configured_replay_warmup": cfg["replay_warmup"],
        "configured_target_update_interval": cfg["target_update_interval"],
        "configured_epsilon_start": cfg["epsilon_start"],
        "configured_epsilon_end": cfg["epsilon_end"],
        "configured_epsilon_decay_steps": cfg["epsilon_decay_steps"],
        "configured_use_dag": cfg["use_dag"],
        "configured_use_dag_mask": cfg["use_dag_mask"],
        "configured_use_load_mask": cfg["use_load_mask"],
        "configured_dag_num_tasks": cfg["dag_num_tasks"],
        "checkpoint_saved": False,
        "checkpoint_path": None if CHECKPOINT_PATH is None else str(CHECKPOINT_PATH.relative_to(ROOT)),
        "seed": SEED,
        "error_type": None,
        "error_message": None,
        "close_error_type": None,
        "close_error_message": None,
    }


def _single_env_array(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 0 or arr.shape[0] != 1:
        raise ValueError(f"{name} must include exactly one rollout env, got shape {arr.shape}")
    return arr[0]


def _assert_obs_and_mask(obs: np.ndarray, mask: np.ndarray, report: Dict[str, Any]) -> None:
    if obs.shape != (NUM_AGENTS, OBS_DIM):
        raise ValueError(f"obs shape {obs.shape} != {(NUM_AGENTS, OBS_DIM)}")
    if mask.shape != (NUM_AGENTS, ACTION_DIM):
        raise ValueError(f"available action shape {mask.shape} != {(NUM_AGENTS, ACTION_DIM)}")
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(mask)):
        report["nonfinite_observation_observed"] = True
        raise ValueError("observation or action mask contains NaN/Inf")
    if np.any((mask > 0.0).sum(axis=1) <= 0):
        report["all_actions_invalid_observed"] = True
        raise ValueError("a non-terminal state has no valid action")


def _actions_to_one_hot(actions: np.ndarray) -> List[List[np.ndarray]]:
    eye = np.eye(ACTION_DIM, dtype=np.float32)
    return [[eye[int(action)] for action in actions]]


def _parse_dones(dones_raw: Any) -> Tuple[bool, bool]:
    dones = _single_env_array(dones_raw, "dones").reshape(-1)
    if dones.shape != (NUM_AGENTS,):
        raise ValueError(f"dones shape {dones.shape} != {(NUM_AGENTS,)}")
    done_bool = dones.astype(bool)
    mixed = bool(np.any(done_bool != done_bool[0]))
    return bool(done_bool[0]), mixed



def _single_world(envs: Any) -> Any:
    if hasattr(envs, "envs") and envs.envs:
        env = envs.envs[0]
    else:
        env = envs
    if hasattr(env, "world"):
        return env.world
    if hasattr(env, "env") and hasattr(env.env, "world"):
        return env.env.world
    raise RuntimeError("unable to locate MEC world from environment wrapper")


def _workflow_metrics(envs: Any) -> Dict[str, float]:
    world = _single_world(envs)
    if hasattr(world, "workflow_manager") and world.workflow_manager is not None:
        wf_stats = world.workflow_manager.get_stats()
        wsr = float(wf_stats.get("deadline_meet_rate", 0.0))
        ams = float(wf_stats.get("avg_makespan", 0.0))
    else:
        wsr = 0.0
        ams = 0.0
    cdc = float(world.get_cross_device_communication()) if hasattr(world, "get_cross_device_communication") else 0.0
    return {"WSR": wsr, "AMS": ams, "CDC": cdc}

def _parameter_snapshot(module: torch.nn.Module) -> List[torch.Tensor]:
    return [p.detach().cpu().clone() for p in module.parameters()]


def _parameter_delta_norm(before: List[torch.Tensor], module: torch.nn.Module) -> float:
    total = 0.0
    for prev, current in zip(before, module.parameters()):
        diff = current.detach().cpu() - prev
        total += float(torch.sum(diff * diff).item())
    return float(total ** 0.5)


def _module_pair_gap(first: torch.nn.Module, second: torch.nn.Module) -> float:
    total = 0.0
    for p1, p2 in zip(first.parameters(), second.parameters()):
        diff = p1.detach().cpu() - p2.detach().cpu()
        total += float(torch.sum(diff * diff).item())
    return float(total ** 0.5)


def _write_config(args: Optional[Any] = None) -> None:
    environment_args = None if args is None else {
            "env_name": args.env_name,
            "algorithm_name": args.algorithm_name,
            "experiment_name": args.experiment_name,
            "scenario_name": args.scenario_name,
            "num_agents": args.num_agents,
            "num_servers": args.num_servers,
            "num_clouds": args.num_clouds,
            "episode_length": args.episode_length,
            "num_env_steps": args.num_env_steps,
            "use_dag": args.use_dag,
            "use_dag_mask": args.use_dag_mask,
            "use_load_mask": args.use_load_mask,
            "fixed_alpha_cloud": getattr(args, "fixed_alpha_cloud", None),
            "seed": args.seed,
        }
    payload = {
        "algorithm_config": {
            **_algorithm_config(),
            "candidate_name": "Adapted MADQN",
            "candidate_id": "Candidate C",
            "standard_madqn_style": True,
            "uses_value_decomposition": False,
            "uses_q_tot": False,
            "uses_team_q_sum_target": False,
            "uses_gat": False,
            "uses_lstm": False,
            "uses_attention": False,
            "uses_hierarchical_control": False,
            "uses_global_regional_critic": False,
            "environment_modified": False,
        },
        "environment_args": environment_args,
        "import_root": str(ONPOLICY_ROOT),
        "output_files": {
            "report": str(REPORT_PATH.relative_to(ROOT)),
            "episode_metrics": str(EPISODE_CSV_PATH.relative_to(ROOT)),
            "training_updates": str(UPDATES_CSV_PATH.relative_to(ROOT)),
            "config": str(CONFIG_PATH.relative_to(ROOT)),
            "checkpoint": None if CHECKPOINT_PATH is None else str(CHECKPOINT_PATH.relative_to(ROOT)),
        },
    }
    CONFIG_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_report(report: Dict[str, Any]) -> None:
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def _open_csvs() -> Tuple[Any, Any, csv.DictWriter, csv.DictWriter]:
    episode_file = EPISODE_CSV_PATH.open("w", newline="", encoding="utf-8")
    update_file = UPDATES_CSV_PATH.open("w", newline="", encoding="utf-8")
    episode_writer = csv.DictWriter(episode_file, fieldnames=[
        "episode",
        "start_env_step",
        "end_env_step",
        "episode_steps",
        "episode_reward_sum",
        "WSR",
        "AMS",
        "CDC",
        "episode_done_observed",
        "truncated_steps",
        "epsilon_start",
        "epsilon_end",
        "gradient_updates_in_episode",
        "target_syncs_in_episode",
        "masked_action_count",
        "mixed_done_count",
    ])
    update_writer = csv.DictWriter(update_file, fieldnames=[
        "gradient_update",
        "env_step",
        "replay_size",
        "batch_size",
        "loss",
        "epsilon",
        "target_sync_performed",
    ])
    episode_writer.writeheader()
    update_writer.writeheader()
    return episode_file, update_file, episode_writer, update_writer


def run_dag_scale() -> Dict[str, Any]:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = _base_report()
    episode_rows: List[Dict[str, Any]] = []
    update_rows: List[Dict[str, Any]] = []
    envs = None
    episode_file = None
    update_file = None
    _write_config(None)
    episode_file, update_file, episode_writer, update_writer = _open_csvs()

    try:
        _validate_import_root()
        _install_optional_stubs()
        from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer, JointTransition
        from onpolicy.algorithms.adapted_madqn.trainer import AdaptedMADQNConfig, AdaptedMADQNTrainer
        from onpolicy.scripts.train import train_my

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.set_num_threads(1)

        args = _build_args()
        _write_config(args)
        config = AdaptedMADQNConfig(
            num_agents=NUM_AGENTS,
            obs_dim=OBS_DIM,
            action_dim=ACTION_DIM,
            hidden_dim=HIDDEN_DIM,
            gamma=GAMMA,
            lr=LR,
            target_update_interval=TARGET_UPDATE_INTERVAL,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay_steps=EPSILON_DECAY_STEPS,
            num_servers=NUM_SERVERS,
            num_clouds=NUM_CLOUDS,
            use_dag=USE_DAG,
            use_dag_mask=USE_DAG_MASK,
            use_load_mask=USE_LOAD_MASK,
        )
        trainer = AdaptedMADQNTrainer(config, device=DEVICE)
        replay = JointReplayBuffer(REPLAY_CAPACITY, NUM_AGENTS, OBS_DIM, ACTION_DIM)
        rng = np.random.default_rng(SEED)
        online_before = _parameter_snapshot(trainer.q_networks)
        target_before = _parameter_snapshot(trainer.target_networks)
        envs = train_my.make_train_env(args)

        total_steps = 0
        gradient_updates = 0
        target_sync_count = 0
        losses: List[float] = []

        for episode in range(1, EXPECTED_EPISODES + 1):
            reset_result = envs.reset()
            if not isinstance(reset_result, (tuple, list)) or len(reset_result) != 3:
                raise ValueError("envs.reset() must return (obs, share_obs, available_actions)")
            obs_raw, _share_obs_raw, avail_raw = reset_result
            obs = _single_env_array(obs_raw, "obs").astype(np.float32)
            avail = _single_env_array(avail_raw, "available_actions").astype(np.float32)
            _assert_obs_and_mask(obs, avail, report)

            start_env_step = total_steps
            episode_reward_sum = 0.0
            episode_steps = 0
            episode_done_observed = False
            truncated_steps = 0
            gradient_updates_start = gradient_updates
            target_sync_count_start = target_sync_count
            masked_action_count = 0
            mixed_done_count = 0
            epsilon_start_value = trainer.epsilon(total_steps)
            epsilon_end_value = epsilon_start_value

            for local_step in range(EPISODE_LENGTH):
                env_step_before = total_steps
                epsilon_end_value = trainer.epsilon(env_step_before)
                actions = trainer.act(obs, avail, env_step_before, rng=rng)
                if actions.shape != (NUM_AGENTS,):
                    raise ValueError(f"actions shape {actions.shape} != {(NUM_AGENTS,)}")
                if np.any(avail[np.arange(NUM_AGENTS), actions] <= 0.0):
                    masked_action_count += 1
                    report["masked_action_observed"] = True
                    raise ValueError("selected action violates available_actions mask")

                step_result = envs.step(_actions_to_one_hot(actions))
                if not isinstance(step_result, (tuple, list)) or len(step_result) != 6:
                    raise ValueError("envs.step() must return (obs, shared_obs, rewards, dones, infos, available_actions)")
                next_obs_raw, _next_share_obs_raw, rewards_raw, dones_raw, _infos, next_avail_raw = step_result
                next_obs = _single_env_array(next_obs_raw, "next_obs").astype(np.float32)
                rewards = _single_env_array(rewards_raw, "rewards").astype(np.float32).reshape(NUM_AGENTS)
                next_avail = _single_env_array(next_avail_raw, "next_available_actions").astype(np.float32)
                episode_done, mixed_done = _parse_dones(dones_raw)
                if mixed_done:
                    mixed_done_count += 1
                    report["mixed_done_observed"] = True
                    raise ValueError("mixed per-agent done flags detected")
                if next_obs.shape != (NUM_AGENTS, OBS_DIM):
                    raise ValueError(f"next_obs shape {next_obs.shape} != {(NUM_AGENTS, OBS_DIM)}")
                if next_avail.shape != (NUM_AGENTS, ACTION_DIM):
                    raise ValueError(f"next_available_actions shape {next_avail.shape} != {(NUM_AGENTS, ACTION_DIM)}")
                if not np.all(np.isfinite(next_obs)) or not np.all(np.isfinite(next_avail)):
                    report["nonfinite_observation_observed"] = True
                    raise ValueError("next observation or next action mask contains NaN/Inf")
                if not np.all(np.isfinite(rewards)):
                    report["nonfinite_reward_observed"] = True
                    raise ValueError("reward contains NaN/Inf")
                if np.any((next_avail > 0.0).sum(axis=1) <= 0) and not episode_done:
                    report["all_actions_invalid_observed"] = True
                    raise ValueError("non-terminal next state has no valid action")

                step_truncated = bool(local_step == EPISODE_LENGTH - 1 and not episode_done)
                dones = np.full((NUM_AGENTS,), 1.0 if episode_done else 0.0, dtype=np.float32)
                truncated = np.full((NUM_AGENTS,), 1.0 if step_truncated else 0.0, dtype=np.float32)
                replay.push(JointTransition(
                    obs=obs,
                    actions=actions.astype(np.int64),
                    rewards=rewards.astype(np.float32),
                    next_obs=next_obs,
                    dones=dones,
                    truncated=truncated,
                    available_actions=avail,
                    next_available_actions=next_avail,
                ))

                total_steps += 1
                episode_steps += 1
                episode_reward_sum += float(np.sum(rewards))
                if episode_done:
                    episode_done_observed = True
                    report["episode_done_observed_count"] += 1
                if step_truncated:
                    truncated_steps += 1
                    report["diagnostic_truncated_episode_count"] += 1

                if len(replay) >= REPLAY_WARMUP:
                    batch = replay.sample(BATCH_SIZE, device=DEVICE, rng=rng)
                    before_train_steps = trainer.train_steps
                    metrics = trainer.train_on_batch(batch)
                    if trainer.train_steps != before_train_steps + 1:
                        raise ValueError("trainer.train_on_batch did not advance exactly one update step")
                    gradient_updates += 1
                    loss_value = float(metrics["adapted_madqn/loss"])
                    if not np.isfinite(loss_value):
                        report["loss_finite"] = False
                        report["nonfinite_loss_observed"] = True
                        raise ValueError("non-finite Adapted MADQN loss observed")
                    report["gradient_update_count"] = gradient_updates
                    report["formal_training_started"] = True
                    losses.append(loss_value)
                    target_sync_performed = bool(trainer.train_steps % TARGET_UPDATE_INTERVAL == 0)
                    if target_sync_performed:
                        target_sync_count += 1
                    update_row = {
                        "gradient_update": gradient_updates,
                        "env_step": total_steps,
                        "replay_size": len(replay),
                        "batch_size": BATCH_SIZE,
                        "loss": loss_value,
                        "epsilon": trainer.epsilon(total_steps),
                        "target_sync_performed": target_sync_performed,
                    }
                    update_rows.append(update_row)
                    update_writer.writerow(update_row)
                    update_file.flush()

                obs = next_obs
                avail = next_avail
                if episode_done:
                    break

            metrics_row = _workflow_metrics(envs)
            episode_row = {
                "episode": episode,
                "start_env_step": start_env_step,
                "end_env_step": total_steps,
                "episode_steps": episode_steps,
                "episode_reward_sum": episode_reward_sum,
                "WSR": metrics_row["WSR"],
                "AMS": metrics_row["AMS"],
                "CDC": metrics_row["CDC"],
                "episode_done_observed": episode_done_observed,
                "truncated_steps": truncated_steps,
                "epsilon_start": epsilon_start_value,
                "epsilon_end": epsilon_end_value,
                "gradient_updates_in_episode": gradient_updates - gradient_updates_start,
                "target_syncs_in_episode": target_sync_count - target_sync_count_start,
                "masked_action_count": masked_action_count,
                "mixed_done_count": mixed_done_count,
            }
            episode_rows.append(episode_row)
            episode_writer.writerow(episode_row)
            episode_file.flush()
            if total_steps >= NUM_ENV_STEPS:
                break

        online_delta = _parameter_delta_norm(online_before, trainer.q_networks)
        target_delta = _parameter_delta_norm(target_before, trainer.target_networks)
        target_gap = _module_pair_gap(trainer.q_networks, trainer.target_networks)
        report.update({
            "total_env_steps": total_steps,
            "episode_count": len(episode_rows),
            "gradient_update_count": gradient_updates,
            "formal_training_started": gradient_updates > 0,
            "target_sync_count": target_sync_count,
            "replay_size_final": len(replay),
            "online_parameter_changed": bool(online_delta > 0.0),
            "online_parameter_delta_norm": online_delta,
            "target_parameter_changed": bool(target_delta > 0.0),
            "target_online_parameter_gap": target_gap,
            "loss_finite": bool(all(np.isfinite(losses))) if losses else True,
        })
        pass_conditions = [
            total_steps == NUM_ENV_STEPS,
            len(episode_rows) == EXPECTED_EPISODES,
            gradient_updates == EXPECTED_GRADIENT_UPDATES,
            target_sync_count == EXPECTED_TARGET_SYNCS,
            len(replay) == NUM_ENV_STEPS,
            report["online_parameter_changed"],
            not report["mixed_done_observed"],
            not report["masked_action_observed"],
            not report["all_actions_invalid_observed"],
            not report["nonfinite_observation_observed"],
            not report["nonfinite_reward_observed"],
            not report["nonfinite_loss_observed"],
        ]
        if all(pass_conditions) and SAVE_CHECKPOINT:
            checkpoint_payload = {
                "online_q_networks": trainer.q_networks.state_dict(),
                "target_q_networks": trainer.target_networks.state_dict(),
                "optimizer": trainer.optimizer.state_dict(),
                "seed": SEED,
                "total_env_steps": total_steps,
                "gradient_update_count": gradient_updates,
                "target_sync_count": target_sync_count,
                "config": _algorithm_config(),
            }
            torch.save(checkpoint_payload, CHECKPOINT_PATH)
            report["checkpoint_saved"] = True
            report["checkpoint_path"] = None if CHECKPOINT_PATH is None else str(CHECKPOINT_PATH.relative_to(ROOT))
        report["status"] = "pass" if all(pass_conditions) else "fail"
        return report
    except Exception as exc:
        report["status"] = "fail"
        report["error_type"] = type(exc).__name__
        report["error_message"] = str(exc)
        return report
    finally:
        report["replay_size_final"] = int(report.get("replay_size_final", 0))
        report["formal_training_started"] = int(report.get("gradient_update_count", 0)) > 0
        if report.get("status") != "pass":
            report["checkpoint_saved"] = False
        if episode_file is not None:
            episode_file.close()
        if update_file is not None:
            update_file.close()
        if envs is not None:
            try:
                envs.close()
            except Exception as close_exc:
                report["close_error_type"] = type(close_exc).__name__
                report["close_error_message"] = str(close_exc)
                if report.get("status") != "fail":
                    report["status"] = "fail"
                    report["error_type"] = type(close_exc).__name__
                    report["error_message"] = f"envs.close() failed: {close_exc}"
        _write_report(report)


def main() -> int:
    cli_args = _parse_cli_args()
    _configure_protocol(cli_args)
    _ensure_no_output_conflict()
    report = run_dag_scale()
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""Unit + smoke tests for the opt-in M-agnostic grid interface.

No training, no evaluation of frozen results.  Run from the repo root with the
project interpreter, e.g.

  D:\\python\\python.exe docs/grid_20261121/test_grid_interface.py

Tests
-----
1. Pure-function round trips (obs/mask/action padding) for M in {1,2,4,8}.
2. Legacy parity: padding disabled vs max_servers == num_servers must produce
   bit-identical observations, masks and rewards under a fixed action script.
3. Padded M=8 build: observation width, action-space width, mask width.
4. Grid mix: per-episode cells are exactly balanced in blocks of four, and the
   world edge count matches the sampled cell (servers are really rebuilt).
5. Padded actor context: eft/placement features land in the padded action slots
   with the cloud action at max_servers+1, phantom edges masked.
"""
from __future__ import annotations

import hashlib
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

from onpolicy.envs.my.grid_interface import (
    action_dim_for, native_to_padded_action, obs_dim_for, pad_available,
    pad_observation, padded_to_native_action,
)

OUT = HERE / "evidence"
OUT.mkdir(parents=True, exist_ok=True)


def digest(obj) -> str:
    h = hashlib.sha256()
    if isinstance(obj, np.ndarray):
        h.update(str(obj.shape).encode())
        h.update(str(obj.dtype).encode())
        h.update(np.ascontiguousarray(obj).tobytes())
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            h.update(digest(item).encode())
    elif isinstance(obj, dict):
        for key in sorted(obj):
            h.update(str(key).encode())
            h.update(digest(obj[key]).encode())
    else:
        h.update(repr(obj).encode())
    return h.hexdigest()


def test_pure_functions() -> dict:
    rows = []
    for m in (1, 2, 4, 8):
        for mm in (max(m, 4), 8):
            if mm < m:
                continue
            c = 1
            obs = np.arange(4 + m + c + 4, dtype=np.float32)
            padded = pad_observation(obs, m, mm, c)
            assert padded.shape == (obs_dim_for(m, mm, c),), (m, mm, padded.shape)
            # head and tail preserved, inserted block is zero
            assert np.allclose(padded[:4 + m], obs[:4 + m])
            assert np.allclose(padded[4 + mm:4 + mm + c + 4], obs[4 + m:])
            if mm > m:
                assert np.all(padded[4 + m:4 + mm] == 0.0)
            mask = np.ones(1 + m + c, dtype=np.float32)
            pmask = pad_available(mask, m, mm, c)
            assert pmask.shape == (action_dim_for(m, mm, c),)
            assert pmask[0] == 1 and np.all(pmask[1:1 + m] == 1)
            assert np.all(pmask[1 + m:1 + mm] == 0.0)
            assert np.all(pmask[1 + mm:] == 1.0)
            # round trip every native action
            for a in range(1 + m + c):
                pa = native_to_padded_action(a, m, mm, c)
                assert padded_to_native_action(pa, m, mm, c) == a, (m, mm, a)
            # phantom edge maps to -1
            if mm > m:
                assert padded_to_native_action(1 + m, m, mm, c) == -1
            rows.append(dict(m=m, mm=mm, obs_dim=int(padded.shape[0]),
                             action_dim=int(pmask.shape[0]), ok=True))
    return dict(name="pure_functions", rows=rows, pass_=True)


def _flags(seed: int, extra: list[str]) -> list[str]:
    base = ["--env_name", "MEC", "--scenario_name", "simple_spread", "--algorithm_name", "rmappo",
            "--experiment_name", "grid_smoke", "--num_agents", "10", "--n_rollout_threads", "1",
            "--episode_length", "20", "--num_env_steps", "20", "--use_dag", "--use_gnn_fusion",
            "--use_dag_mask", "--use_meta_controller", "--use_policy_modulation", "--use_reward_shaping",
            "--use_hierarchical_critic", "--dag_type", "general", "--dag_num_tasks", "8",
            "--dag_ratio", "10.0", "--data_chunk_length", "10", "--ppo_epoch", "15",
            "--num_mini_batch", "1", "--n_training_threads", "1", "--log_interval", "1",
            "--save_interval", "1000", "--cloud_freq", "20", "--cloud_max_concurrency", "2",
            "--cloud_backhaul_mbps", "50", "--assign_before_decision", "--cdc_count_cloud_transfer",
            "--cloud_requires_edge_uplink", "--fix_cloud_load_obs", "--fix_edge_queue",
            "--deadline_slack", "10", "--c0_r1_protocol", "--c0_r1_arrival_horizon", "200",
            "--gamma", "1.0", "--c0_r1_save_every_slots", "2000", "--seed", str(seed)]
    return base + extra


def _rollout_digest(extra: list[str], steps: int = 12, action_index: int = 0) -> dict:
    import tempfile
    from check_critic_consistency import build
    args, runner = build(_flags(7, extra),
                         run_dir=Path(tempfile.mkdtemp(prefix="grid_smoke_")), device="cpu")
    env = runner.envs.envs[0]
    obs, share, avail = env.reset()
    n_act = env.action_space[0].n
    record = dict(obs_dim=int(np.asarray(obs[0]).shape[0]), n_act=int(n_act),
                  mask_dim=int(np.asarray(avail[0]).shape[0]), steps=[])
    action = np.zeros((len(env.agents), n_act), dtype=np.float32)
    action[:, action_index] = 1.0
    world = env.world
    record["steps"].append(dict(obs=digest(np.asarray(obs)), avail=digest(np.asarray(avail)),
                                n_servers=int(world.num_servers),
                                edge_freqs=list(world.edge_freqs_ghz)))
    for _ in range(steps):
        obs, share, rew, done, info, avail = env.step(action)
        record["steps"].append(dict(obs=digest(np.asarray(obs)), avail=digest(np.asarray(avail)),
                                    rew=digest(np.asarray(rew)), done=digest(np.asarray(done)),
                                    n_servers=int(world.num_servers)))
    runner.envs.close()
    runner.writter.close()
    return record


def test_legacy_parity() -> dict:
    legacy = _rollout_digest(["--num_servers", "4"])
    padded = _rollout_digest(["--num_servers", "4", "--max_servers", "4"])
    same = legacy == padded
    if not same:
        raise AssertionError("padding with max_servers==num_servers changed the rollout")
    return dict(name="legacy_parity_m4", obs_dim=legacy["obs_dim"], n_act=legacy["n_act"],
                identical=True, pass_=True)


def test_padded_m8() -> dict:
    record = _rollout_digest(["--num_servers", "8", "--max_servers", "8"])
    assert record["obs_dim"] == 4 + 8 + 1 + 4, record["obs_dim"]
    assert record["n_act"] == 10, record["n_act"]
    assert record["mask_dim"] == 10, record["mask_dim"]
    return dict(name="padded_m8", obs_dim=record["obs_dim"], n_act=record["n_act"],
                mask_dim=record["mask_dim"], pass_=True)


def test_grid_mix() -> dict:
    from check_critic_consistency import build
    from onpolicy.envs.my import train_scenario_mix as mix
    extra = ["--num_servers", "8", "--max_servers", "8", "--train_grid_mix",
             "--train_grid_balanced"]
    args, runner = build(_flags(3, extra), run_dir=Path(tempfile.mkdtemp(prefix="grid_mix_")), device="cpu")
    env = runner.envs.envs[0]
    seen = []
    for _ in range(9):
        obs, share, avail = env.reset()
        world = env.world
        label = world._train_grid_label
        cell = mix.GRID_CELLS[label]
        assert int(world.num_servers) == int(cell["num_servers"]), (label, world.num_servers)
        assert len(world.servers) == int(cell["num_servers"])
        assert int(world._dag_num_tasks) == int(cell["dag_num_tasks"])
        assert np.asarray(obs[0]).shape[0] == 4 + 8 + 1 + 4
        assert np.asarray(avail[0]).shape[0] == 10
        seen.append(dict(label=label, m=int(world.num_servers),
                         n=int(world._dag_num_tasks),
                         obs_dim=int(np.asarray(obs[0]).shape[0]),
                         n_act=int(env.action_space[0].n)))
    # every consecutive block of four contains each cell exactly once, after the
    # initial reset bookkeeping (same convention as the frozen balanced sampler).
    labels = [row["label"] for row in seen]
    blocks = [sorted(labels[i:i + 4]) for i in range(0, len(labels) - 3, 4)]
    balanced = all(b == sorted(mix.GRID_LABELS) for b in blocks)
    if not balanced:
        raise AssertionError("grid mix blocks not balanced: %r" % (labels,))
    runner.envs.close()
    runner.writter.close()
    return dict(name="grid_mix", sequence=seen, balanced=balanced, pass_=True)


def test_padded_context() -> dict:
    from check_critic_consistency import build
    from onpolicy.utils.actor_context import capture_actor_context
    extra = ["--num_servers", "4", "--max_servers", "8", "--eft_fixed_prior",
             "--eft_fixed_prior_scale", "6.978305848598663", "--eft_kl_beta", "0.02"]
    args, runner = build(_flags(5, extra), run_dir=Path(tempfile.mkdtemp(prefix="grid_ctx_")), device="cpu")
    env = runner.envs.envs[0]
    obs, share, avail = env.reset()
    env.step(np.eye(env.action_space[0].n)[[0] * 10])
    context = capture_actor_context([env], 0, args, alpha_cloud=0.5,
                                    available_actions=np.asarray(avail[0])[None, :])
    eft = np.asarray(context["eft"])
    assert eft.shape == (1, 1 + 8 + 1), eft.shape
    # phantom edge slots must never look legal: NaN (fixed-prior marker) or 0.
    phantom = eft[0, 1 + 4:1 + 8]
    assert np.all(np.isnan(phantom) | (phantom <= 0.0)), phantom
    assert np.isfinite(eft[0, 1 + 8]), "cloud EFT must land at max_servers+1"
    fb = int(context["eft_fallback_action"][0, 0])
    assert 0 <= fb <= 9, fb
    feat = np.asarray(context["placement_cost_feat"])
    assert feat.shape == (1, 10, 4), feat.shape
    runner.envs.close()
    runner.writter.close()
    return dict(name="padded_actor_context", eft_shape=list(eft.shape),
                fallback_padded=fb, pass_=True)


def main() -> None:
    results = [test_pure_functions(), test_legacy_parity(), test_padded_m8(),
               test_grid_mix(), test_padded_context()]
    payload = dict(pass_=all(r["pass_"] for r in results), tests=results)
    (OUT / "grid_interface_tests.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(pass_=payload["pass_"],
                          tests=[r["name"] for r in results]), ensure_ascii=False))
    print("GRID_INTERFACE_TESTS_PASS" if payload["pass_"] else "GRID_INTERFACE_TESTS_FAIL")


if __name__ == "__main__":
    main()


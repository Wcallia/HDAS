#!/usr/bin/env python
"""H-DAS revision check (round-2 R1-4): rollout vs update GRC consistency.

Builds the MEC env + MECRunner exactly as train_my.py does, runs one short
rollout (episode_length steps), and then re-evaluates the stored buffer:

  (a) feed the stored minibatches from the buffer generator used in training
      (recurrent / feed-forward) through policy.evaluate_actions(...)
  (b) recompute per-step values with policy.get_values(...) (bootstrap path)

and asserts |V_collect - V_recomputed| <= tol for every stored state.  Both
recomputations are done in eval mode (dropout off) and before any parameter
update, so any difference can only come from inconsistent critic inputs.

Usage (from code/current):
  python tools/check_critic_consistency.py [--num_servers 4] [--episode_length 50]
         [--legacy_region_grouping]   # shows the pre-revision mismatch
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Optional logging deps are irrelevant here; stub them if missing.
for _m in ("wandb", "setproctitle"):
    try:
        __import__(_m)
    except ImportError:
        stub = types.ModuleType(_m)
        stub.run = None
        stub.log = lambda *a, **k: None
        stub.setproctitle = lambda *a, **k: None
        sys.modules[_m] = stub

import numpy as np
import torch


def build(argv, run_dir=None, device="cpu"):
    from onpolicy.config import get_config
    sys.path.insert(0, os.path.join(ROOT, "onpolicy", "scripts", "train"))
    import train_my
    parser = get_config()
    parser.add_argument("--tol", type=float, default=1e-5)
    base = ["--env_name", "MEC", "--scenario_name", "simple_spread", "--algorithm_name", "rmappo",
            "--experiment_name", "consistency_check", "--num_agents", "10", "--n_rollout_threads", "1",
            "--episode_length", "50", "--num_env_steps", "50", "--use_dag", "--use_gnn_fusion",
            "--use_dag_mask", "--use_meta_controller", "--use_policy_modulation", "--use_reward_shaping",
            "--use_hierarchical_critic", "--dag_ratio", "10.0", "--seed", "1"]
    args = train_my.parse_args(base + argv, parser)
    args.use_recurrent_policy = not getattr(args, 'no_temporal_encoder', False)
    args.use_naive_recurrent_policy = False
    args.use_wandb = False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    torch.set_num_threads(1)
    envs = train_my.make_train_env(args)
    from pathlib import Path
    import tempfile
    run_dir = Path(run_dir) if run_dir is not None else Path(tempfile.mkdtemp(prefix="hdas_cc_"))
    from onpolicy.runner.separated.my_runner import MECRunner
    runner = MECRunner({"all_args": args, "envs": envs, "eval_envs": None,
                        "num_agents": args.num_agents, "device": torch.device(device), "run_dir": run_dir})
    return args, runner


def rollout(runner):
    runner.warmup()
    for step in range(runner.episode_length):
        alpha_cloud = getattr(runner.all_args, 'fixed_alpha_cloud', None)
        if runner.meta_controller is not None:
            try:
                meta_state = runner.meta_controller.build_meta_state(runner.envs.envs[0].world)
                alpha_cloud, _ = runner.meta_controller.get_action(meta_state)
            except Exception:
                pass
        values, actions, logp, rnn, rnn_c, actions_env = runner.collect(step, alpha_cloud)
        obs, share_obs, rewards, dones, infos, avail = runner.envs.step(actions_env)
        runner.insert((obs, share_obs, rewards, dones, infos, avail, values, actions, logp, rnn, rnn_c))
    runner._store_region_slots(runner.episode_length)


@torch.no_grad()
def check(runner, tol):
    worst_eval, worst_getv, n = 0.0, 0.0, 0
    worst_logp = 0.0
    fallback_count = 0
    for agent_id in range(runner.num_agents):
        tr = runner.trainer[agent_id]
        buf = runner.buffer[agent_id]
        tr.prep_rollout()  # eval mode: dropout off
        buf._yield_critic_extra = True
        buf.update_factor(np.ones((runner.episode_length, runner.n_rollout_threads, 1), dtype=np.float32))
        adv = buf.returns[:-1] - buf.value_preds[:-1]
        if tr._use_recurrent_policy:
            gen = buf.recurrent_generator(adv, tr.num_mini_batch, tr.data_chunk_length)
        elif tr._use_naive_recurrent:
            gen = buf.naive_recurrent_generator(adv, tr.num_mini_batch)
        else:
            gen = buf.feed_forward_generator(adv, tr.num_mini_batch)
        for sample in gen:
            extra = sample[-1] if isinstance(sample[-1], dict) else {}
            extra = {k: v for k, v in extra.items() if v is not None}
            (share_obs_b, obs_b, rnn_b, rnn_c_b, act_b, vpred_b, _ret, masks_b, act_m_b, _olp, _adv,
             avail_b) = sample[:12]
            v, lp, _ = tr.policy.evaluate_actions(share_obs_b, obs_b, rnn_b, rnn_c_b, act_b, masks_b,
                                                 avail_b, act_m_b, **extra)
            worst_logp = max(worst_logp, float(np.abs(lp.cpu().numpy() - _olp).max()))
            d = np.abs(v.cpu().numpy() - vpred_b).max()
            worst_eval = max(worst_eval, float(d))
            n += vpred_b.shape[0]
        buf._yield_critic_extra = False
        # bootstrap path: get_values on every stored state with its own grouping
        for t in range(runner.episode_length):
            kw = {}
            if buf.region_slots is not None:
                kw['region_slots'] = buf.region_slots[t]
            elif getattr(runner.all_args, 'legacy_region_grouping', False):
                kw = {}
            v = tr.policy.get_values(buf.share_obs[t], buf.rnn_states_critic[t], buf.masks[t], **kw)
            worst_getv = max(worst_getv, float(np.abs(v.cpu().numpy() - buf.value_preds[t]).max()))
    if getattr(runner.all_args, 'legacy_region_grouping', False):
        w = runner.envs.envs[0].world
        print("[info] legacy mode: pending_server_id values at end of rollout:",
              [getattr(a, 'pending_server_id', 'n/a') for a in w.agents])
    for a in runner.envs.envs[0].world.agents:
        if getattr(a, 'last_fallback_action', None):
            fallback_count += 1
    return worst_eval, worst_getv, n, fallback_count, worst_logp


def main():
    args, runner = build(sys.argv[1:])
    rollout(runner)
    worst_eval, worst_getv, n, fb, worst_logp = check(runner, args.tol)
    buf = runner.buffer[0]
    slots = buf.region_slots
    print("=== H-DAS GRC consistency check ===")
    print(f"num_servers={args.num_servers} num_agents={args.num_agents} episode_length={args.episode_length} "
          f"legacy_region_grouping={getattr(args, 'legacy_region_grouping', False)} "
          f"regional_cap={getattr(runner.trainer[0].policy.critic, 'regional_cap', None)}")
    if slots is not None:
        covered = [(slots[t, 0] >= 0).sum() for t in range(slots.shape[0])]
        print(f"region_slots shape={slots.shape}; agents covered per step min/max = {min(covered)}/{max(covered)}")
        print(f"example slots t=0 env=0: {slots[0, 0].tolist()}")
    print(f"evaluated samples={n}")
    print(f"max |V_collect - V_evaluate_actions| = {worst_eval:.3e}")
    print(f"max |V_collect - V_get_values|       = {worst_getv:.3e}")
    print(f"max |logp_collect - logp_evaluate_actions| = {worst_logp:.3e} "
          f"(stored actor context)")
    print(f"[info] IMRs whose last action was repaired by least-violating fallback (env0, last step): {fb}")
    ok = worst_eval <= args.tol and worst_getv <= args.tol and worst_logp <= args.tol
    print("RESULT:", "PASS" if ok else "FAIL", f"(tol={args.tol})")
    runner.envs.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

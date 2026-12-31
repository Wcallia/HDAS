#!/usr/bin/env python
"""Train Adapted MADQN under HDAS setting A (shared env with H-DAS: 1 cloud, obs 13, action 6)."""
from __future__ import annotations
import argparse, csv, json, os, random, sys, time, types
from pathlib import Path
from typing import Any, Dict, List
import numpy as np, torch

ONPOLICY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ONPOLICY_ROOT))

def _stubs():
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    sys.modules["wandb"].init = lambda **k: types.SimpleNamespace(dir=".", finish=lambda: None)
    sys.modules["wandb"].log = lambda *a, **k: None
    sys.modules["wandb"].finish = lambda: None
    setproctitle = types.ModuleType("setproctitle"); setproctitle.setproctitle = lambda *a, **k: None
    sys.modules.setdefault("setproctitle", setproctitle)
    try:
        import gym as g; sys.modules.setdefault("gym", g)
    except Exception: pass

def main():
    _stubs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num_env_steps", type=int, default=24000)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--env_flags", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--preset", default=None)
    cli = ap.parse_args()
    if cli.preset:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools')); from presets import expand
        cli.env_flags = expand(cli.preset, cli.env_flags)
    cli.output.mkdir(parents=True, exist_ok=False)

    from onpolicy.config import get_config
    from onpolicy.scripts.train import train_my
    from onpolicy.algorithms.adapted_madqn import AdaptedMADQNConfig, AdaptedMADQNTrainer
    from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer, JointTransition

    parser = get_config()
    train_args = [
        "--env_name","MEC","--algorithm_name","rmappo","--experiment_name","adapted_madqn_settingA",
        "--scenario_name","simple_spread","--num_agents","10","--num_servers","4","--num_clouds","1",
        "--n_rollout_threads","1","--n_training_threads","1","--episode_length","200",
        "--num_env_steps",str(cli.num_env_steps),"--log_interval","1","--save_interval","1000",
        "--use_dag","--dag_type","general","--dag_ratio","10.0","--seed",str(cli.seed),
        "--no_gnn_fusion","--no_dag_mask","--no_policy_modulation","--no_reward_shaping",
        "--no_hierarchical_critic","--no_meta_controller","--fixed_alpha_cloud","0.5",
    ] + (cli.env_flags.split() if cli.env_flags else [])
    args = train_my.parse_args(train_args, parser)
    setattr(args, "use_load_mask", False)

    # build env via train_my helpers
    envs = train_my.make_train_env(args)
    env = envs.envs[0]
    obs_dim = int(np.prod(env.observation_space[0].shape))
    action_dim = int(env.action_space[0].n)
    assert obs_dim in (13, 24) and action_dim == 6 and args.num_clouds == 1, (obs_dim, action_dim, args.num_clouds)

    cfg = AdaptedMADQNConfig(num_agents=10, obs_dim=obs_dim, action_dim=action_dim, num_clouds=1,
                             epsilon_decay_steps=cli.num_env_steps)
    trainer = AdaptedMADQNTrainer(cfg, device=cli.device)
    buf = JointReplayBuffer(capacity=10000, num_agents=10, obs_dim=obs_dim, action_dim=action_dim)
    rng = np.random.default_rng(cli.seed)
    obs, share, avail = envs.reset()
    # obs shape (n_threads, n_agents, obs_dim)
    obs = np.asarray(obs[0], dtype=np.float32)
    avail = np.asarray(avail[0], dtype=np.float32)
    ep_ret = 0.0; rows=[]
    for t in range(cli.num_env_steps):
        actions = trainer.act(obs, avail, t, rng)
        onehot = [[np.eye(action_dim, dtype=np.float32)[int(a)] for a in actions]]
        next_obs, _, rewards, dones, infos, next_avail = envs.step(onehot)
        next_obs = np.asarray(next_obs[0], dtype=np.float32)
        next_avail = np.asarray(next_avail[0], dtype=np.float32)
        rew = np.asarray(rewards[0], dtype=np.float32).reshape(10)
        done = np.asarray(dones[0], dtype=np.float32).reshape(10)
        buf.push(JointTransition(obs=obs, actions=actions.astype(np.int64), rewards=rew,
                                next_obs=next_obs, dones=done, truncated=np.zeros(10, np.float32),
                                available_actions=avail, next_available_actions=next_avail))
        ep_ret += float(rew.mean())
        if len(buf) >= 256:
            batch = buf.sample(64, torch.device(cli.device))
            trainer.train_on_batch(batch)
        obs, avail = next_obs, next_avail
        if bool(np.all(done)) or (t + 1) % 200 == 0:
            rows.append(dict(step=t+1, ep_ret=ep_ret)); ep_ret = 0.0
            if (t+1) % 2000 == 0:
                print("MADQN_PROGRESS", json.dumps(rows[-1]), flush=True)
    # save
    models = cli.output / "models"; models.mkdir()
    torch.save({f"q{i}": n.state_dict() for i,n in enumerate(trainer.q_networks)}, models / "madqn.pt")
    (cli.output / "training.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    manifest = dict(case="adapted_madqn", seed=cli.seed, steps=cli.num_env_steps, env_flags=cli.env_flags,
                    obs_dim=obs_dim, action_dim=action_dim, num_clouds=int(args.num_clouds))
    (cli.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (cli.output / "complete.json").write_text(json.dumps(dict(ok=True), indent=2), encoding="utf-8")
    envs.close(); print("MADQN_DONE", cli.output)



def evaluate_checkpoint(output: Path, env_flags: str, device: str = "cpu", eval_episodes: int = 5, evaluation_dirname: str = "evaluation", workflow_trace_dir: str = "", eval_seed_base: int = 10001):
    """Evaluate a trained Adapted MADQN checkpoint under the revision fixed-cohort protocol."""
    import math, random
    from onpolicy.config import get_config
    from onpolicy.scripts.train import train_my
    from onpolicy.algorithms.adapted_madqn import AdaptedMADQNConfig, AdaptedMADQNTrainer
    from onpolicy.envs.my.MY_env import MECEnv
    # reuse revision_experiment helpers
    sys.path.insert(0, str(ONPOLICY_ROOT / "tools"))
    from revision_experiment import workflow_record, dump, config_flags

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    seed = int(manifest["seed"])
    parser = get_config()
    train_args = [
        "--env_name","MEC","--algorithm_name","rmappo","--experiment_name","madqn_eval",
        "--scenario_name","simple_spread","--num_agents","10","--num_servers","4","--num_clouds","1",
        "--n_rollout_threads","1","--episode_length","200","--num_env_steps","200",
        "--use_dag","--dag_type","general","--dag_ratio","10.0","--dag_num_tasks","8","--seed",str(seed),
        "--no_gnn_fusion","--no_dag_mask","--no_policy_modulation","--no_reward_shaping",
        "--no_hierarchical_critic","--no_meta_controller","--fixed_alpha_cloud","0.5",
    ] + (env_flags.split() if env_flags else [])
    args = train_my.parse_args(train_args, parser)
    if workflow_trace_dir:
        args.workflow_trace_dir = str(workflow_trace_dir)
    setattr(args, "use_load_mask", False)
    evaluation_dir = output / evaluation_dirname; evaluation_dir.mkdir(parents=True, exist_ok=False)
    test_seeds = tuple(range(int(eval_seed_base), int(eval_seed_base) + int(eval_episodes)))
    state = torch.load(output / "models" / "madqn.pt", map_location=device, weights_only=True)
    action_dim = int(manifest.get("action_dim", 6))
    cfg = AdaptedMADQNConfig(num_agents=10, obs_dim=int(manifest.get("obs_dim", 13)),
                            action_dim=action_dim, num_clouds=1,
                            num_servers=int(manifest.get("interface_num_servers", 4)),
                            max_servers=int(manifest.get("max_servers", 0)))
    trainer = AdaptedMADQNTrainer(cfg, device=device)
    for i, net in enumerate(trainer.q_networks):
        net.load_state_dict(state[f"q{i}"]); net.eval()
    all_records=[]; episodes=[]
    for test_seed in test_seeds:
        random.seed(test_seed); np.random.seed(test_seed); torch.manual_seed(test_seed)
        env = MECEnv(args); world = env.world
        original = world._generate_dag_workflows
        env.seed(test_seed)
        admitted={}
        if workflow_trace_dir:
            from onpolicy.envs.my.workflow_trace import install_trace_replay
            install_trace_replay(world, workflow_trace_dir, test_seed)
            _tr_gen = world._generate_dag_workflows
            def generate():
                _tr_gen(); admitted.update(world.workflow_manager.active_workflows)
            world._generate_dag_workflows = generate
        else:
            arrival_py = random.Random(test_seed+900000).getstate()
            arrival_np = np.random.RandomState(test_seed+900000).get_state()
            def generate():
                nonlocal arrival_py, arrival_np
                if world.time > 200: return
                sp,sn = random.getstate(), np.random.get_state()
                random.setstate(arrival_py); np.random.set_state(arrival_np)
                original(); arrival_py, arrival_np = random.getstate(), np.random.get_state()
                random.setstate(sp); np.random.set_state(sn)
                admitted.update(world.workflow_manager.active_workflows)
            world._generate_dag_workflows = generate
        obs,_,available = env.reset()
        actions_log=[]; end_slot=200
        for slot in range(1,2001):
            obs_arr=np.asarray(obs,dtype=np.float32); avail_arr=np.asarray(available,dtype=np.float32)
            with torch.no_grad():
                chosen=[]
                for aid,q in enumerate(trainer.q_networks):
                    valid=np.flatnonzero(avail_arr[aid]>0)
                    qv=q(torch.as_tensor(obs_arr[aid],dtype=torch.float32,device=device).unsqueeze(0))[0]
                    qv=qv.masked_fill(torch.as_tensor(avail_arr[aid]<=0,dtype=torch.bool,device=device), -torch.inf)
                    chosen.append(int(torch.argmax(qv).item()) if valid.size else 0)
            onehot=[np.eye(action_dim,dtype=np.float32)[a] for a in chosen]
            obs,_,rewards,dones,infos,available=env.step(onehot)
            actions_log.append(dict(slot=slot,actions=chosen,alpha_cloud=None,
                action_selection="deterministic_argmax"))
            if slot==200:
                end_slot=max(200, max((math.ceil((wf.create_time+wf.deadline)/world.slot_time) for wf in admitted.values()), default=200)+1)
            if slot>=end_slot: break
        cloud_ids=tuple(int(c.id) for c in world.clouds)
        count_ct=bool(getattr(args,"cdc_count_cloud_transfer",False))
        records=[dict(test_seed=test_seed,**workflow_record(wf, world.time*world.slot_time, cloud_ids, count_ct)) for wf in admitted.values()]
        all_records.extend(records)
        with (evaluation_dir/f"actions_seed{test_seed}.jsonl").open("w",encoding="utf-8") as f:
            for row in actions_log: f.write(json.dumps(row)+"\n")
        if getattr(world, "_assignment_log", None) is not None:
            with (evaluation_dir/f"assignments_seed{test_seed}.jsonl").open("w",encoding="utf-8") as f:
                for row in world._assignment_log: f.write(json.dumps(row)+"\n")
        if getattr(world, "_decision_log", None) is not None:
            with (evaluation_dir/f"decisions_seed{test_seed}.jsonl").open("w",encoding="utf-8") as f:
                for row in world._decision_log: f.write(json.dumps(row)+"\n")

        if getattr(world, "_reward_comp_log", None) is not None:
            with (evaluation_dir/f"reward_comp_seed{test_seed}.jsonl").open("w",encoding="utf-8") as f:
                for row in world._reward_comp_log: f.write(json.dumps(row)+"\n")
            _rt=_rw=_rs=_tot=_cpen=0.0; _nwf=0
            for row in world._reward_comp_log:
                _rt+=float(row["r_task"]); _rw+=float(row["r_workflow"]); _rs+=float(row["r_system"])
                _tot+=float(row["r_total"]); _cpen+=float(row.get("cloud_cost_penalty") or 0.0)
                if row.get("has_workflow_terminal"): _nwf+=1
            (evaluation_dir/f"reward_totals_seed{test_seed}.json").write_text(json.dumps({
                "test_seed":int(test_seed),"sum_r_task":_rt,"sum_r_workflow_raw":_rw,"sum_r_system":_rs,
                "sum_cloud_cost_penalty":_cpen,"sum_r_total":_tot,"n_workflow_terminal_events":_nwf,
                "n_agent_steps":len(world._reward_comp_log)}),encoding="utf-8")

        if getattr(world, "_exo_log", None) is not None:
            with (evaluation_dir/f"exo_seed{test_seed}.jsonl").open("w",encoding="utf-8") as f:
                for row in world._exo_log: f.write(json.dumps(row)+"\n")
            import hashlib as _hl
            _hs=[row.get("hash16") for row in world._exo_log]
            (evaluation_dir/f"exo_hashes_seed{test_seed}.json").write_text(json.dumps({"test_seed":int(test_seed),"n_slots":len(_hs),"hashes":_hs,"trail_sha256":_hl.sha256("".join(_hs).encode()).hexdigest()}),encoding="utf-8")
        completed=[r for r in records if r["completed"]]
        n_failed=sum(1 for r in records if r.get("status")=="failed")
        n_late=sum(1 for r in records if r.get("completed") and not r.get("success") and r.get("status")!="failed")
        n_unfin=sum(1 for r in records if (not r.get("completed")) and r.get("status")!="failed")
        _exo_p=evaluation_dir/f"exo_hashes_seed{test_seed}.json"
        _exo_sha=json.loads(_exo_p.read_text(encoding="utf-8")).get("trail_sha256") if _exo_p.is_file() else None
        episodes.append(dict(test_seed=test_seed,arrived=len(records),admitted=len(records),
            completed=len(completed),success=sum(r["success"] for r in records),
            late=n_late,failed=n_failed,unfinished=n_unfin,
            WSR=100.0*sum(r["success"] for r in records)/max(len(records),1),
            AMS=(float(sum(r["makespan"] for r in completed)/len(completed)) if completed else None),
            CDC=(float(sum(r["cdc_kb"] for r in completed)/len(completed)) if completed else None),
            final_slot=world.time,exo_trail_sha256=_exo_sha))
        world._generate_dag_workflows=original; env.close()
    with (evaluation_dir/"workflows.jsonl").open("w",encoding="utf-8") as f:
        for row in all_records: f.write(json.dumps(row, allow_nan=False)+"\n")
    completed=[r for r in all_records if r["completed"]]
    summary=dict(case="adapted_madqn",action_selection="deterministic_argmax",training_seed=seed,training_steps=manifest["steps"],
        independent_training_replicates=1,test_episodes=len(test_seeds),admitted=len(all_records),
        completed=len(completed),successful=sum(r["success"] for r in all_records),
        failed=sum(r["status"]=="failed" for r in all_records),
        unfinished=sum(not r["completed"] and r["status"]!="failed" for r in all_records),
        WSR=100*sum(r["success"] for r in all_records)/max(len(all_records),1),
        AMS=float(np.mean([r["makespan"] for r in completed])) if completed else None,
        CDC=float(np.mean([r["cdc_kb"] for r in completed])) if completed else None,
        episodes=episodes)
    counts=np.zeros(action_dim); tot=0
    for ts in test_seeds:
        for line in open(evaluation_dir/f"actions_seed{ts}.jsonl",encoding="utf-8"):
            row=json.loads(line)
            for a in row["actions"]: counts[a]+=1; tot+=1
    summary["action_distribution_pct"]={str(i):100*counts[i]/max(tot,1) for i in range(action_dim)}
    dump(evaluation_dir/"summary.json", summary)
    print("EVALUATION", json.dumps({k:summary[k] for k in ("WSR","AMS","CDC")}), flush=True)



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train","evaluate"])
    # re-parse by injecting argv
    mode = sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in ("train","evaluate") else "train"
    if mode == "evaluate":
        # rebuild parser for evaluate
        p=argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("--output",type=Path,required=True); p.add_argument("--env_flags",default=""); p.add_argument("--device",default="cpu"); p.add_argument("--preset",default=None); p.add_argument("--eval_episodes",type=int,default=5); p.add_argument("--evaluation_dirname",default="evaluation"); p.add_argument("--workflow_trace_dir",default=""); p.add_argument("--eval_seed_base",type=int,default=10001)
        a=p.parse_args()
        if a.preset:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools")); from presets import expand; a.env_flags = expand(a.preset, a.env_flags)
        evaluate_checkpoint(a.output, a.env_flags, a.device, a.eval_episodes, a.evaluation_dirname, workflow_trace_dir=a.workflow_trace_dir, eval_seed_base=a.eval_seed_base)
    else:
        # strip leading mode if present
        if sys.argv[1:2]==["train"]: sys.argv.pop(1)
        main()

"""Adapted MADQN's opt-in C0-R1 path. No changes to C0 physics or DQN model.

One joint replay transition per world slot. The team's scalar reward is
broadcast to the ten independent Q targets and counted ONCE in reporting.
N is locked at slot 200 using the accepted de8cef3 helper; earlier successes
are deferred until then, with no future information in policy observations.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, fields
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import check_critic_consistency  # repo path, optional logger dependency handling
import numpy as np
import torch
from onpolicy.config import get_config
from onpolicy.scripts.train.train_my import parse_args
from onpolicy.envs.my.MY_env import MECEnv
from onpolicy.envs.my.core import MecWorld
from onpolicy.envs.my.c0_r1_protocol import is_episode_done
from onpolicy.algorithms.adapted_madqn import AdaptedMADQNConfig, AdaptedMADQNTrainer
from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer, JointTransition
from presets import PRESETS
from revision_experiment import workflow_record

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
OLD_DATA = PROJECT/'data/revision_runs_20261024'
TRACE = OLD_DATA/'frozen_traces/settingC_10041-10060'
CHECKPOINTS = (4000,8000,12000,16000,20000,24000)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {str(p.relative_to(ROOT)):sha(p) for folder in ('onpolicy','tools')
            for p in (ROOT/folder).rglob('*.py')}


def make_args(seed, protocol=True):
    flags = ['--env_name','MEC','--scenario_name','simple_spread','--algorithm_name','rmappo',
        '--num_agents','10','--num_servers','4','--num_clouds','1','--episode_length','200',
        '--n_rollout_threads','1','--n_training_threads','1','--num_env_steps','24000',
        '--use_dag','--dag_ratio','10.0','--dag_type','general','--dag_num_tasks','8','--seed',str(seed),
        '--no_gnn_fusion','--no_dag_mask','--no_policy_modulation','--no_reward_shaping',
        '--no_hierarchical_critic','--no_meta_controller','--fixed_alpha_cloud','0.5'] + PRESETS['settingC'].split()
    if protocol:
        flags += ['--c0_r1_protocol','--c0_r1_arrival_horizon','200','--gamma','1.0']
    args = parse_args(flags,get_config())
    args.use_wandb = False
    assert not args.workflow_trace_dir, 'training must not use the development trace'
    return args, flags


class R1Env:
    """Manual reset preserves the actual terminal next_obs in replay."""
    def __init__(self, args):
        self.args = args
        self.env = MECEnv(args)
        self.world = self.env.world
        self.env.seed(args.seed)
        self.episode = -1

    def reset(self, acceptance_trace_seed=None):
        self.episode += 1
        # Avoid nested generation wrappers accumulating over resets. Same base
        # generator and RNG state as accepted online training; no pre-generation.
        self.world._generate_dag_workflows = MecWorld._generate_dag_workflows.__get__(self.world)
        if acceptance_trace_seed is not None:
            from onpolicy.envs.my.workflow_trace import install_trace_replay
            self.env.seed(acceptance_trace_seed)
            install_trace_replay(self.world,TRACE,acceptance_trace_seed)
        obs, _, avail = self.env.reset()
        self.world._c0_r1_reward_slot = None
        self.world._c0_r1_reward_cache = 0.
        self.world._decision_log, self.world._decision_seen = [], set()
        self.world._assignment_log = []
        self.admitted = {}
        self.stream_return = 0.
        self.reward_events = []
        generate = self.world._generate_dag_workflows
        def tracked_generate():
            generate()
            self.admitted.update(self.world.workflow_manager.active_workflows)
        self.world._generate_dag_workflows = tracked_generate
        return np.asarray(obs,dtype=np.float32), np.asarray(avail,dtype=np.float32)

    def step(self, actions, budget_end=False):
        obs,_,rewards,dones,_,avail = self.env.step(np.eye(6,dtype=np.float32)[actions])
        done = bool(is_episode_done(self.world))
        assert all(bool(d)==done for d in dones), 'env done and R1 helper disagree'
        rewards = np.asarray(rewards,dtype=np.float32).reshape(10)
        assert np.all(rewards==rewards[0]), 'team reward was not broadcast'
        self.stream_return += float(rewards[0])
        info = dict(getattr(self.world,'_c0_r1_reward_info',{}))
        if info.get('issued'):
            self.reward_events.append(dict(slot=self.world.time,**info))
        return (np.asarray(obs,dtype=np.float32), rewards,
                np.full(10,float(done),np.float32),
                np.full(10,float(budget_end and not done),np.float32),
                np.asarray(avail,dtype=np.float32))

    def record(self, complete):
        now = self.world.time*self.world.slot_time
        records = [workflow_record(w,now,tuple(c.id for c in self.world.clouds),True) for w in self.admitted.values()]
        successes = sum(r['success'] for r in records)
        n = len(records)
        wsr = successes/max(n,1)
        if complete:
            assert n==len(self.world._c0_r1_admitted_ids)
            assert self.world._c0_r1_N==max(n,1)
            assert abs(self.world._c0_r1_team_return-wsr)<1e-8
            assert abs(self.stream_return-wsr)<1e-5
            assert all(r['create_time']<=200*self.world.slot_time+1e-9 for r in records)
        return dict(episode=self.episode,complete=complete,slots=self.world.time,admitted=n,
            success=successes,wsr=wsr,N=self.world._c0_r1_N,
            team_return=self.world._c0_r1_team_return,replay_reward_sum_once=self.stream_return,
            drain_end_slot=self.world._c0_r1_drain_end_slot,
            late_reward=sum(sum(i['credit'] for i in e['issued']) for e in self.reward_events if e['slot']>200),
            expired_unresolved=sum(not r['completed'] and r['status']!='failed' for r in records),
            workflows=records,reward_events=self.reward_events,
            decisions=self.world._decision_log,assignments=self.world._assignment_log)


def transition(obs, actions, avail, output):
    next_obs,rewards,dones,truncated,next_avail = output
    return JointTransition(obs.copy(),actions.astype(np.int64).copy(),rewards.copy(),next_obs.copy(),
                           dones.copy(),truncated.copy(),avail.copy(),next_avail.copy())


def save_transitions(path, transitions, metadata):
    arrays = {f.name:np.stack([getattr(t,f.name) for t in transitions]) for f in fields(JointTransition)}
    arrays.update({k:np.asarray([r[k] for r in metadata]) for k in metadata[0]})
    np.savez_compressed(path,**arrays)


def train(cli):
    cli.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli.seed)
    args, flags = make_args(cli.seed)
    cfg = AdaptedMADQNConfig(gamma=1.,epsilon_decay_steps=24000)
    trainer = AdaptedMADQNTrainer(cfg,device=cli.device)
    buffer = JointReplayBuffer(10000,10,13,6)
    action_rng = np.random.default_rng(cli.seed)
    replay_rng = np.random.default_rng(cli.seed+3000000)
    env = R1Env(args)
    obs, avail = env.reset()
    manifest = dict(protocol='C0-R1-MADQN',protocol_base='de8cef3',case='adapted_madqn',seed=cli.seed,
        steps=cli.steps,flags=flags,config=vars(args),madqn_config=asdict(cfg),obs_dim=13,action_dim=6,
        device=cli.device,command=[sys.executable]+sys.argv,source_sha256=source_hashes(),
        label='development evidence',development_trace=str(TRACE),training_trace='',
        replay=dict(capacity=10000,warmup=256,batch=64,updates_per_world_slot_after_warmup=1,
                    rng_seed=cli.seed+3000000,reward='broadcast scalar to each independent agent Q target'),
        N_policy='lock at slot 200; defer earlier success credit; never expose N in observations',
        budget_tail='at exact budget: done=0,truncated=1 if episode is incomplete; bootstrap',
        initialization='from scratch',pilot=cli.pilot)
    dump(cli.output/'manifest.json',manifest)
    started = time.perf_counter()
    complete_episodes, accepted_complete, late_reward_total = 0,0,0.
    raw, meta = [], []
    log = (cli.output/'transitions.jsonl').open('w',encoding='utf-8')
    updates = (cli.output/'q_updates.jsonl').open('w',encoding='utf-8')
    ep_log = (cli.output/'episodes.jsonl').open('w',encoding='utf-8')
    last_record = None
    for step in range(1,cli.steps+1):
        selected = trainer.act(obs,avail,step-1,rng=action_rng)
        output = env.step(selected,budget_end=step==cli.steps)
        tr = transition(obs,selected,avail,output)
        buffer.push(tr)
        raw.append(tr)
        slot = int(env.world.time)
        metadata = dict(env_step=step,episode=env.episode,slot=slot)
        meta.append(metadata)
        executed = [env.world._selected_action_index(a) for a in env.world.agents]
        row = dict(**metadata,reward_team=float(tr.rewards[0]),reward_agents=tr.rewards.tolist(),
            done=bool(tr.dones[0]),truncated=bool(tr.truncated[0]),N=env.world._c0_r1_N,
            admitted_so_far=len(env.admitted),issued=getattr(env.world,'_c0_r1_reward_info',{}).get('issued',[]),
            epsilon=trainer.epsilon(step-1),actions=selected.tolist(),post_repair=executed,
            subtask_decisions=[d for d in env.world._decision_log if d['slot']==slot])
        log.write(json.dumps(row,allow_nan=False)+'\n')
        if len(buffer)>=256:
            info = trainer.train_on_batch(buffer.sample(64,cli.device,rng=replay_rng))
            assert all(math.isfinite(v) for v in info.values()), ('nonfinite Q update',step,info)
            updates.write(json.dumps(dict(env_step=step,q_update=trainer.train_steps,**info))+'\n')
        obs, avail = tr.next_obs, tr.next_available_actions
        if tr.dones[0] or step==cli.steps:
            last_record = env.record(bool(tr.dones[0]))
            dump(cli.output/'cohorts'/f'episode_{env.episode:04d}.json',last_record)
            ep_summary = {k:v for k,v in last_record.items() if k not in ('workflows','reward_events','decisions','assignments')}
            ep_summary.update(env_step=step,q_updates=trainer.train_steps)
            ep_log.write(json.dumps(ep_summary)+'\n')
            if tr.dones[0]:
                complete_episodes += 1
                accepted_complete += last_record['admitted']
                late_reward_total += last_record['late_reward']
                if step<cli.steps:
                    obs,avail = env.reset()
        if step%4000==0 or step==cli.steps:
            folder = cli.output/'checkpoints'/f'slots_{step}'
            (folder/'models').mkdir(parents=True)
            torch.save({f'q{i}':net.state_dict() for i,net in enumerate(trainer.q_networks)},folder/'models/madqn.pt')
            torch.save(dict(online=trainer.q_networks.state_dict(),target=trainer.target_networks.state_dict(),
                optimizer=trainer.optimizer.state_dict(),train_steps=trainer.train_steps,
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                action_rng=action_rng.bit_generator.state,replay_rng=replay_rng.bit_generator.state),folder/'training_state.pt')
            dump(folder/'manifest.json',dict(manifest,steps=step))
            dump(folder/'checkpoint.json',dict(env_slots=step,q_updates=trainer.train_steps,
                epsilon_next=trainer.epsilon(step),episodes_completed=complete_episodes,
                admitted=accepted_complete+(last_record['admitted'] if step==cli.steps and not last_record['complete'] else len(env.admitted) if not tr.dones[0] else 0),
                seconds=time.perf_counter()-started,checkpoint_sha256=sha(folder/'models/madqn.pt'),
                restart_scope='network/optimizer/RNG snapshot; environment continuation is not serialized'))
            save_transitions(cli.output/f'replay_transitions_to_{step}.npz',raw,meta)
            raw,meta = [],[]
            for f in (log,updates,ep_log):
                f.flush()
            print('MADQN_R1_CHECKPOINT',json.dumps(read_json(folder/'checkpoint.json')),flush=True)
    for f in (log,updates,ep_log):
        f.close()
    env.env.close()
    accepted_total = accepted_complete+(last_record['admitted'] if not last_record['complete'] else 0)
    summary = dict(env_slots=cli.steps,joint_transitions=cli.steps,agent_transitions=10*cli.steps,
        admitted_workflows=accepted_total,admitted_in_complete_episodes=accepted_complete,
        complete_episodes=complete_episodes,partial_final_episode=not last_record['complete'],
        q_updates=trainer.train_steps,target_synchronizations=trainer.train_steps//cfg.target_update_interval,
        epsilon_first=trainer.epsilon(0),epsilon_last_action=trainer.epsilon(cli.steps-1),
        late_reward_complete_episodes=late_reward_total,seconds=time.perf_counter()-started,
        parameters_finite=all(bool(torch.isfinite(p).all()) for p in trainer.q_networks.parameters()))
    assert trainer.train_steps==max(0,cli.steps-255)
    dump(cli.output/'complete.json',summary)
    print('MADQN_R1_COMPLETE',json.dumps(summary),flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def evaluate(cli):
    from onpolicy.scripts.train.train_adapted_madqn_settingA import evaluate_checkpoint
    torch.set_num_threads(1)
    before = sha(cli.output/'models/madqn.pt')
    evaluate_checkpoint(cli.output,PRESETS['settingC'],cli.device,cli.episodes,cli.evaluation_dir,
                        workflow_trace_dir=str(TRACE),eval_seed_base=10041)
    assert sha(cli.output/'models/madqn.pt')==before
    dump(cli.output/cli.evaluation_dir/'evaluation_manifest.json',dict(command=[sys.executable]+sys.argv,
        protocol='ordinary C0 deterministic development replay',c0_r1_protocol=False,
        checkpoint_sha256=before,checkpoint_unchanged=True,source_sha256=source_hashes(),
        trace_sha256={p.name:sha(p) for p in TRACE.glob('*.json')},optimizer_updates=0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','evaluate'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=[1,2,3],default=1)
    p.add_argument('--steps',type=int,default=24000)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--evaluation-dir',default='evaluation_c0_dev_10041_10060')
    cli = p.parse_args()
    if cli.mode=='train':
        if not cli.pilot:
            assert cli.steps==24000, 'prespecified runs require exactly 24000 slots'
        train(cli)
    else:
        evaluate(cli)


if __name__=='__main__':
    main()

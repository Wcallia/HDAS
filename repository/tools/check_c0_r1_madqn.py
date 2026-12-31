"""Pre-training acceptance of the actual MADQN replay/target path."""
import argparse
import json
import random
from dataclasses import fields
from pathlib import Path
import numpy as np
import torch
from c0_r1_madqn import (R1Env, make_args, transition, save_transitions, dump,
    AdaptedMADQNConfig,AdaptedMADQNTrainer,JointReplayBuffer)


def targets():
    trainer = AdaptedMADQNTrainer(AdaptedMADQNConfig(gamma=1.))
    with torch.no_grad():
        for net in trainer.target_networks:
            for param in net.parameters():
                param.zero_()
            net.net[-1].bias.fill_(2.)
    batch = dict(obs=torch.zeros(3,10,13),next_obs=torch.zeros(3,10,13),
        actions=torch.zeros(3,10,dtype=torch.long),rewards=torch.full((3,10),.25),
        dones=torch.tensor([[0.]*10,[1.]*10,[0.]*10]),
        truncated=torch.tensor([[0.]*10,[0.]*10,[1.]*10]),
        available_actions=torch.ones(3,10,6),next_available_actions=torch.ones(3,10,6))
    result = trainer.compute_loss(batch)
    expected = torch.tensor([2.25,.25,2.25])[:,None].expand(3,10)
    assert torch.equal(result['target_q'],expected)
    return dict(nonterminal=2.25,true_terminal=.25,budget_truncation=2.25,gamma=trainer.config.gamma,
                target_network_max=2.,reward=.25,algorithm='independent masked max-Q DQN')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    cli = p.parse_args()
    cli.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    args,_ = make_args(1)
    env = R1Env(args)
    checks=[]
    for seed in (10041,10042,10043):
        obs,avail = env.reset(acceptance_trace_seed=seed)
        buf = JointReplayBuffer(2000,10,13,6)
        transitions, metadata = [],[]
        while True:
            chosen = np.asarray([5 if a[5]>0 else int(np.flatnonzero(a)[0]) for a in avail])
            out = env.step(chosen)
            t = transition(obs,chosen,avail,out)
            buf.push(t)
            transitions.append(t)
            metadata.append(dict(slot=env.world.time,episode=env.episode))
            obs,avail = t.next_obs,t.next_available_actions
            if env.world.time==200:
                assert not t.dones.any(), 'active cohort was terminated at 200'
                assert not t.truncated.any(), 'arrival boundary is not a replay truncation'
            # Reward normalization metadata must never affect observations.
            actual_N = env.world._c0_r1_N
            before = np.asarray([env.env._get_obs(a) for a in env.world.agents])
            env.world._c0_r1_N = 999999
            after = np.asarray([env.env._get_obs(a) for a in env.world.agents])
            env.world._c0_r1_N = actual_N
            assert np.array_equal(before,after)
            if t.dones[0]:
                break
            assert env.world.time<2000
        record = env.record(True)
        assert record['late_reward']>0
        late_in_buffer = sum(float(t.rewards[0]) for t,m in zip(buf._storage,metadata) if m['slot']>200)
        assert abs(late_in_buffer-record['late_reward'])<1e-6
        assert all(np.all(t.rewards==t.rewards[0]) for t in buf._storage)
        assert all(not t.dones.any() for t in buf._storage[:-1]) and buf._storage[-1].dones.all()
        assert not any(t.truncated.any() for t in buf._storage)
        sampled = buf.sample(len(buf),'cpu',rng=np.random.default_rng(52))
        assert abs(float(sampled['rewards'][:,0].sum())-record['wsr'])<1e-5
        summary = {k:v for k,v in record.items() if k not in ('workflows','reward_events','decisions','assignments')}
        summary.update(trace_seed=seed,late_credit_in_replay=late_in_buffer,observation_dimension=13,
                       action_dimension=6,slot200_done=False,observation_N_invariant=True)
        checks.append(summary)
        dump(cli.output/f'cohort_{seed}.json',record)
        save_transitions(cli.output/f'replay_{seed}.npz',transitions,metadata)
    env.env.close()
    result = dict(PASS=True,protocol_base='de8cef3',reward_team_count_once=True,
        replay_agent_reward='same team scalar broadcast to 10 independent Q targets',
        N='locked at 200; early successes deferred; NOT pre-known at episode start',
        episodes=checks,q_target_checks=targets(),optimizer_updates=0,
        note='Development trace used only for acceptance; no parameter update on these records')
    dump(cli.output/'ACCEPTANCE.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()

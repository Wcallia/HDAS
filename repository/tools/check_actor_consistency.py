import os
"""Check stored rollout inputs against all minibatch paths, including train mode.

No training experiment: one short rollout and one diagnostic PPO update/case.
The diagnostic update also requires nonzero GAT/fusion/regional parameter deltas.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from check_critic_consistency import build, rollout


def run_case(name, flags):
    args, runner = build(['--episode_length', '30', '--data_chunk_length', '10',
                          '--n_rollout_threads', '2', '--n_training_threads', '1'] + flags)
    rollout(runner)
    maxima = {}
    saved_sample = None
    graphs = 0
    for agent_id, (trainer, buf) in enumerate(zip(runner.trainer, runner.buffer)):
        buf._yield_critic_extra = True
        adv = np.random.default_rng(71).normal(size=buf.rewards.shape).astype(np.float32)
        graphs += int(buf.actor_context.get('dag_node_mask', np.zeros(1)).sum())
        for mode in ('eval', 'train'):
            trainer.prep_rollout() if mode == 'eval' else trainer.prep_training()
            for kind in ('feed_forward', 'naive_recurrent', 'recurrent'):
                factory = getattr(buf, kind + '_generator')
                gen = factory(adv, 1, 10) if kind == 'recurrent' else factory(adv, 1)
                for sample in gen:
                    share, obs, rnn, rnn_c, action, value, ret, mask, active, old_lp, _, avail = sample[:12]
                    extra = {k: v for k, v in sample[-1].items() if v is not None}
                    with torch.no_grad():
                        v, lp, _ = trainer.policy.evaluate_actions(share, obs, rnn, rnn_c, action,
                                                                  mask, avail, active, **extra)
                    delta_lp = float(np.max(np.abs(lp.cpu().numpy() - old_lp)))
                    delta_v = float(np.max(np.abs(v.cpu().numpy() - value)))
                    key = mode + '/' + kind
                    maxima[key] = [max(maxima.get(key, [0, 0])[0], delta_lp),
                                   max(maxima.get(key, [0, 0])[1], delta_v)]
                    assert max(delta_lp, delta_v) <= 1e-5, (name, key, agent_id, delta_lp, delta_v)
                    if agent_id == 0 and mode == 'train' and kind == 'recurrent':
                        saved_sample = sample
        with torch.no_grad():
            for t in range(runner.episode_length):
                kw = {'region_slots': buf.region_slots[t]} if buf.region_slots is not None else {}
                v = trainer.policy.get_values(buf.share_obs[t], buf.rnn_states_critic[t], buf.masks[t], **kw)
                delta = float(np.max(np.abs(v.cpu().numpy() - buf.value_preds[t])))
                maxima['bootstrap'] = max(maxima.get('bootstrap', 0), delta)
                assert delta <= 1e-5
    trainer = runner.trainer[0]
    before = {f'{side}.{k}': p.detach().clone() for side in ('actor', 'critic')
              for k, p in getattr(trainer.policy, side).named_parameters()}
    trainer.ppo_update(saved_sample)
    changed = {}
    gradients = {}
    for side in ('actor', 'critic'):
        for k, p in getattr(trainer.policy, side).named_parameters():
            key = f'{side}.{k}'
            delta = float((p.detach() - before[key]).abs().max())
            assert torch.isfinite(p).all(), key
            changed[key] = delta
            gradients[key] = None if p.grad is None else float(p.grad.detach().norm())
    for prefix in ('actor.dag_encoder', 'actor.dag_gate', 'actor.dag_transform', 'critic.regional'):
        matches = [v for k, v in changed.items() if k.startswith(prefix)]
        if matches and not (prefix == 'critic.regional' and runner.all_args.lambda_regional == 0):
            assert max(matches) > 0, (name, 'no update', prefix)
    runner.envs.close()
    runner.writter.close()
    return dict(case=name, max_errors=maxima, valid_node_observations=graphs,
                parameter_max_deltas=changed, gradient_norms=gradients)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = [('H-DAS_M4', ['--num_servers', '4']), ('H-DAS_M8', ['--num_servers', '8']),
             ('no_attention', ['--no_attention']),
             ('no_hierarchical_critic', ['--no_hierarchical_critic']),
             ('Flat-MAPPO', ['--no_gnn_fusion', '--no_meta_controller', '--no_policy_modulation',
                             '--no_hierarchical_critic'])]
    cases += [('no_temporal', ['--no_temporal_encoder']), ('no_grc', ['--lambda_global', '1.0', '--lambda_regional', '0.0']), ('no_hierarchy', ['--no_meta_controller', '--no_policy_modulation', '--fixed_alpha_cloud', '0.5'])]
    if os.environ.get('HDAS_EXTRA_CASE_FLAGS'):
        cases = [('H-DAS_extra', os.environ['HDAS_EXTRA_CASE_FLAGS'].split())]
    rows = []
    for name, flags in cases:
        row = run_case(name, flags)
        rows.append(row)
        print(name, json.dumps(row['max_errors']), flush=True)
        args.output.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print('PASS: all actor/critic errors <= 1e-5; PPO parameter updates verified')


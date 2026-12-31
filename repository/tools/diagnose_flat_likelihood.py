"""Controlled reintroduction of the two old attention behaviors, without training."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from check_critic_consistency import build, rollout

args, runner = build(['--episode_length', '50', '--no_gnn_fusion', '--no_meta_controller',
                      '--no_policy_modulation', '--no_hierarchical_critic'])
rollout(runner)
results = {}
for behavior in ('fixed_eval', 'old_batch_axis_eval', 'fixed_axis_dropout_train'):
    worst = 0.0
    for trainer, buf in zip(runner.trainer, runner.buffer):
        actor = trainer.policy.actor
        actor.eval()
        attention = actor.attention
        original = attention.forward
        if behavior == 'old_batch_axis_eval':
            # New actor gives [1,B,H]. Restore the original [B,1,H] interpretation.
            attention.forward = lambda q, k, v, mask=None: original(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), mask).transpose(0, 1)
        elif behavior == 'fixed_axis_dropout_train':
            actor.train()
            attention.attention.dropout = 0.1
        with torch.no_grad():
            lp, _ = actor.evaluate_actions(buf.obs[:-1, 0], buf.rnn_states[0], buf.actions[:, 0],
                buf.masks[:-1, 0], buf.available_actions[:-1, 0], **buf.flat_actor_context())
        worst = max(worst, float(np.abs(lp.cpu().numpy() - buf.action_log_probs[:, 0]).max()))
        attention.forward = original
        attention.attention.dropout = 0.0
    results[behavior] = worst
Path(sys.argv[1]).write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps(results))
runner.envs.close()

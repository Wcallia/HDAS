"""Diagnostic: learned EFT-prior beta values of trained H-DAS eft_prior actors over eval states."""
import json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_critic_consistency import build
from onpolicy.utils.actor_context import capture_actor_context
from onpolicy.envs.my.MY_env import MECEnv
torch.set_grad_enabled(False)
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024') / 'eft_prior'
out = {}
for s in (1, 2, 3):
    run = R / f'hdas_eft_seed{s}'; m = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    args, runner = build(m['flags'], run_dir=R/'tmp_beta', device='cpu')
    for aid, tr in enumerate(runner.trainer):
        tr.policy.actor.load_state_dict(torch.load(run/'models'/f'actor_agent{aid}.pt', map_location='cpu', weights_only=True))
    runner.meta_controller.network.load_state_dict(torch.load(run/'models'/'meta_controller.pt', map_location='cpu', weights_only=True))
    random.seed(10001); np.random.seed(10001); env = MECEnv(args); w = env.world; env.seed(10001); obs, _, av = env.reset()
    rnn = np.zeros((args.num_agents, 1, args.recurrent_N, args.hidden_size), np.float32); mk = np.ones((1, 1), np.float32); betas = []
    for slot in range(200):
        alpha = runner.meta_controller.get_action(runner.meta_controller.build_meta_state(w))[0]; onehot = []
        for aid, tr in enumerate(runner.trainer):
            ctx = capture_actor_context([env], aid, args, alpha)
            if ctx['eft'].max() > 0:
                betas.append(float(tr.policy.actor.eft_beta(ctx['alpha_cloud'], ctx['is_critical'], np.asarray(obs[aid])[None], 1).item()))
            a, h = tr.policy.act(np.asarray(obs[aid])[None], rnn[aid], mk, np.asarray(av[aid])[None], deterministic=True, **ctx)
            rnn[aid] = h.numpy(); onehot.append(np.eye(6)[int(a.item())])
        obs, _, _, _, _, av = env.step(onehot)
    out[f'seed{s}'] = dict(mean=float(np.mean(betas)), min=float(np.min(betas)), max=float(np.max(betas)), n=len(betas))
    print(s, out[f'seed{s}'], flush=True)
(R/'beta_values.json').write_text(json.dumps(out, indent=2), encoding='utf-8')

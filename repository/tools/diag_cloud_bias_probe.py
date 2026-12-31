"""Diagnostic only: why H-DAS picks cloud. Replays H-DAS (full_seed*) eval rollouts and, on the
same states, records raw actor logits, modulated logits, and Flat-MAPPO (flat_hist_seed*) logits.
Also reports alpha_cloud stats, is_compute_intensive rate, and fresh (untrained) meta alpha."""
import json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_critic_consistency import build
from onpolicy.utils.actor_context import capture_actor_context
from onpolicy.envs.my.MY_env import MECEnv
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
HPREFIX = sys.argv[1] if len(sys.argv) > 1 else 'settingA_official/full_seed'
OUT = R / (sys.argv[2] if len(sys.argv) > 2 else 'diag_cloud_bias/probe'); OUT.mkdir(parents=True, exist_ok=True)

def load(run):
    m = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
    args, runner = build(m['flags'], run_dir=OUT / ('tmp_' + run.name), device='cpu')
    for aid, tr in enumerate(runner.trainer):
        tr.policy.actor.load_state_dict(torch.load(run / 'models' / f'actor_agent{aid}.pt', map_location='cpu', weights_only=True)); tr.prep_rollout()
    if runner.meta_controller:
        runner.meta_controller.network.load_state_dict(torch.load(run / 'models' / 'meta_controller.pt', map_location='cpu', weights_only=True))
    return args, runner

def hook(actor, store):
    orig = actor._modulate_logits
    def f(logits, *a, **k):
        out = orig(logits, *a, **k); store['raw'] = logits.detach().clone(); store['mod'] = out.detach().clone(); return out
    actor._modulate_logits = f

def sm(x, av):
    x = x.copy(); x[av <= 0] = -1e9; e = np.exp(x - x.max()); return e / e.sum()

def grp(p): return np.array([p[0], p[1:5].sum(), p[5]])

res = {}; torch.set_grad_enabled(False)
for s in (1, 2, 3):
    ha, hr = load(R / f'{HPREFIX}{s}')
    fa, fr = load(R / 'settingA_official' / f'flat_hist_seed{s}')
    hs, fs = {}, {}
    for tr in hr.trainer: hook(tr.policy.actor, hs)
    for tr in fr.trainer: hook(tr.policy.actor, fs)
    acc = dict(raw=[], mod=[], flat=[], alpha=[], comp=[], crit=[], avail_local=[], avail_cloud=[])
    for ts in (10001, 10002):
        random.seed(ts); np.random.seed(ts); torch.manual_seed(ts)
        env = MECEnv(ha); world = env.world; env.seed(ts); obs, _, av = env.reset()
        rh = np.zeros((ha.num_agents, 1, ha.recurrent_N, ha.hidden_size), np.float32); rf = rh.copy(); mk = np.ones((1, 1), np.float32)
        for slot in range(200):
            alpha = hr.meta_controller.get_action(hr.meta_controller.build_meta_state(world))[0]
            onehot = []
            for aid in range(ha.num_agents):
                task = world._current_agent_subtasks.get(world.agents[aid].id, (None, None))[0]
                ctx = capture_actor_context([env], aid, ha, alpha)
                a, h = hr.trainer[aid].policy.act(np.asarray(obs[aid])[None], rh[aid], mk, np.asarray(av[aid])[None], deterministic=True, **ctx)
                rh[aid] = h.detach().numpy(); idx = int(a.item())
                fctx = capture_actor_context([env], aid, fa, 0.5)
                _, h2 = fr.trainer[aid].policy.act(np.asarray(obs[aid])[None], rf[aid], mk, np.asarray(av[aid])[None], deterministic=True, **fctx)
                rf[aid] = h2.detach().numpy()
                if task is not None:
                    avv = np.asarray(av[aid], dtype=np.float32)
                    acc['raw'].append(grp(sm(hs['raw'][0].numpy(), avv))); acc['mod'].append(grp(sm(hs['mod'][0].numpy(), avv)))
                    acc['flat'].append(grp(sm(fs['raw'][0].numpy(), avv))); acc['alpha'].append(alpha)
                    acc['comp'].append(float(ctx.get('is_compute_intensive', [[0]])[0][0])); acc['crit'].append(float(ctx.get('is_critical', [[0]])[0][0]))
                    acc['avail_local'].append(avv[0]); acc['avail_cloud'].append(avv[5])
                onehot.append(np.eye(6)[idx])
            obs, _, _, _, _, av = env.step(onehot)
    r = {k: (np.mean(v, 0).round(4).tolist()) for k, v in acc.items()}
    r['n_decisions'] = len(acc['alpha']); r['alpha_min'] = float(np.min(acc['alpha'])); r['alpha_max'] = float(np.max(acc['alpha']))
    res[f'seed{s}'] = r; print(s, json.dumps(r), flush=True)
# fresh untrained meta controller alpha on the same kind of states
ha, hr0 = build(json.loads((R / f'{HPREFIX}1' / 'manifest.json').read_text(encoding='utf-8'))['flags'], run_dir=OUT / 'tmp_fresh', device='cpu')
random.seed(10001); np.random.seed(10001); env = MECEnv(ha); env.seed(10001); env.reset(); al = []
for _ in range(200):
    al.append(hr0.meta_controller.get_action(hr0.meta_controller.build_meta_state(env.world))[0]); env.step([np.eye(6)[0]] * ha.num_agents)
res['fresh_meta_alpha'] = dict(mean=float(np.mean(al)), min=float(np.min(al)), max=float(np.max(al)))
print('fresh', res['fresh_meta_alpha'])
(OUT / 'probe_summary.json').write_text(json.dumps(res, indent=2), encoding='utf-8')


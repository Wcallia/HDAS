"""rich_obs comparison table."""
import json, numpy as np
from pathlib import Path
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
O = R / 'settingA_official'
G = {'H-DAS learned mod + rich_obs (new)': [R/'rich_obs'/f'hdas_seed{k}' for k in (1, 2, 3)],
     'Flat-MAPPO + rich_obs': [R/'rich_obs'/f'flat_hist_seed{k}' for k in (1, 2, 3)],
     'Adapted MADQN + rich_obs': [R/'rich_obs'/f'madqn_seed{k}' for k in (1, 2, 3)],
     'H-DAS learned mod (no rich_obs)': [R/'learned_modulation'/f'full_learned_seed{k}' for k in (1, 2, 3)],
     'H-DAS legacy I_comp (old official)': [O/f'full_seed{k}' for k in (1, 2, 3)],
     'Flat-MAPPO (no rich_obs)': [O/f'flat_hist_seed{k}' for k in (1, 2, 3)],
     'Adapted MADQN (no rich_obs)': [O/f'madqn_seed{k}' for k in (1, 2, 3)],
     'Cloud-Greedy': [O/'baseline_cloud_greedy'], 'HEFT': [O/'baseline_heft'],
}
def mix(ev):
    c = np.zeros(6)
    for f in ev.glob('actions_seed*.jsonl'):
        for l in open(f):
            for a in json.loads(l)['actions']: c[a] += 1
    c = 100*c/max(c.sum(), 1); return c[0], c[1:5].sum(), c[5]
f = lambda v, d: (f'{v[0]:.{d}f}' if len(v) == 1 else f'{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}')
L = ['| Method | n | WSR % | AMS s | CDC KB | local % | edge % | cloud % |', '|---|---|---|---|---|---|---|---|']
for g, runs in G.items():
    ok = [r for r in runs if (r/'evaluation'/'summary.json').exists()]
    if not ok: L.append(f'| {g} | 0 | pending |'); continue
    S = [json.loads((r/'evaluation'/'summary.json').read_text(encoding='utf-8')) for r in ok]; M = [mix(r/'evaluation') for r in ok]
    L.append(f"| {g} | {len(ok)} | {f([s['WSR'] for s in S], 2)} | {f([s['AMS'] for s in S], 3)} | {f([s['CDC'] for s in S], 1)} | {f([m[0] for m in M], 1)} | {f([m[1] for m in M], 1)} | {f([m[2] for m in M], 1)} |")
t = '\n'.join(L); print(t); (R/'rich_obs'/'RESULTS_table.md').write_text(t + '\n', encoding='utf-8')



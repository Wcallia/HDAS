"""recalib setting C comparison table + full sweep table."""
import json, numpy as np
from pathlib import Path
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
F = R / 'fix_edge_queue'; O = R / 'settingA_official'
C = R / 'recalib'
G = {'H-DAS best (learned mod + EFT prior)': [C/f'hdas_seed{k}' for k in (1, 2, 3)],
     'Flat-MAPPO': [C/f'flat_hist_seed{k}' for k in (1, 2, 3)],
     'Adapted MADQN': [C/f'madqn_seed{k}' for k in (1, 2, 3)],
     'Cloud-Greedy': [C/'baseline_cloud_greedy'], 'HEFT': [C/'baseline_heft']}
F = C
def mix(ev):
    c = np.zeros(6)
    for f in ev.glob('actions_seed*.jsonl'):
        for l in open(f):
            for a in json.loads(l)['actions']: c[a] += 1
    c = 100*c/max(c.sum(), 1); return c[0], c[1:5].sum(), c[5]
f = lambda v, d: (f'{v[0]:.{d}f}' if len(v) == 1 else f'{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}')
L = ['| Method | n | WSR % | AMS s | CDC KB | local % | edge % | cloud % | per-seed WSR |', '|---|---|---|---|---|---|---|---|---|']
for g, runs in G.items():
    ok = [r for r in runs if (r/'evaluation'/'summary.json').exists()]
    if not ok: L.append(f'| {g} | 0 | pending |'); continue
    S = [json.loads((r/'evaluation'/'summary.json').read_text(encoding='utf-8')) for r in ok]; M = [mix(r/'evaluation') for r in ok]
    L.append(f"| {g} | {len(ok)} | {f([s['WSR'] for s in S], 2)} | {f([s['AMS'] for s in S], 3)} | {f([s['CDC'] for s in S], 1)} | {f([m[0] for m in M], 1)} | {f([m[1] for m in M], 1)} | {f([m[2] for m in M], 1)} | {' / '.join(str(int(s['WSR'])) for s in S)} |")
t = '\n'.join(L); print(t); (F/'RESULTS_table.md').write_text(t + '\n', encoding='utf-8')

# full sweep table (all settings ever run under recalib/sweep)
P = ['heft', 'cloud_greedy', 'all_edge_nearest', 'eft_greedy', 'all_local', 'all_cloud', 'random', 'least_loaded']
T = ['| setting | ' + ' | '.join(P) + ' | HEFT L/E/C |', '|' + '---|' * (len(P) + 2)]
for d in sorted((C/'sweep').iterdir()):
    if not d.is_dir(): continue
    w = lambda p: (json.loads((d/p/'evaluation'/'summary.json').read_text())['WSR'] if (d/p/'evaluation'/'summary.json').exists() else None)
    h = mix(d/'heft'/'evaluation')
    T.append(f'| {d.name} | ' + ' | '.join('-' if w(p) is None else f'{w(p):.0f}' for p in P) + f' | {h[0]:.0f}/{h[1]:.0f}/{h[2]:.0f} |')
(C/'sweep'/'sweep_table_all.md').write_text('\n'.join(T) + '\n', encoding='utf-8'); print('\n'.join(T))

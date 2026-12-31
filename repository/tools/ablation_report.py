"""ablation_settingC table."""
import json, numpy as np
from pathlib import Path
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
F = R / 'fix_edge_queue'; O = R / 'settingA_official'
C = R / 'recalib'; A = R / 'ablation_settingC'
G = {'[ref] H-DAS full': [C/f'hdas_seed{k}' for k in (1, 2, 3)], '[ref] Flat-MAPPO': [C/f'flat_hist_seed{k}' for k in (1, 2, 3)]}
for v in ['no_meta', 'no_mod', 'no_eft', 'no_hcritic', 'no_gat', 'no_mask', 'no_temporal', 'no_attention', 'flat_plus_mask']:
    G['H-DAS ' + v if v != 'flat_plus_mask' else 'Flat-MAPPO + DAG mask'] = [A/f'{v}_seed{k}' for k in (1, 2, 3)]
F = A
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
t = '\n'.join(L); print(t); (F/'ABLATION_table.md').write_text(t + '\n', encoding='utf-8')



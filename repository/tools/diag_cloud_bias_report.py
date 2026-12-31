"""Diagnostic aggregator for diag_cloud_bias probes (WSR/AMS/CDC/action mix/alpha)."""
import json, numpy as np
from pathlib import Path
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
runs = [('H-DAS full s1 (official)', R/'settingA_official'/'full_seed1'),
        ('Flat-MAPPO s1 (official)', R/'settingA_official'/'flat_hist_seed1')] + \
       [(p.name, p) for p in sorted((R/'diag_cloud_bias').glob('hdas_*'))]
L = ['| run | WSR % | AMS s | CDC KB | local % | edge % | cloud % | alpha mean |', '|---|---|---|---|---|---|---|---|']
for name, d in runs:
    ev = d/'evaluation'; s = ev/'summary.json'
    if not s.exists(): L.append(f'| {name} | pending |'); continue
    S = json.loads(s.read_text(encoding='utf-8')); c = np.zeros(6); al = []
    for f in ev.glob('actions_seed*.jsonl'):
        for line in open(f):
            r = json.loads(line); al.append(r.get('alpha_cloud') or 0)
            for a in r['actions']: c[a] += 1
    c = 100*c/max(c.sum(), 1)
    L.append(f"| {name} | {S['WSR']:.1f} | {S['AMS']:.3f} | {S['CDC']:.0f} | {c[0]:.1f} | {c[1:5].sum():.1f} | {c[5]:.1f} | {np.mean(al):.3f} |")
t = '\n'.join(L); print(t)
(R/'diag_cloud_bias'/'probe_table.md').write_text(t+'\n', encoding='utf-8')

import json,numpy as np
from pathlib import Path
D=Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\settingA_official')
TS=range(10001,10006)
def acts(ev):
    c=np.zeros(6);t=0
    for ts in TS:
        p=ev/f'actions_seed{ts}.jsonl'
        if not p.exists(): continue
        for l in open(p):
            row=json.loads(l); t+=len(row['actions'])
            for a in row['actions']: c[a]+=1
    if t==0: return (0,0,0)
    c=100*c/t; return c[0],c[1:5].sum(),c[5]
G={'H-DAS':[f'full_seed{k}' for k in (1,2,3)],
   'Flat-MAPPO':[f'flat_hist_seed{k}' for k in (1,2,3)],
   'Adapted MADQN':[f'madqn_seed{k}' for k in (1,2,3)],
   'Cloud-Greedy':['baseline_cloud_greedy'],
   'HEFT':['baseline_heft']}
f=lambda v,d=3:('pending' if not v else (f'{v[0]:.{d}f}' if len(v)==1 else f'{np.mean(v):.{d}f} ± {np.std(v,ddof=1):.{d}f}'))
L=['# Official suite — Setting A + fix_cloud_load_obs + episode-reset fix','',
'Env: `--cloud_freq 20 --cloud_max_concurrency 4 --cloud_backhaul_mbps 50 --assign_before_decision --cdc_count_cloud_transfer --cloud_requires_edge_uplink --fix_cloud_load_obs`. Learned methods: 24000 steps, seeds 1-3. Test seeds 10001-10005. Cloud-Greedy = fixed-timing lookahead (`cloud_greedy`). HEFT = Topcuoglu upward-rank + EFT.','',
'| Method | n | WSR % | AMS s | CDC KB | local % | edge % | cloud % |','|---|---|---|---|---|---|---|---|']
for g,runs in G.items():
    ok=[r for r in runs if (D/r/'evaluation'/'summary.json').exists()]
    if not ok: L.append(f'| {g} | 0 | pending |'); continue
    S=[json.loads((D/r/'evaluation'/'summary.json').read_text()) for r in ok]
    A=[acts(D/r/'evaluation') for r in ok]
    L.append(f"| {g} | {len(ok)} | {f([s['WSR'] for s in S],2)} | {f([s['AMS'] for s in S if s.get('AMS') is not None])} | {f([s['CDC'] for s in S if s.get('CDC') is not None],1)} | {f([a[0] for a in A],1)} | {f([a[1] for a in A],1)} | {f([a[2] for a in A],1)} |")
# training curves
L+=['','## Training mean reward (should stay O(1) after reset fix)','','| run | ep0-9 | ep30-39 | ep60-69 | ep90-99 | ep110-119 |','|---|---|---|---|---|---|']
for r in sum((G['H-DAS'],G['Flat-MAPPO']),[]):
    files=sorted((D/r).glob('rollout_*.npz'))
    if not files: continue
    rew=[float(np.mean([np.load(fp)[k].mean() for k in np.load(fp).files if k.endswith('/rewards')])) for fp in files]
    w=lambda a,b: f'{np.mean(rew[a:b]):.3f}' if len(rew)>=b else '-'
    L.append(f'| {r} | {w(0,10)} | {w(30,40)} | {w(60,70)} | {w(90,100)} | {w(110,120)} |')
(D/'RESULTS.md').write_text('\n'.join(L),encoding='utf-8'); print('\n'.join(L))

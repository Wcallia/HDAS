import json, numpy as np, sys
from pathlib import Path
D=Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\settingA_full_eval')
TS=range(10001,10006)
def acts(ev):
    c=np.zeros(6);t=0;r=0
    for ts in TS:
        for l in open(ev/f'actions_seed{ts}.jsonl'):
            row=json.loads(l); t+=len(row['actions']); r+=sum(x is not None for x in row['repaired'])
            for a in row['actions']: c[a]+=1
    c=100*c/t; return c[0], c[1:5].sum(), c[5], 100*r/t
G={'H-DAS (full)':[f'full_seed{k}' for k in (1,2,3)],'Flat-MAPPO (hist flags)':[f'flat_hist_seed{k}' for k in (1,2,3)],
 'eft_greedy':['baseline_eft_greedy'],'all_cloud (cloud_greedy_lookahead)':['baseline_cloud_greedy_lookahead'],
 'cloud_greedy_legacy':['baseline_cloud_greedy_legacy'],'HEFT as implemented (not real HEFT)':['baseline_heft_as_implemented'],
 'all_edge_nearest':['baseline_all_edge_nearest'],'all_local':['baseline_all_local'],'random':[f'baseline_random_seed{k}' for k in (1,2,3)]}
f=lambda v,d=3:'n/a' if not v else (f'{v[0]:.{d}f}' if len(v)==1 else f'{np.mean(v):.{d}f} ± {np.std(v,ddof=1):.{d}f}')
L=['# Setting A + fix_cloud_load_obs — full evaluation','','Env flags: --cloud_freq 20 --cloud_max_concurrency 4 --cloud_backhaul_mbps 50 --assign_before_decision --cdc_count_cloud_transfer --cloud_requires_edge_uplink --fix_cloud_load_obs (plus case-full base flags). Learned: 24000 training steps, seeds 1-3. Test seeds 10001-10005, fixed cohort.','',
'| Method | n | WSR % | AMS s | CDC KB | local % | edge % | cloud % | repaired % |','|---|---|---|---|---|---|---|---|---|']
for g,runs in G.items():
    ok=[r for r in runs if (D/r/'evaluation'/'summary.json').exists()]
    if not ok: L.append(f'| {g} | 0 | pending |'); continue
    S=[json.loads((D/r/'evaluation'/'summary.json').read_text()) for r in ok]; A=[acts(D/r/'evaluation') for r in ok]
    L.append(f"| {g} | {len(ok)} | {f([s['WSR'] for s in S],2)} | {f([s['AMS'] for s in S if s['AMS'] is not None])} | {f([s['CDC'] for s in S if s['CDC'] is not None],1)} | "+' | '.join(f([a[i] for a in A],1) for i in range(4))+' |')
# convergence: mean reward per training episode from rollout npz
L+=['','## Training curves (mean team reward per episode, window means)','','| run | ep 0-9 | ep 30-39 | ep 60-69 | ep 90-99 | ep 110-119 |','|---|---|---|---|---|---|']
for r in sum([G['H-DAS (full)'],G['Flat-MAPPO (hist flags)']],[]):
    files=sorted((D/r).glob('rollout_*.npz'))
    if not files: continue
    rew=[]
    for fp in files:
        z=np.load(fp); rew.append(float(np.mean([z[k].mean() for k in z.files if k.endswith('/rewards')])))
    w=lambda a,b: f'{np.mean(rew[a:b]):.4f}' if len(rew)>=b else '-'
    L.append(f'| {r} | {w(0,10)} | {w(30,40)} | {w(60,70)} | {w(90,100)} | {w(110,120)} |')
(D/'RESULTS.md').write_text('\n'.join(L),encoding='utf-8'); print('\n'.join(L))

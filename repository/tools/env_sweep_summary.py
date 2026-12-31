"""Aggregate env_sweep runs into a table + criteria check."""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
S = json.loads((root / 'settings.json').read_text())
H = ['all_local', 'all_edge_nearest', 'all_cloud', 'random', 'eft_greedy', 'least_loaded']
rows, verdict = [], []
fmt = lambda v, d=3: '-' if v is None else f'{v:.{d}f}'
for name, flags in S.items():
    R = {}
    for h in H:
        p = root / name / h / 'evaluation' / 'summary.json'
        if p.exists():
            R[h] = json.loads(p.read_text())
    for h, s in R.items():
        rows.append(f"| {name} | {h} | {s['WSR']:.1f} | {fmt(s['AMS'])} | {fmt(s['CDC'],1)} | {s['action_distribution_pct']['5']:.1f} | {s['repaired_pct']:.2f} |")
    if not all(h in R for h in ('all_cloud', 'all_edge_nearest', 'all_local', 'eft_greedy')):
        continue
    def key(h):
        s = R[h]; return (s['AMS'] if s['AMS'] is not None else 1e9, s['CDC'] if s['CDC'] is not None else 1e9, s['WSR'])
    triv = ['all_cloud', 'all_edge_nearest', 'all_local']
    others = [h for h in R if h not in triv] + triv
    dominated_by_trivial = [t for t in triv if all(key(t)[0] <= key(o)[0] and key(t)[1] <= key(o)[1] for o in others if o != t)]
    best_mixed = max([h for h in ('eft_greedy', 'least_loaded') if h in R], key=lambda h: (R[h]['WSR'], -key(h)[0]))
    b = R[best_mixed]
    beats = all(b['WSR'] >= R[t]['WSR'] and key(best_mixed)[0] < key(t)[0] for t in ('all_cloud', 'all_edge_nearest'))
    verdict.append(dict(setting=name, trivial_dominant=dominated_by_trivial, best_mixed=best_mixed,
                        mixed_beats_cloud_and_edge_on_WSR_and_AMS=beats, mixed_WSR=b['WSR'],
                        cloud=(R['all_cloud']['WSR'], key('all_cloud')[0], key('all_cloud')[1]),
                        edge=(R['all_edge_nearest']['WSR'], key('all_edge_nearest')[0], key('all_edge_nearest')[1]),
                        mixed=(b['WSR'], key(best_mixed)[0], key(best_mixed)[1])))
L = ['| setting | heuristic | WSR % | AMS s | CDC KB | cloud % | repaired % |', '|---|---|---|---|---|---|---|'] + rows
(root / 'table.md').write_text('\n'.join(L), encoding='utf-8')
(root / 'verdict.json').write_text(json.dumps(verdict, indent=1))
for v in verdict:
    print(v['setting'], 'trivDom=', v['trivial_dominant'], 'best=', v['best_mixed'], 'beats=', v['mixed_beats_cloud_and_edge_on_WSR_and_AMS'],
          'cloud', tuple(round(x,3) for x in v['cloud']), 'edge', tuple(round(x,3) for x in v['edge']), 'mixed', tuple(round(x,3) for x in v['mixed']))

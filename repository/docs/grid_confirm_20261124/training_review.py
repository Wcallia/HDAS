"""Descriptive training diagnostics only; no evaluation or checkpoint selection."""
from common import *
setup()
import statistics,csv

def readlines(path):
    with path.open(encoding='utf8') as f:return [json.loads(x) for x in f if x.strip()]

def run():
    dest=HERE/'training_review';dest.mkdir(exist_ok=True)
    summary={};curves=[];quarter_rows=[];source={}
    for kind in ['flat','madqn']:
        for seed in SEEDS:
            src=OUT/'training'/f'{kind}_s{seed}';name=f'{kind}_s{seed}'
            eps=readlines(src/'episodes.jsonl');completed=[x for x in eps if x['complete']]
            exposure=load(src/'exposure.json');finish=load(src/'complete.json')
            assert sum(x['slots'] for x in eps)==32000
            assert all(x['admitted']>0 for x in completed)
            file='training.jsonl' if kind=='flat' else 'q_updates.jsonl'
            updates=readlines(src/file)
            assert len(updates)==(160 if kind=='flat' else 31745)
            for p in [src/'episodes.jsonl',src/file,src/'exposure.json',src/'complete.json',src/'manifest.json']:
                source[str(p)]=sha(p)
            q=[]
            for quarter in range(4):
                selected=[x for x in completed if quarter*8000<x['end_env_step']<=(quarter+1)*8000]
                per={}
                for cell in CELLS:
                    es=[x for x in selected if x['cell']==cell]
                    per[cell]={'episodes':len(es),'macro_WSR':statistics.mean(x['success']/x['admitted'] for x in es) if es else None,
                               'mean_team_return':statistics.mean(x['team_return'] for x in es) if es else None}
                    quarter_rows.append({'run':name,'quarter':quarter+1,'cell':cell,**per[cell]})
                q.append({'quarter':quarter+1,'cells':per,'four_cell_mean':statistics.mean(x['macro_WSR'] for x in per.values()) if all(x['macro_WSR'] is not None for x in per.values()) else None})
            for window in range(8):
                left=window*4000;right=left+4000
                es=[x for x in completed if left<x['end_env_step']<=right]
                means=[statistics.mean(x['success']/x['admitted'] for x in es if x['cell']==c) if any(x['cell']==c for x in es) else None for c in CELLS]
                up=[x for x in updates if left<x['steps' if kind=='flat' else 'env_step']<=right]
                if kind=='flat':
                    loss=statistics.mean(a['value_loss'] for x in up for a in x['agents'])
                    policy=statistics.mean(a['policy_loss'] for x in up for a in x['agents'])
                    entropy=statistics.mean(a['dist_entropy'] for x in up for a in x['agents'])
                else:loss=statistics.mean(x['adapted_madqn/loss'] for x in up);policy=entropy=None
                curves.append({'run':name,'method':kind,'seed':seed,'window_start':left,'window_end':right,'complete_episodes':len(es),
                    'four_cell_WSR':statistics.mean(means) if all(x is not None for x in means) else None,
                    'mean_team_return':statistics.mean(x['team_return'] for x in es) if es else None,
                    'loss':loss,'policy_loss':policy,'entropy':entropy,'updates_in_window':len(up)})
            summary[name]={'seed':seed,'method':kind,'slots':32000,'complete_episodes':len(completed),
                'incomplete_tail_episodes':[x for x in eps if not x['complete']], 'updates':len(updates),
                'loop_seconds':finish['seconds'],'exposure':exposure,'quarters':q,
                'Q4_minus_Q3_pp':{c:100*(q[3]['cells'][c]['macro_WSR']-q[2]['cells'][c]['macro_WSR']) for c in CELLS},
                'convergence':'not established; descriptive fixed windows only, no formal convergence/stationarity criterion'}
    dump(dest/'TRAINING_SUMMARY.json',{'runs':summary,'source_sha256':source,'selection':'fixed32000 independent of curves',
          'curve_definition':'4000-slot windows; completed episodes assigned by ending slot; four-cell macro WSR; 4 seeds displayed separately',
          'tails':'all retained in raw episodes/exposure; incomplete episodes omitted only from completed-episode WSR curve',
          'limitations':'nonstationary policies/training inputs; loss is not performance; no convergence proof'})
    dump(dest/'curves.json',curves);dump(dest/'quarters.json',quarter_rows)
    for name,rows in [('curves',curves),('quarters',quarter_rows)]:
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:{'episodes':v['complete_episodes'],'updates':v['updates'],'Q4_minus_Q3_pp':v['Q4_minus_Q3_pp']} for k,v in summary.items()}))

if __name__=='__main__':run()

"""Independent record-level recomputation. Does not import production evaluation/statistics."""
from common import *
from stats import paired,holm
from fractions import Fraction
from collections import defaultdict
import argparse,csv,statistics,math

def fingerprint(record,trace=False):
    tasks={str(k):{'compute_workload':v['compute_workload'],'input_size':v['input_size'],'output_size':v['output_size'],
                   'predecessors':sorted(map(str,v['predecessors']))} for k,v in record['tasks'].items()}
    return {'workflow_id':str(record['workflow_id']),'create_time':record['create_time'],
            'deadline':record['deadline'] if trace else record['deadline_relative'],
            'edges':sorted([list(map(str,e)) for e in record['edges']]),'tasks':tasks,'preferred_agent_id':record.get('preferred_agent_id')}
def digest(items):return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def check_close(a,b,tol=1e-8):
    if a is None or b is None:return a is None and b is None
    return abs(a-b)<=tol
def recompute(workflows,m):
    counts=dict(admitted=len(workflows),success=0,late=0,failed=0,unfinished=0,completed=0)
    times=[];costs=[];mismatches=[]
    for r in workflows:
        complete=r['status']=='completed'
        # Reconstruct makespan from task finish times and CDC from physical placement IDs.
        makespan=max(t['finish_time'] for t in r['tasks'].values())-r['create_time'] if complete else None
        success=complete and makespan<=r['deadline_relative']
        if complete:
            counts['completed']+=1;counts['success' if success else 'late']+=1;times.append(makespan)
        elif r['status'] in ['failed','fail']:counts['failed']+=1
        else:counts['unfinished']+=1
        cdc=0.
        for task in r['tasks'].values():
            for pred_id in task['predecessors']:
                pred=r['tasks'][str(pred_id)]
                if pred['placement']>=0 and task['placement']>=0 and pred['placement']!=task['placement']:cdc+=pred['output_size']
            if task['placement']==m+1:cdc+=task['input_size']
        if complete:costs.append(cdc)
        if complete!=r['completed'] or bool(success)!=r['success'] or not check_close(makespan,r['makespan']) or not check_close(cdc,r['cdc_kb'],1e-6):
            mismatches.append(r['workflow_id'])
    assert counts['admitted']>0,'zero admitted block: NOT_ASSESSABLE'
    counts.update(WSR=float(Fraction(counts['success'],counts['admitted'])),
                  WSR_fraction=str(Fraction(counts['success'],counts['admitted'])),
                  AMS=statistics.mean(times) if times else None,CDC=statistics.mean(costs) if costs else None,
                  makespan_sum=sum(times),cdc_sum=sum(costs))
    return counts,mismatches

def analyze(probe=False):
    from evaluation import jobs
    joblist=jobs(probe);dest=HERE/('development_checks' if probe else 'results');dest.mkdir(exist_ok=True)
    expected_n=2 if probe else TEST_N;test_start=28001 if probe else TEST_START
    allrows=[];errors=[];identity={};per_arm={};hashes={};audit=[]
    for j in joblist:
        out=j['output'];name=j['name'];ev=out/'evaluation'
        summary=load(ev/'summary.json');eps=summary['episodes']
        assert len(eps)==expected_n and {x['test_seed'] for x in eps}==set(range(test_start,test_start+expected_n))
        grouped=defaultdict(list)
        with (ev/'workflows.jsonl').open(encoding='utf8') as f:
            for line in f:
                r=json.loads(line);grouped[r['test_seed']].append(r)
        modelhash={p.name:sha(p) for p in (out/'models').glob('*.pt')}
        assert modelhash==load(out/'complete.json')['checkpoint_sha256']
        manifest=load(out/'manifest.json');src=manifest.get('source_run')
        if src:assert modelhash=={p.name:sha(p) for p in (Path(src)/'models').glob('*.pt')}
        hashes[name]={'model_files':modelhash,'summary_sha256':sha(ev/'summary.json'),'workflows_sha256':sha(ev/'workflows.jsonl')}
        n,m=CELLS[j['cell']]
        for ep in eps:
            seed=ep['test_seed'];records=grouped[seed]
            independent,errs=recompute(records,m)
            if errs:errors.append({'job':name,'seed':seed,'workflow_metric_mismatch':errs})
            for key in ['admitted','success','late','failed','unfinished','completed','AMS','CDC']:
                if not check_close(independent[key],ep[key],1e-6):errors.append({'job':name,'seed':seed,'field':key,'recomputed':independent[key],'summary':ep[key]})
            if not check_close(independent['WSR']*100,ep['WSR'],1e-10):errors.append({'job':name,'seed':seed,'field':'WSR'})
            tr=load(j['trace']/f'test_seed_{seed}.json')
            wfmap={r['workflow_id']:fingerprint(r) for r in records}
            tracemap={r['workflow_id']:fingerprint(r,True) for r in tr['workflows']}
            if wfmap!=tracemap:errors.append({'job':name,'seed':seed,'field':'workflow_vs_trace'})
            wd=digest(wfmap);exo=ep.get('exo_trail_sha256');assert exo
            key=(j['cell'],seed);current=(wd,exo,independent['admitted'])
            if key in identity and identity[key]!=current:errors.append({'job':name,'seed':seed,'field':'cross_arm_inputs'})
            identity[key]=current
            row={'job':name,'method':j['kind'],'training_seed':j['seed'],'cell':j['cell'],'test_seed':seed,
                 **independent,'workflow_sha256':wd,'exo_sha256':exo}
            allrows.append(row)
        selected=[r for r in allrows if r['job']==name]
        macro=sum((Fraction(r['WSR_fraction']) for r in selected),Fraction())/expected_n
        total={k:sum(r[k] for r in selected) for k in ['admitted','success','late','failed','unfinished','completed']}
        pooled=Fraction(total['success'],total['admitted'])
        ams=sum(r['makespan_sum'] for r in selected)/total['completed'] if total['completed'] else None
        cdc=sum(r['cdc_sum'] for r in selected)/total['completed'] if total['completed'] else None
        assert check_close(float(pooled)*100,summary['WSR'],1e-10)
        assert check_close(ams,summary['AMS'],1e-6) and check_close(cdc,summary['CDC'],1e-6)
        per_arm[name]={'method':j['kind'],'seed':j['seed'],'cell':j['cell'],'macro_WSR':float(macro),'macro_fraction':str(macro),
                       'pooled_WSR':float(pooled),'AMS':ams,'CDC':cdc,**total}
    audit={'pass':not errors,'errors':errors,'jobs':len(joblist),'episodes':len(allrows),'input_cells':len(identity),
           'metrics_reconstructed_from':'task timestamps/physical placements, workflow outcome, success/admitted',
           'source_checks':hashes,'input_checks':[{'cell':k[0],'test_seed':k[1],'wf_sha256':v[0],'exo_sha256':v[1],'admitted':v[2]} for k,v in identity.items()]}
    dump(dest/'INDEPENDENT_RECOMPUTE.json',audit)
    dump(dest/'per_episode.json',allrows);dump(dest/'per_arm.json',per_arm)
    with (dest/'per_episode.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]));writer.writeheader();writer.writerows(allrows)
    assert not errors,('integrity failed',errors[:3])
    if probe:
        # H-DAS fixed weights on existing development inputs must match the frozen old grid.
        diffs=[]
        for cell in CELLS:
            old=load(GRID/f'eval/U_s1_{cell}/evaluation/summary.json')
            prior={x['test_seed']:x for x in old['episodes']}
            for r in allrows:
                if r['method']=='hdas' and r['cell']==cell:
                    ref=prior[r['test_seed']]
                    for key in ['admitted','success','late','failed','unfinished','AMS','CDC']:
                        if not check_close(r[key],ref[key],1e-6):diffs.append([cell,r['test_seed'],key,r[key],ref[key]])
        dump(dest/'HDAS_LEGACY_PARITY.json',{'pass':not diffs,'diffs':diffs,'scope':'2 already-used development inputs per cell; no final tests'})
        assert not diffs,diffs
        print('DEVELOPMENT_PARITY_AND_RECOMPUTE_PASS',flush=True);return
    # Four fixed-model means per method, then four cells, then independent seed blocks.
    series={}
    for method in ['hdas','flat','madqn','heft','cloud_greedy']:
        for cell in CELLS:
            for seed in range(TEST_START,TEST_START+TEST_N):
                rows=[r for r in allrows if r['method']==method and r['cell']==cell and r['test_seed']==seed]
                expected=1 if method in ['heft','cloud_greedy'] else 4
                assert len(rows)==expected
                series[(method,cell,seed)]={
                    'WSR':sum((Fraction(r['WSR_fraction']) for r in rows),Fraction())/expected,
                    'AMS':statistics.mean(r['AMS'] for r in rows) if all(r['AMS'] is not None for r in rows) else None,
                    'CDC':statistics.mean(r['CDC'] for r in rows) if all(r['CDC'] is not None for r in rows) else None}
    primary={};scenes={};block_rows=[]
    for baseline in ['heft','cloud_greedy','flat','madqn']:
        block=[]
        for seed in range(TEST_START,TEST_START+TEST_N):
            d=sum((series[('hdas',cell,seed)]['WSR']-series[(baseline,cell,seed)]['WSR'] for cell in CELLS),Fraction())/4
            block.append(d);block_rows.append({'test_seed':seed,'baseline':baseline,'difference_fraction':str(d),'difference':float(d)})
        exact=sum(block,Fraction())/TEST_N
        primary[baseline]={**paired([float(d) for d in block]),'exact_mean_fraction':str(exact),'mean_strictly_positive':exact>0}
        for cell in CELLS:
            scene={}
            for metric in ['WSR','AMS','CDC']:
                diffs=[]
                for seed in range(TEST_START,TEST_START+TEST_N):
                    h=series[('hdas',cell,seed)][metric];b=series[(baseline,cell,seed)][metric]
                    if h is not None and b is not None:diffs.append(float(h-b))
                scene[metric]=paired(diffs) if len(diffs)>=2 else {'n_blocks':len(diffs),'not_assessable':True}
                scene[metric]['missing_blocks']=TEST_N-len(diffs)
            scenes[cell+'__'+baseline]=scene
    adj=holm({k:v['p_one_sided'] for k,v in primary.items()})
    for k,v in primary.items():v['p_Holm']=adj[k]
    passed=all(v['mean_strictly_positive'] and v['p_Holm']<=.05 for v in primary.values()) and audit['pass']
    macro_by_method={m:float(sum((series[(m,c,s)]['WSR'] for c in CELLS for s in range(TEST_START,TEST_START+TEST_N)),Fraction())/(4*TEST_N)) for m in ['hdas','heft','cloud_greedy','flat','madqn']}
    result={'verdict':'PASS' if passed else 'FAIL','scope':'fixed checkpoints; 200 independent input blocks, not 800 training replicates',
            'macro_WSR_four_scene':macro_by_method,'primary':primary,'per_scene':scenes,'per_scene_multiple_comparison_correction':'none; descriptive',
            'integrity_pass':audit['pass'],'jobs':56,'episodes':11200,'code_commit':git(),
            'AMS_CDC_population':'completed workflows including late; paired episode means conditional on nonempty completion in all model members'}
    dump(dest/'RESULTS.json',result);dump(dest/'paired_blocks.json',block_rows)
    print(json.dumps({'verdict':result['verdict'],'primary':primary,'macro':macro_by_method}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');a=p.parse_args();analyze(a.probe)

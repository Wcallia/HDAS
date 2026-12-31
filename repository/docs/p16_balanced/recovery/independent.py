"""Independent workflow-level arithmetic and exact-rational gate verification."""
from collections import defaultdict
from fractions import Fraction
import gzip
import math
import statistics
from settings import *
from common import *

def main():
    from docs.p15_eft_kl.aggregate_p15_22001 import wf_digest
    checks=[]; paired={}; fractions={}
    for arm,seed,sc in jobs():
        name=job_name(arm,seed,sc); folder=EVIDENCE/'eval'/name
        eps=load(folder/'summary.json')['episodes']
        require(len(eps)==20,'episode count')
        rows=defaultdict(list)
        with gzip.open(folder/'workflows.jsonl.gz','rt',encoding='utf-8') as f:
            for line in f:
                row=json.loads(line); rows[row['test_seed']].append(row)
        source_ev=OUT/'eval'/name/'evaluation'
        computed_digest=wf_digest(source_ev/'workflows.jsonl')
        require(computed_digest==load(folder/'workflow_digest.json'),'independent workflow digest')
        require(sha(source_ev/'workflows.jsonl')==load(folder/'provenance.json')['workflows_sha256'],'workflow hash')
        fractions[name]=[]
        for ep in eps:
            ts=ep['test_seed']; ws=rows[ts]; done=[r for r in ws if r['completed']]
            counts=dict(admitted=len(ws),success=sum(bool(r['success']) for r in ws),completed=len(done),
                        failed=sum(r['status']=='failed' for r in ws),
                        late=sum(r['completed'] and not r['success'] and r['status']!='failed' for r in ws),
                        unfinished=sum(not r['completed'] and r['status']!='failed' for r in ws))
            require(all(ep[k]==v for k,v in counts.items()),'counts '+name+' '+str(ts))
            require(counts['success']+counts['late']+counts['failed']+counts['unfinished']==len(ws),'outcome partition')
            fwsr=Fraction(counts['success'],counts['admitted'])
            require(abs(float(fwsr)-ep['WSR']/100)<=1e-12,'WSR recompute')
            fractions[name].append(fwsr)
            metrics={k:statistics.mean(float(r[src]) for r in done) if done else None for k,src in [('AMS','makespan'),('CDC','cdc_kb')]}
            for k,v in metrics.items():
                require(ep[k] is None if v is None else ep[k] is not None and math.isclose(ep[k],v,rel_tol=1e-12,abs_tol=1e-9), k+' arithmetic')
            exo=load(source_ev/f'exo_hashes_seed{ts}.json')['trail_sha256']
            require(exo and exo==ep['exo_trail_sha256'],'exo recorded hash')
            key=(sc,ts); payload=(computed_digest[str(ts)],len(ws),exo)
            if key in paired: require(paired[key]==payload,'same-input mismatch '+str(key))
            else: paired[key]=payload
            checks.append(dict(job=name,test_seed=ts,counts=counts,WSR_fraction=str(fwsr),AMS=metrics['AMS'],CDC=metrics['CDC'],pass_gate=True))
    require(len(checks)==1280 and len(fractions)==64 and len(paired)==80,'completeness')
    rational={name:str(sum(vals)/20) for name,vals in fractions.items()}
    dump(EVIDENCE/'independent_metrics.json',dict(pass_gate=True,jobs=64,episodes=1280,paired_inputs=80,checks=checks,rational_scenario_wsr=rational))

def verify_gates():
    data=load(EVIDENCE/'independent_metrics.json'); res=load(EVIDENCE/'result.json')
    per={k:Fraction(v) for k,v in data['rational_scenario_wsr'].items()}
    avg={}
    for arm,seed,_ in jobs():
        key=f'{arm}_s{seed}' if seed else arm
        avg[key]=sum(per[job_name(arm,seed,sc)] for sc in SCENARIOS)/4
    controls=[avg['heft'],avg['cloud_greedy'],max(avg[f'flat_s{s}'] for s in (1,2,3)),max(avg[f'madqn_s{s}'] for s in (1,2,3))]
    diff=[avg[f'B_s{s}']-avg[f'A_s{s}'] for s in SEEDS]
    protect={sc:sum(per[job_name('B',s,sc)] for s in SEEDS)/4-per['heft_'+sc] for sc in SCENARIOS}
    gates=dict(B_minus_A=sum(diff)/4>0 and sum(d>0 for d in diff)>=3,
               every_B_beats_all=all(avg[f'B_s{s}']>b for s in SEEDS for b in controls),
               scenario_protection=all(v>=Fraction(-2,100) for v in protect.values()),input_consistency=True,complete=True)
    require(gates==res['gates'],'exact-rational and original gate mismatch')
    dump(EVIDENCE/'exact_gate_check.json',dict(pass_gate=True,gates=gates,weighted_wsr={k:str(v) for k,v in avg.items()},
         B_minus_A=[str(v) for v in diff],B_minus_A_mean=str(sum(diff)/4),protection={k:str(v) for k,v in protect.items()}))

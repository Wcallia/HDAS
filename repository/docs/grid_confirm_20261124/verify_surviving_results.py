"""Read-only early integrity audit; no performance-based selection or new evaluation."""
from common import *
from analyze import recompute,fingerprint,check_close,digest
from collections import defaultdict

started=time.monotonic();prepared=load(HERE/'evidence/RESUME2_PREFLIGHT.json')
resolved=load(HERE/'JOB_RESOLUTION.json');identity={};records=[];errors=[]
for name in prepared['completed']:
    out=Path(resolved[name]);manifest=load(out/'manifest.json');cell=manifest['cell'];n,m=CELLS[cell]
    ev=out/'evaluation';grouped=defaultdict(list)
    with (ev/'workflows.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line);grouped[row['test_seed']].append(row)
    summary=load(ev/'summary.json');assert len(summary['episodes'])==TEST_N
    for ep in summary['episodes']:
        seed=ep['test_seed'];w=grouped[seed];calc,errs=recompute(w,m)
        if errs:errors.append({'job':name,'seed':seed,'workflow_mismatch':errs})
        for key in ['admitted','success','late','failed','unfinished','completed','AMS','CDC']:
            if not check_close(calc[key],ep[key],1e-6):errors.append({'job':name,'seed':seed,'field':key})
        if not check_close(calc['WSR']*100,ep['WSR'],1e-10):errors.append({'job':name,'seed':seed,'field':'WSR'})
        trace=load(OUT/f'traces/n{n}/settingC_{TEST_START}-{TEST_START+TEST_N-1}'/f'test_seed_{seed}.json')
        wm={r['workflow_id']:fingerprint(r) for r in w};tm={r['workflow_id']:fingerprint(r,True) for r in trace['workflows']}
        if wm!=tm:errors.append({'job':name,'seed':seed,'field':'workflow_vs_trace'})
        entry=(digest(wm),ep['exo_trail_sha256'],calc['admitted']);key=(cell,seed)
        if key in identity and identity[key]!=entry:errors.append({'job':name,'seed':seed,'field':'cross_arm_input'})
        identity[key]=entry
    records.append({'job':name,'episodes':TEST_N,'summary_sha256':sha(ev/'summary.json'),'workflows_sha256':sha(ev/'workflows.jsonl')})
assert not (HERE/'evidence/SURVIVING_RESULTS_RECOMPUTE.json').exists()
dump(HERE/'evidence/SURVIVING_RESULTS_RECOMPUTE.json',{'pass':not errors,'errors':errors,'jobs':records,
     'episodes':len(records)*TEST_N,'seconds':time.monotonic()-started,'utc':time.time(),
     'scope':'15 completed jobs only; no aggregate performance verdict; final audit still requires all 56 jobs'})
assert not errors,errors[:3]
print('SURVIVING_RESULTS_RECOMPUTE_PASS',len(records)*TEST_N,flush=True)

"""Persistent bounded driver. Only own process children are managed."""
from common import *
import argparse, shutil, signal

def log(x):append(HERE/'runtime/events.jsonl',{'utc':time.time(),**x})
def train_jobs():
    return [{'name':f'{kind}_s{seed}','output':OUT/'training'/f'{kind}_s{seed}',
             'cmd':[sys.executable,'-X','utf8','-B',str(HERE/'train_baselines.py'),kind,'--seed',str(seed),'--output',str(OUT/'training'/f'{kind}_s{seed}')],
             'limit_seconds':9000} for kind in ['flat','madqn'] for seed in SEEDS]
def valid_complete(job):
    p=job['output']/'complete.json'
    if not p.exists():return False
    j=load(p)
    if j.get('steps')!=32000:return False
    return all(sha(job['output']/'models'/k)==v for k,v in j['checkpoint_sha256'].items())
def run_train():
    freeze=load(HERE/'TRAINING_FREEZE.json')
    for p,h in freeze['source_sha256'].items():assert sha(ROOT/p)==h,('training source changed',p)
    lock=HERE/'runtime/train.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('x') as f:f.write(str(os.getpid()))
    budget=28800.;start=time.monotonic();started_wall=time.time();running=[];completed=[];failed=[]
    jobs=train_jobs();pending=[]
    for j in jobs:
        if valid_complete(j):completed.append(j['name']);continue
        assert not j['output'].exists(),('preserve partial attempt; technical recovery protocol required',str(j['output']))
        pending.append(j)
    log({'event':'train_start','pid':os.getpid(),'deadline_utc':started_wall+budget,'git':git(),'probe_budget_charge_seconds':240})
    env=child_env()
    while pending or running:
        elapsed=time.monotonic()-start+240
        stop=elapsed>budget or shutil.disk_usage(OUT.parent).free<3*1024**3
        if stop:
            failed.append({'reason':'stage_time_or_disk_budget','elapsed':elapsed});pending=[]
            for j,p,f,t in running:p.terminate()
        while pending and len(running)<2 and not failed:
            j=pending.pop(0);lp=HERE/'runtime'/f"{j['name']}.log"
            assert not lp.exists(),('preserve existing log',lp)
            f=lp.open('w',encoding='utf8');p=subprocess.Popen(j['cmd'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            running.append((j,p,f,time.monotonic()));log({'event':'start','job':j['name'],'pid':p.pid,'command':j['cmd'],'deadline_utc':time.time()+j['limit_seconds']})
        for item in list(running):
            j,p,f,t=item;dt=time.monotonic()-t
            if p.poll() is None and dt>j['limit_seconds']:
                p.terminate();log({'event':'timeout','job':j['name'],'pid':p.pid,'elapsed':dt})
            if p.poll() is not None:
                f.close();running.remove(item);ok=p.returncode==0 and valid_complete(j)
                record={'job':j['name'],'exit_code':p.returncode,'actual_seconds':dt,'ok':ok}
                log({'event':'exit',**record})
                if ok:completed.append(j['name'])
                else:failed.append(record);pending=[]
        dump(HERE/'runtime/train_heartbeat.json',{'pid':os.getpid(),'utc':time.time(),'phase':'training','elapsed_execution_seconds':elapsed,
             'deadline_utc':started_wall+budget-240,'completed':completed,'failed':failed,
             'running':[{'name':j['name'],'pid':p.pid,'elapsed':time.monotonic()-t,'deadline_utc':time.time()+j['limit_seconds']-(time.monotonic()-t)} for j,p,f,t in running]})
        if pending or running:time.sleep(5)
    result={'complete':not failed and len(completed)==8,'completed':completed,'failed':failed,'seconds':time.monotonic()-start,
            'probe_budget_charge_seconds':240,'ended_utc':time.time(),'git':git()}
    dump(HERE/'runtime/train_result.json',result);log({'event':'train_end',**result})
    print(json.dumps(result),flush=True)

if __name__=='__main__':run_train()

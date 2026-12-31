"""One explicit recovery attempt, cumulative budget, preserve original outcomes."""
from common import *
from evaluation import jobs,prepare,archive_logs
import shutil

def run():
    rt=HERE/'recovery_runtime';rt.mkdir(exist_ok=True)
    with (rt/'driver.lock').open('x') as f:f.write(str(os.getpid()))
    # An original driver can still finish its active jobs. Never duplicate those jobs.
    while not (HERE/'runtime/eval_result.json').exists():
        dump(rt/'waiting.json',{'pid':os.getpid(),'utc':time.time(),'reason':'original driver still active; no recovery jobs launched'})
        time.sleep(10)
    freeze=load(HERE/'FINAL_FREEZE.json')
    for p,h in freeze['source_sha256'].items():assert sha(ROOT/p)==h,p
    for r in freeze['models'].values():
        for p,h in r['files'].items():assert sha(p)==h,p
    for r in load(HERE/'evidence/FINAL_INPUT_HASHES.json')['files']:assert sha(r['file'])==r['sha256']
    # Direct equivalence on an actual model, outside model/environment evaluation.
    p=Path(next(iter(freeze['models']['hdas_s1']['files'])))
    assert sha(p)==hashlib.sha256(p.read_bytes()).hexdigest()
    original=load(HERE/'runtime/eval_result.json');dev=load(HERE/'development_runtime/eval_result.json')
    generation=sum(json.loads(s)['seconds'] for s in (HERE/'runtime/input_generation.jsonl').read_text().splitlines())
    charged=original['seconds']+dev['seconds']+generation
    alljobs=jobs();pending=[];done=[];resolution={}
    for j in alljobs:
        out=j['output']
        if (out/'EVAL_COMPLETE.json').exists():done.append(j['name'])
        else:
            if (out/'evaluation').exists():
                out=OUT/'eval_recovery1'/j['name'];prepare(j['kind'],j['seed'],j['cell'],out)
            j['output']=out
            j['cmd']=[sys.executable,'-X','utf8','-B',str(HERE/'recovery_worker.py'),'--kind',j['kind'],
                      '--output',str(out),'--trace',str(j['trace']),'--seed-start',str(TEST_START),'--episodes',str(TEST_N)]
            pending.append(j)
        resolution[j['name']]=str(out)
    dump(HERE/'JOB_RESOLUTION.json',resolution)
    start=time.monotonic();wall=time.time();active=[];failed=[];last_launch=-1e9
    dump(rt/'START.json',{'pid':os.getpid(),'utc':wall,'prior_eval_seconds':original['seconds'],
         'development_seconds':dev['seconds'],'input_generation_seconds':generation,'budget_prior_charge':charged,
         'prior_completed':done.copy(),'remaining_jobs':len(pending),'git':git(),
         'waiting_not_execution_seconds':max(0,wall-load(HERE/'runtime/eval_heartbeat.json')['utc']),
         'streaming_hash_equivalence':True,'deadline_utc':wall+43200-charged})
    while pending or active:
        elapsed=time.monotonic()-start
        if elapsed+charged>=43200 or shutil.disk_usage(OUT).free<3*1024**3:
            if not failed:failed.append({'reason':'stage time or disk budget'})
            pending=[]
            if elapsed+charged>=43200:
                for j,p,f,t in active:
                    if p.poll() is None:p.terminate()
        if pending and len(active)<2 and not failed and time.monotonic()-last_launch>=10:
            j=pending.pop(0);f=(rt/(j['name']+'.log')).open('x',encoding='utf8')
            p=subprocess.Popen(j['cmd'],cwd=ROOT,env=child_env(),stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            last_launch=time.monotonic();active.append((j,p,f,last_launch))
            append(rt/'events.jsonl',{'event':'start','utc':time.time(),'job':j['name'],'pid':p.pid,'command':j['cmd']})
        for item in list(active):
            j,p,f,t=item;dt=time.monotonic()-t
            if p.poll() is None and dt>7200:p.terminate()
            if p.poll() is not None:
                f.close();active.remove(item);ok=p.returncode==0 and (j['output']/'EVAL_COMPLETE.json').exists()
                row={'job':j['name'],'pid':p.pid,'exit':p.returncode,'seconds':dt,'ok':ok}
                append(rt/'events.jsonl',{'event':'exit','utc':time.time(),**row})
                if ok:archive_logs(j['output']);done.append(j['name'])
                else:failed.append(row);pending=[]
        dump(rt/'heartbeat.json',{'pid':os.getpid(),'utc':time.time(),'elapsed_execution_seconds':time.monotonic()-start,
             'cumulative_budget_seconds':charged+time.monotonic()-start,'deadline_utc':wall+43200-charged,
             'completed':done,'failed':failed,'pending_count':len(pending),
             'running':[{'name':j['name'],'pid':p.pid,'elapsed':time.monotonic()-t,'deadline_utc':time.time()+7200-(time.monotonic()-t)} for j,p,f,t in active]})
        if pending or active:time.sleep(5)
    dump(rt/'result.json',{'complete':len(done)==56 and not failed,'completed':done,'failed':failed,
         'seconds':time.monotonic()-start,'cumulative_budget_seconds':charged+time.monotonic()-start,'git':git()})

if __name__=='__main__':run()

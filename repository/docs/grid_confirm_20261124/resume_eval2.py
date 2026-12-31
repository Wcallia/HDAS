"""User-authorized management repair; run only the 41 never-started frozen jobs."""
from runtime_io import *
from evaluation import jobs,archive_logs
import shutil

def run():
    rt=HERE/'resume2_runtime';rt.mkdir(exist_ok=True)
    write_once(rt/'driver.lock',{'pid':os.getpid(),'utc':time.time()})
    prep=load(HERE/'evidence/RESUME2_PREFLIGHT.json');assert prep['pass']
    charged=prep['budget_charge_before_resume2'];done=prep['completed'].copy()
    resolution=load(HERE/'JOB_RESOLUTION.json');pending=[]
    for j in jobs():
        if j['name'] not in prep['pending']:continue
        out=Path(resolution[j['name']]);assert not (out/'evaluation').exists()
        j['output']=out;j['cmd']=[sys.executable,'-X','utf8','-B',str(HERE/'recovery_worker.py'),
             '--kind',j['kind'],'--output',str(out),'--trace',str(j['trace']),'--seed-start',str(TEST_START),'--episodes',str(TEST_N)]
        pending.append(j)
    assert len(pending)==41
    start=time.monotonic();wall=time.time();active=[];failed=[];last_launch=-1e9
    write_once(rt/'START.json',{'pid':os.getpid(),'utc':wall,'git':git(),'budget_prior_charge':charged,'remaining_jobs':len(pending),
        'reused_jobs':done.copy(),'deadline_utc':wall+43200-charged,'sealed_wait_since_absence_seconds':wall-prep['all_old_processes_absent_verified_utc'],
        'preflight_sha256':sha(HERE/'evidence/RESUME2_PREFLIGHT.json'),'heartbeat_contract':'append-only heartbeat.jsonl; no replace'})
    def heartbeat(phase):
        append_record(rt/'heartbeat.jsonl',{'pid':os.getpid(),'utc':time.time(),'phase':phase,
            'elapsed_execution_seconds':time.monotonic()-start,'cumulative_budget_seconds':charged+time.monotonic()-start,
            'deadline_utc':wall+43200-charged,'completed':done,'failed':failed,'pending_count':len(pending),
            'running':[{'name':j['name'],'pid':p.pid,'elapsed':time.monotonic()-t,'deadline_utc':time.time()+7200-(time.monotonic()-t)} for j,p,f,t in active]})
    heartbeat('archive_surviving_complete_jobs')
    for name in prep['archive_only']:
        t=time.monotonic();archive_logs(Path(resolution[name]))
        append_record(rt/'events.jsonl',{'event':'archive_only','job':name,'seconds':time.monotonic()-t,'utc':time.time(),'evaluation_rerun':False})
        heartbeat('archive_surviving_complete_jobs')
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
            append_record(rt/'events.jsonl',{'event':'start','utc':time.time(),'job':j['name'],'pid':p.pid,'command':j['cmd']})
        for item in list(active):
            j,p,f,t=item;dt=time.monotonic()-t
            if p.poll() is None and dt>7200:p.terminate()
            if p.poll() is not None:
                f.close();active.remove(item);ok=p.returncode==0 and (j['output']/'EVAL_COMPLETE.json').exists()
                row={'job':j['name'],'pid':p.pid,'exit':p.returncode,'seconds':dt,'ok':ok}
                append_record(rt/'events.jsonl',{'event':'exit','utc':time.time(),**row})
                if ok:
                    heartbeat('archiving_completed_job');archive_logs(j['output']);done.append(j['name'])
                else:failed.append(row);pending=[]
        heartbeat('evaluating')
        if pending or active:time.sleep(5)
    write_once(rt/'result.json',{'complete':len(done)==56 and not failed,'completed':done,'failed':failed,
         'seconds':time.monotonic()-start,'cumulative_budget_seconds':charged+time.monotonic()-start,'git':git(),'utc':time.time()})

if __name__=='__main__':run()

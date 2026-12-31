from common import *
import shutil,gzip,argparse

def source_run(kind,seed,probe=False):
    if kind=='hdas':return GRID/'runs'/f'U_s{seed}'
    return OUT/'preflight_runs'/kind if probe else OUT/'training'/f'{kind}_s{seed}'

def prepare(kind,seed,cell,out,probe=False):
    assert not out.exists(),out
    out.mkdir(parents=True);(out/'models').mkdir()
    rule=kind in ['heft','cloud_greedy']
    n,m=CELLS[cell]
    if rule:
        # Rules use native M action indices; preserve production baseline semantics.
        flags=strip_flags(flags_for('hdas',0,0,cell),valued=['--max_servers'])
        manifest={'case':'baseline_'+kind,'seed':0,'steps':0,'flags':flags,'cell':cell,'source_run':None}
    else:
        src=source_run(kind,seed,probe);manifest=load(src/'manifest.json')
        flags=strip_flags(manifest['flags'],valued=['--num_servers','--dag_num_tasks'],switches=['--train_grid_mix','--train_grid_balanced'])
        flags+=['--num_servers',str(m),'--dag_num_tasks',str(n)]
        manifest={**manifest,'flags':flags,'cell':cell,'source_run':str(src),'source_manifest_sha256':sha(src/'manifest.json')}
        for p in (src/'models').glob('*.pt'):shutil.copy2(p,out/'models'/p.name)
        expected=load(src/'complete.json')['checkpoint_sha256']
        assert {p.name:sha(p) for p in (out/'models').glob('*.pt')}==expected
    dump(out/'manifest.json',manifest)
    dump(out/'complete.json',{'steps':manifest['steps'],'checkpoint_sha256':{p.name:sha(p) for p in (out/'models').glob('*.pt')}})

def jobs(probe=False):
    arr=[]
    arms=[('hdas',s) for s in SEEDS]+[('flat',s) for s in SEEDS]+[('madqn',s) for s in SEEDS]+[('heft',0),('cloud_greedy',0)]
    if probe:arms=[('hdas',1),('flat',91993),('madqn',91994),('heft',0),('cloud_greedy',0)]
    for kind,seed in arms:
        for cell,(n,m) in CELLS.items():
            name=f'{kind}_s{seed}_{cell}';out=OUT/('development_probe' if probe else 'eval')/name
            trace=GRID/f'traces/n{n}/settingC_28001-28040' if probe else OUT/f'traces/n{n}/settingC_{TEST_START}-{TEST_START+TEST_N-1}'
            arr.append({'name':name,'kind':kind,'seed':seed,'cell':cell,'output':out,'trace':trace,
                        'cmd':[sys.executable,'-X','utf8','-B',str(HERE/'eval_worker.py'),'--kind',kind,'--output',str(out),
                               '--trace',str(trace),'--seed-start',str(28001 if probe else TEST_START),'--episodes',str(2 if probe else TEST_N)]})
    return arr

def archive_logs(out):
    # Lossless storage of newly generated task logs. Never touches historical outputs.
    directory=(out/'evaluation').resolve();assert directory.is_relative_to(OUT.resolve())
    records=[]
    for pattern in ['exo_seed*.jsonl','actions_seed*.jsonl','decisions_seed*.jsonl','assignments_seed*.jsonl','reward_comp_seed*.jsonl']:
        for p in directory.glob(pattern):
            assert p.resolve().parent==directory
            raw=p.read_bytes();dest=p.with_suffix(p.suffix+'.gz');assert not dest.exists()
            with dest.open('wb') as f:
                with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
            with gzip.open(dest,'rb') as z:assert z.read()==raw
            records.append({'file':p.name,'uncompressed_sha256':sha(p),'gzip_sha256':sha(dest),'raw_bytes':len(raw),'compressed_bytes':dest.stat().st_size})
            p.unlink() # only this run's verified, byte-identical compressed log copy remains
    dump(out/'LOG_ARCHIVE.json',records)

def run(probe=False):
    if not probe:
        freeze=load(HERE/'FINAL_FREEZE.json')
        for p,h in freeze['source_sha256'].items():assert sha(ROOT/p)==h,('final source changed',p)
        for record in freeze['models'].values():
            for p,h in record['files'].items():assert sha(p)==h,('frozen model changed',p)
        assert load(HERE/'evidence/FINAL_INPUT_HASHES.json')['pass']
    alljobs=jobs(probe);runtime=HERE/('development_runtime' if probe else 'runtime');runtime.mkdir(exist_ok=True)
    pending=[];done=[]
    for j in alljobs:
        if (j['output']/'EVAL_COMPLETE.json').exists():done.append(j['name']);continue
        if not j['output'].exists():prepare(j['kind'],j['seed'],j['cell'],j['output'],probe)
        assert not (j['output']/'evaluation').exists(),('partial attempt preserved; recover in new directory',j['name'])
        pending.append(j)
    start=time.monotonic();wall=time.time();active=[];failed=[]
    while pending or active:
        if time.monotonic()-start>43200 or shutil.disk_usage(OUT).free<3*1024**3:
            failed.append({'reason':'stage time or disk budget'});pending=[]
        while pending and len(active)<4 and not failed:
            j=pending.pop(0);lp=runtime/f"eval_{j['name']}.log";assert not lp.exists()
            f=lp.open('w',encoding='utf8');p=subprocess.Popen(j['cmd'],cwd=ROOT,env=child_env(),stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            active.append((j,p,f,time.monotonic()))
            append(runtime/'eval_events.jsonl',{'event':'start','utc':time.time(),'job':j['name'],'pid':p.pid,'command':j['cmd']})
        for item in list(active):
            j,p,f,t=item;elapsed=time.monotonic()-t
            if p.poll() is None and elapsed>7200:p.terminate()
            if p.poll() is not None:
                f.close();active.remove(item)
                ok=p.returncode==0 and (j['output']/'EVAL_COMPLETE.json').exists()
                row={'job':j['name'],'pid':p.pid,'exit':p.returncode,'seconds':elapsed,'ok':ok}
                append(runtime/'eval_events.jsonl',{'event':'exit','utc':time.time(),**row})
                if ok:archive_logs(j['output']);done.append(j['name'])
                else:failed.append(row);pending=[]
        dump(runtime/'eval_heartbeat.json',{'pid':os.getpid(),'utc':time.time(),'phase':'eval','elapsed_execution_seconds':time.monotonic()-start,
             'deadline_utc':wall+43200,'completed':done,'failed':failed,
             'running':[{'name':j['name'],'pid':p.pid,'elapsed':time.monotonic()-t,'deadline_utc':time.time()+7200-(time.monotonic()-t)} for j,p,f,t in active]})
        if pending or active:time.sleep(5)
    result={'complete':len(done)==len(alljobs) and not failed,'completed':done,'failed':failed,'seconds':time.monotonic()-start,'git':git()}
    dump(runtime/'eval_result.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');a=p.parse_args();run(a.probe)

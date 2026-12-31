"""Complete unchanged analysis after this recovery, with a separate delivery journal."""
from runtime_io import *
import psutil
rt=HERE/'delivery2_runtime';rt.mkdir(exist_ok=True)
write_once(rt/'supervisor.lock',{'pid':os.getpid(),'utc':time.time()})
while read_complete(HERE/'resume2_runtime/result.json') is None:
    h=last_record(HERE/'resume2_runtime/heartbeat.jsonl')
    if h and not psutil.pid_exists(h['pid']):
        write_once(rt/'STOPPED.json',{'reason':'driver exited without result; no automatic restart','utc':time.time()});sys.exit(1)
    time.sleep(10)
if not load(HERE/'resume2_runtime/result.json')['complete']:
    write_once(rt/'STOPPED.json',{'reason':'incomplete evaluation; no success claim','utc':time.time()});sys.exit(1)
env=child_env();env['HDAS_GRID_FINAL_RUNTIME']='resume2_runtime';env['HDAS_GRID_DELIVERY_RUNTIME']='delivery2_runtime'
for script in ['finalize.py','delivery_integrity.py','make_report.py','capture_delivery.py']:
    start=time.monotonic();cmd=[sys.executable,'-X','utf8','-B',str(HERE/script)]
    with (rt/(script+'.log')).open('x',encoding='utf8') as f:r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    append_record(rt/'events.jsonl',{'script':script,'exit':r.returncode,'seconds':time.monotonic()-start,'utc':time.time()})
    if r.returncode:
        write_once(rt/'STOPPED.json',{'reason':'postprocessing failed; no success claim','script':script,'exit':r.returncode,'utc':time.time()});sys.exit(r.returncode)
write_once(rt/'COMPLETE.json',{'utc':time.time(),'delivery':load(HERE/'DELIVERY.json')})

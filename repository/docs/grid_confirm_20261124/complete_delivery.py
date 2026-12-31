"""Wait for this already running experiment, then recompute and deliver; never train/evaluate."""
from common import *
import psutil

rt=HERE/'delivery_runtime';rt.mkdir(exist_ok=True)
with (rt/'supervisor.lock').open('x') as f:f.write(str(os.getpid()))
while not (HERE/'recovery_runtime/result.json').exists():
    hp=HERE/'recovery_runtime/heartbeat.json'
    if hp.exists():
        h=load(hp)
        if not psutil.pid_exists(h['pid']):
            dump(rt/'STOPPED.json',{'reason':'recovery driver exited without result; no automatic restart','utc':time.time()});sys.exit(1)
    time.sleep(10)
if not load(HERE/'recovery_runtime/result.json')['complete']:
    dump(rt/'STOPPED.json',{'reason':'incomplete evaluation; preserve all attempts; no additional retry','utc':time.time()});sys.exit(1)
for script in ['finalize.py','delivery_integrity.py','make_report.py','capture_delivery.py']:
    start=time.monotonic();cmd=[sys.executable,'-X','utf8','-B',str(HERE/script)]
    with (rt/(script+'.log')).open('x',encoding='utf8') as f:
        r=subprocess.run(cmd,cwd=ROOT,env=child_env(),stdout=f,stderr=subprocess.STDOUT)
    append(rt/'events.jsonl',{'script':script,'exit':r.returncode,'seconds':time.monotonic()-start,'utc':time.time()})
    if r.returncode:
        dump(rt/'STOPPED.json',{'reason':'postprocessing failed; no success claim','script':script,'exit':r.returncode,'utc':time.time()});sys.exit(r.returncode)
dump(rt/'COMPLETE.json',{'utc':time.time(),'delivery':load(HERE/'DELIVERY.json')})

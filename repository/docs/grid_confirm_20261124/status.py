"""Read-only live status: distinguish full completion markers from stale heartbeats."""
from runtime_io import *
import psutil,collections
from datetime import datetime,timezone,timedelta

resolution=load(HERE/'JOB_RESOLUTION.json');completed=[];partial=[]
for name,path in resolution.items():
    out=Path(path);marker=read_complete(out/'EVAL_COMPLETE.json')
    if marker and marker.get('episodes')==TEST_N:completed.append(name)
    elif (out/'evaluation').exists():
        partial.append({'job':name,'episode_records':len(list((out/'evaluation').glob('exo_hashes_seed*.json')))})
h=last_record(HERE/'resume2_runtime/heartbeat.jsonl')
state={'checked_utc8':datetime.now(timezone(timedelta(hours=8))).isoformat(),
       'completed_jobs':len(completed),'total_jobs':56,'completed_episodes':len(completed)*TEST_N,'total_episodes':11200,
       'completed_by_method':dict(collections.Counter(n.split('_s')[0] for n in completed)),
       'partial_jobs':partial,'heartbeat':h,'heartbeat_age_seconds':time.time()-h['utc'] if h else None,
       'driver_alive':psutil.pid_exists(h['pid']) if h else False,
       'workers_alive':{j['name']:psutil.pid_exists(j['pid']) for j in h.get('running',[])} if h else {},
       'result':read_complete(HERE/'resume2_runtime/result.json'),
       'delivery_complete':read_complete(HERE/'delivery2_runtime/COMPLETE.json'),
       'delivery_stopped':read_complete(HERE/'delivery2_runtime/STOPPED.json'),
       'status_scope':'completion markers only; final integrity requires DELIVERY_INTEGRITY.json'}
print(json.dumps(state,ensure_ascii=False,indent=2))

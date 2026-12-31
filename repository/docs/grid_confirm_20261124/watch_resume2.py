"""Independent observer; its heartbeats also append, never replace a reader's file."""
from runtime_io import *
import psutil
rt=HERE/'resume2_runtime'
while read_complete(rt/'result.json') is None:
    h=last_record(rt/'heartbeat.jsonl')
    if h:
        age=time.time()-h['utc'];alive=psutil.pid_exists(h['pid'])
        for child in h['running']:
            if time.time()>min(child['deadline_utc'],h['deadline_utc'])+15:
                try:
                    p=psutil.Process(child['pid'])
                    if str(HERE/'recovery_worker.py').lower() in ' '.join(p.cmdline()).lower():p.terminate()
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                append_record(rt/'watchdog_events.jsonl',{'event':'own_child_deadline','utc':time.time(),'child':child})
        state={'pid':os.getpid(),'driver_pid':h['pid'],'driver_alive':alive,'heartbeat_age':age,'utc':time.time()}
        append_record(rt/'watchdog.jsonl',state)
        if not alive or age>240:append_record(rt/'attention.jsonl',state)
        if not alive:break
    time.sleep(10)

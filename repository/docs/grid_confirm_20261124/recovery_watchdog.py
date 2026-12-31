"""Observe only registered recovery PIDs; preserve failures and enforce deadline."""
from common import *
import psutil

rt=HERE/'recovery_runtime'
while not (rt/'result.json').exists():
    hp=rt/'heartbeat.json'
    if hp.exists():
        h=load(hp);age=time.time()-h['utc'];alive=psutil.pid_exists(h['pid'])
        for child in h['running']:
            if time.time()>min(child['deadline_utc'],h['deadline_utc'])+15:
                try:
                    p=psutil.Process(child['pid'])
                    if str(HERE/'recovery_worker.py').lower() in ' '.join(p.cmdline()).lower():p.terminate()
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                append(rt/'watchdog_events.jsonl',{'event':'own_child_deadline','utc':time.time(),'child':child})
        state={'pid':os.getpid(),'driver_pid':h['pid'],'driver_alive':alive,'heartbeat_age':age,'utc':time.time()}
        dump(rt/'watchdog_heartbeat.json',state)
        if not alive or age>240:dump(rt/'ATTENTION_REQUIRED.json',state)
        if not alive:break
    time.sleep(10)

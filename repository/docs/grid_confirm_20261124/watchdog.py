"""Independent observer for this experiment's explicit driver/child PIDs only."""
from common import *
import psutil

def main():
    while True:
        found=False;states=[]
        for phase in ['train','eval']:
            hp=HERE/f'runtime/{phase}_heartbeat.json'
            if not hp.exists():continue
            h=load(hp);age=time.time()-h['utc'];pid=h['pid'];alive=psutil.pid_exists(pid)
            ended=(HERE/f'runtime/{phase}_result.json').exists()
            states.append({'phase':phase,'driver_pid':pid,'alive':alive,'heartbeat_age':age,'ended':ended})
            if not ended:
                found=True
                for child in h.get('running',[]):
                    if time.time()>child['deadline_utc']+15:
                        try:
                            proc=psutil.Process(child['pid'])
                            if str(HERE).lower() in ' '.join(proc.cmdline()).lower():proc.terminate()
                        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                        append(HERE/'runtime/watchdog_events.jsonl',{'utc':time.time(),'event':'own_child_deadline','child':child})
                if not alive or age>180:
                    dump(HERE/'runtime/ATTENTION_REQUIRED.json',{'utc':time.time(),'phase':phase,'driver_alive':alive,'heartbeat_age':age})
        dump(HERE/'runtime/watchdog_heartbeat.json',{'pid':os.getpid(),'utc':time.time(),'states':states})
        if not found and (HERE/'runtime/train_result.json').exists():break
        time.sleep(10)

if __name__=='__main__':main()

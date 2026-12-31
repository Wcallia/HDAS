"""One-shot watchdog for preregistered acceptance, training and paired evaluation."""
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from common import *


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    start=time.perf_counter()
    OUT.mkdir(exist_ok=False)
    EVIDENCE.mkdir(exist_ok=False)
    status=dict(started=utc(),git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                status="running",phase="accept",jobs=[],active={},
                limits=dict(training=TRAIN_CAP,per_seed=SEED_CAP,acceptance=ACCEPT_CAP,
                            evaluation=EVAL_CAP,per_eval_job=EVAL_JOB_CAP,eval_workers=EVAL_WORKERS))
    live={}
    def save():
        status["elapsed_seconds"]=time.perf_counter()-start
        dump(EVIDENCE/"status.json",status)
    def launch(name,args,deadline):
        path=EVIDENCE/"logs"/(name+".log")
        path.parent.mkdir(parents=True,exist_ok=True)
        log=path.open("w",encoding="utf-8")
        env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1")
        child=subprocess.Popen([sys.executable,"-B","-u",str(DOC/"worker.py"),*args],
                               cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        live[name]=(child,log,time.perf_counter(),deadline)
        status["active"][name]=dict(pid=child.pid,started=utc())
        save()
    def reap():
        for name,(child,log,t0,deadline) in list(live.items()):
            if child.poll() is None and time.perf_counter()>=deadline:
                child.kill()
                child.wait(timeout=5)
                raise TimeoutError("hard wall deadline "+name)
            if child.poll() is not None:
                code=child.returncode
                log.close()
                status["jobs"].append(dict(name=name,exit_code=code,seconds=time.perf_counter()-t0,finished=utc()))
                del live[name]
                del status["active"][name]
                save()
                require(code==0,"worker failed "+name+" exit "+str(code))
        save()
    def one(name,args,deadline):
        launch(name,args,deadline)
        while live:
            reap()
            if live:
                time.sleep(1)
    train_end=start+TRAIN_CAP
    try:
        save()
        one("accept",["accept"],min(train_end,time.perf_counter()+ACCEPT_CAP))
        require(load(EVIDENCE/"accept/result.json")["pass_gate"],"acceptance incomplete")
        status["phase"]="train"
        for seed in SEEDS:
            for arm in ("A","B"):
                require(time.perf_counter()<train_end,"train wall deadline")
                one(f"train_{arm}_s{seed}",["train",arm,str(seed)],
                    min(train_end,time.perf_counter()+SEED_CAP))
        status["training_seconds"]=time.perf_counter()-start
        status["phase"]="traces"
        eval_start=time.perf_counter()
        eval_end=eval_start+EVAL_CAP
        one("traces",["traces"],min(eval_end,time.perf_counter()+TRACE_CAP))
        status["phase"]="eval"
        queue=list(jobs())
        while queue or live:
            require(time.perf_counter()<eval_end,"evaluation wall deadline")
            while queue and len(live)<EVAL_WORKERS:
                arm,seed,sc=queue.pop(0)
                launch("eval_"+job_name(arm,seed,sc),["eval",arm,str(seed),sc],
                       min(eval_end,time.perf_counter()+EVAL_JOB_CAP))
            reap()
            if live:
                time.sleep(1)
        status["phase"]="aggregate"
        one("aggregate",["aggregate"],eval_end)
        status["evaluation_seconds"]=time.perf_counter()-eval_start
        status["status"]="complete"
        status["verdict"]=load(EVIDENCE/"result.json")["verdict"]
    except Exception as exc:
        status.update(status="budget_stop" if isinstance(exc,TimeoutError) else "failed",reason=str(exc))
    finally:
        for name,(child,log,t0,deadline) in list(live.items()):
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            log.close()
            status["jobs"].append(dict(name=name,exit_code=child.returncode,
                                      seconds=time.perf_counter()-t0,interrupted=True))
        status["active"]={}
        status["finished"]=utc()
        save()
    print(__import__("json").dumps(status),flush=True)
    return 0 if status["status"]=="complete" else 2


if __name__=="__main__":
    sys.exit(main())

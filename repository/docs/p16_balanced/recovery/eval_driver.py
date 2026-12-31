"""Evaluation recovery driver for P16 balanced development run.
Resumes the evaluation phase under frozen models, frozen traces, and exact 4-worker concurrency.
Monitors cumulative evaluation wall-clock budget (14400s cap), records isolated evidence,
and executes exact rational threshold verification upon completion.
"""
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parents[1] / ".venv_hdas/Lib/site-packages"), str(ROOT), str(DOC), str(HERE)]

import common
import settings
settings.configure()

EVAL_WORKERS = common.EVAL_WORKERS  # 4
EVAL_JOB_CAP = common.EVAL_JOB_CAP  # 1800.0s
EVAL_CAP = common.EVAL_CAP          # 14400.0s
ACTUAL = settings.ACTUAL
OLD_EVAL_CHARGE = 550.42            # Prior evaluation time before server reboot
REMAINING_EVAL = EVAL_CAP - OLD_EVAL_CHARGE

def utc():
    return datetime.now(timezone.utc).isoformat()

def main():
    t0 = time.perf_counter()
    eval_deadline_monotonic = t0 + REMAINING_EVAL
    
    status_path = ACTUAL / 'status.json'
    state = json.loads(status_path.read_text(encoding='utf-8'))
    
    # Identify already completed evaluation jobs
    completed_names = set()
    for j in state.get('jobs', []):
        if j.get('name', '').startswith('eval_') and j.get('exit_code') == 0:
            completed_names.add(j['name'])
            
    # Also verify on-disk evidence in actual/eval
    eval_ev_dir = ACTUAL / 'eval'
    if eval_ev_dir.exists():
        for d in eval_ev_dir.iterdir():
            if (d / 'summary.json').exists() and (d / 'workflows.jsonl.gz').exists():
                completed_names.add(f'eval_{d.name}')
                
    print(f"Identified {len(completed_names)} already completed and verified baseline jobs: {sorted(completed_names)}")
    
    # Filter remaining jobs from pre-registered common.jobs()
    all_eval_jobs = []
    for arm, seed, sc in common.jobs():
        name = 'eval_' + common.job_name(arm, seed, sc)
        all_eval_jobs.append((name, arm, seed, sc))
        
    queue = [item for item in all_eval_jobs if item[0] not in completed_names]
    print(f"Total jobs: {len(all_eval_jobs)}, Completed: {len(completed_names)}, Remaining to execute: {len(queue)}")
    assert len(all_eval_jobs) == 64
    assert len(completed_names) == 8
    assert len(queue) == 56
    
    # Update state for evaluation recovery
    state['status'] = 'running'
    state['phase'] = 'eval'
    state['eval_recovery_pid'] = os.getpid()
    state['evaluation_limit'] = EVAL_CAP
    state['prior_evaluation_charged_seconds'] = OLD_EVAL_CHARGE
    state['eval_deadline_monotonic'] = eval_deadline_monotonic
    state['eval_deadline_utc'] = (datetime.now(timezone.utc) + timedelta(seconds=REMAINING_EVAL)).isoformat()
    state['active'] = {}
    
    # Keep completed jobs and clean up interrupted records
    cleaned_jobs = [j for j in state.get('jobs', []) if j.get('name') in completed_names or not j.get('name', '').startswith('eval_')]
    state['jobs'] = cleaned_jobs
    
    live = {}
    
    def save():
        now = time.perf_counter()
        elapsed_eval = OLD_EVAL_CHARGE + (now - t0)
        state.update(
            heartbeat_utc=utc(),
            heartbeat_monotonic=now,
            evaluation_charged_seconds=elapsed_eval,
            evaluation_seconds=elapsed_eval,
            recovery_eval_elapsed_seconds=now - t0
        )
        settings.atomic(status_path, state)
        
    def launch(name, arm, seed, sc):
        now = time.perf_counter()
        deadline = min(eval_deadline_monotonic, now + EVAL_JOB_CAP)
        if now >= eval_deadline_monotonic:
            raise TimeoutError("Evaluation phase wall-clock limit reached")
            
        (ACTUAL / 'logs').mkdir(exist_ok=True)
        log_path = ACTUAL / 'logs' / f'{name}.log'
        log = log_path.open('w', encoding='utf-8')
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        
        args = ['eval', arm, str(seed), sc]
        child = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'worker.py'), *args],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        live[name] = (child, log, now, deadline)
        state['active'][name] = dict(
            pid=child.pid,
            started=utc(),
            start_monotonic=now,
            deadline_monotonic=deadline,
            deadline_utc=(datetime.now(timezone.utc) + timedelta(seconds=deadline - now)).isoformat()
        )
        save()
        print(f"[{utc()}] Launched {name} (PID {child.pid})", flush=True)

    def reap():
        now = time.perf_counter()
        if now >= eval_deadline_monotonic:
            raise TimeoutError("Evaluation phase wall-clock limit reached")
            
        for name, (child, log, start, deadline) in list(live.items()):
            if child.poll() is None and now >= deadline:
                child.kill()
                child.wait(timeout=10)
                raise TimeoutError(f"Job wall-clock hard limit: {name}")
                
            if child.poll() is not None:
                ret = child.returncode
                elapsed = now - start
                log.close()
                row = dict(name=name, pid=child.pid, exit_code=ret, seconds=elapsed, finished=utc())
                del live[name]
                del state['active'][name]
                state['jobs'].append(row)
                save()
                print(f"[{utc()}] Job finished: {name} (Exit code {ret}, Elapsed {elapsed:.2f}s)", flush=True)
                if ret != 0:
                    raise RuntimeError(f"Worker failed {name} with exit code {ret}")
        save()

    try:
        save()
        print(f"Starting evaluation concurrency loop with up to {EVAL_WORKERS} workers...")
        while queue or live:
            while queue and len(live) < EVAL_WORKERS:
                name, arm, seed, sc = queue.pop(0)
                launch(name, arm, seed, sc)
            reap()
            if live:
                time.sleep(0.5)
                
        print("All 64 evaluation jobs completed successfully! Proceeding to aggregation...")
        state['phase'] = 'aggregate'
        save()
        
        # Run independent aggregation and exact rational verification
        print("Running independent metrics verification...")
        from independent import main as independent_main, verify_gates
        independent_main()
        
        # Run frozen worker aggregate
        print("Running worker aggregate...")
        import importlib.util
        spec = importlib.util.spec_from_file_location('p16_frozen_worker', settings.DOC / 'worker.py')
        frozen_worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen_worker)
        sys.argv = [str(HERE / 'worker.py'), 'aggregate']
        frozen_worker.main()
        
        print("Verifying exact-rational gates...")
        verify_gates()
        
        state.update(
            status='complete',
            verdict=common.load(ACTUAL / 'result.json')['verdict'],
            finished=utc()
        )
        save()
        print("\n=======================================================")
        print(f"P16 EVALUATION AND VERIFICATION COMPLETE! VERDICT: {state['verdict']}")
        print("=======================================================\n")
        
    except BaseException as exc:
        tb = traceback.format_exc()
        is_timeout = isinstance(exc, TimeoutError)
        term_status = 'budget_stop' if is_timeout else 'technical_stop'
        state.update(status=term_status, reason=repr(exc), traceback=tb)
        print(f"Evaluation terminated with {term_status}: {repr(exc)}")
        print(tb)
        save()
    finally:
        for name, (child, log, start, deadline) in list(live.items()):
            if child.poll() is None:
                child.kill()
                try:
                    child.wait(timeout=5)
                except Exception:
                    pass
            log.close()
        state['active'] = {}
        save()
        
    return 0 if state.get('status') == 'complete' else 2

if __name__ == '__main__':
    sys.exit(main())

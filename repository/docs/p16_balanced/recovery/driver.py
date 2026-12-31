"""Budgeted sequential training then fixed-queue evaluation. No retry paths.
Enhanced with robust status writes, bounded retries, isolated teardown window, and terminal fallback.
"""
import subprocess
import traceback
from datetime import timedelta
from settings import *
from common import *

# Allow sandbox test environment to specify custom caps without modifying defaults
ACCEPT_CAP = float(os.environ.get('OVERRIDE_ACCEPT_CAP', ACCEPT_CAP))
SEED_CAP = float(os.environ.get('OVERRIDE_SEED_CAP', SEED_CAP))
TRACE_CAP = float(os.environ.get('OVERRIDE_TRACE_CAP', TRACE_CAP))
EVAL_JOB_CAP = float(os.environ.get('OVERRIDE_EVAL_JOB_CAP', EVAL_JOB_CAP))
EVAL_CAP = float(os.environ.get('OVERRIDE_EVAL_CAP', EVAL_CAP))

def safe_load_json(path, max_retries=5):
    """Resilient read of json file on Windows against transient sharing violations."""
    for attempt in range(max_retries):
        try:
            return load(path)
        except (OSError, json.JSONDecodeError):
            if attempt == max_retries - 1:
                raise
            time.sleep(0.020)

def main():
    launch = load(ACTUAL / 'launch.json')
    t0 = launch['start_monotonic']
    train_end = launch['training_deadline_monotonic']
    while not (ACTUAL / 'watchdog_ready.json').exists():
        require(time.perf_counter() - t0 < 20, 'watchdog setup timeout')
        time.sleep(.1)
    state = dict(status='running', phase='preflight', pid=os.getpid(), supervisor_pid=launch['pid'],
                 started=utc(), git_commit=launch['git_commit'], original_charge_seconds=OLD_CHARGE,
                 phase_deadline_monotonic=train_end, jobs=[], active={},
                 reused=['A_s1', 'B_s1', 'A_s2', 'B_s2', 'A_s3'],
                 training_limit=TRAIN_CAP, evaluation_limit=EVAL_CAP)
    live = {}
    eval_t0 = None

    def save(deadline_monotonic=None):
        now = time.perf_counter()
        # Ensure training charges do not count teardown overhead beyond phase deadline
        active_phase_time = min(now, state['phase_deadline_monotonic']) - t0
        training_time = state.get('training_recovery_seconds', active_phase_time)
        state.update(heartbeat_utc=utc(), heartbeat_monotonic=now, recovery_elapsed_seconds=now - t0,
                     training_charged_seconds=OLD_CHARGE + training_time,
                     phase_deadline_utc=(datetime.now(timezone.utc) + timedelta(seconds=state['phase_deadline_monotonic'] - now)).isoformat())
        if eval_t0 is not None:
            state['evaluation_seconds'] = now - eval_t0
        dl = deadline_monotonic if deadline_monotonic is not None else state.get('phase_deadline_monotonic')
        atomic(ACTUAL / 'status.json', state, deadline_monotonic=dl)

    def launch_job(name, args, cap):
        now = time.perf_counter()
        deadline = min(state['phase_deadline_monotonic'], now + cap)
        require(now < deadline, 'phase budget exhausted')
        (ACTUAL / 'logs').mkdir(exist_ok=True)
        log = (ACTUAL / 'logs' / f'{name}.log').open('x', encoding='utf-8')
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
        child = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'worker.py'), *args],
                                 cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        live[name] = (child, log, now, deadline)
        state['active'][name] = dict(pid=child.pid, started=utc(), start_monotonic=now, deadline_monotonic=deadline,
                                     deadline_utc=(datetime.now(timezone.utc) + timedelta(seconds=deadline - now)).isoformat())
        event('job_start', name=name, **state['active'][name])
        save()

    def reap():
        now = time.perf_counter()
        wd = safe_load_json(ACTUAL / 'watchdog.json')
        require(now - wd['heartbeat_monotonic'] < 30, 'supervisor heartbeat stale')
        if now >= state['phase_deadline_monotonic']:
            raise TimeoutError('phase hard limit')
        for name, (child, log, start, deadline) in list(live.items()):
            if child.poll() is None and now >= deadline:
                raise TimeoutError('job hard limit ' + name)
            if child.poll() is not None:
                row = dict(name=name, pid=child.pid, exit_code=child.returncode, seconds=now - start, finished=utc())
                log.close()
                del live[name]
                del state['active'][name]
                state['jobs'].append(row)
                event('job_exit', **row)
                save()
                require(child.returncode == 0, 'worker failed ' + name + ' exit ' + str(child.returncode))
        save()

    def one(name, args, cap):
        launch_job(name, args, cap)
        poll_sleep = float(os.environ.get('OVERRIDE_DRIVER_POLL', '0.05'))
        while live:
            reap()
            if live:
                time.sleep(poll_sleep)

    try:
        save()
        one('preflight', ['preflight'], ACCEPT_CAP)
        require(load(ACTUAL / 'preflight.json')['pass_gate'], 'preflight incomplete')

        skip_train = os.environ.get('TEST_SKIP_TRAIN') == '1'
        if not skip_train:
            state['phase'] = 'train'
            for arm, seed in [('B', 3), ('A', 4), ('B', 4)]:
                now = time.perf_counter()
                if now >= train_end:
                    raise TimeoutError('phase budget exhausted')
                job_cap = min(train_end - now, SEED_CAP)
                job_n = f'train_{arm}_s{seed}' + ('_restart3' if (arm, seed) == ('B', 3) else '')
                one(job_n, ['train', arm, str(seed)], job_cap)
            state['phase'] = 'verify_training'
            one('verify_training', ['verify_training'], ACCEPT_CAP)
            require(load(ACTUAL / 'training_integrity.json')['pass_gate'], 'training integrity')
            state['training_recovery_seconds'] = time.perf_counter() - t0
        else:
            state['training_recovery_seconds'] = 0.0

        eval_t0 = time.perf_counter()
        state['phase'] = 'traces'
        state['phase_deadline_monotonic'] = eval_t0 + EVAL_CAP
        one('traces', ['traces'], TRACE_CAP)

        state['phase'] = 'eval'
        state['phase_deadline_monotonic'] = eval_t0 + EVAL_CAP
        save()

        queue = list(jobs())
        poll_sleep = float(os.environ.get('OVERRIDE_DRIVER_POLL', '0.05'))

        while queue or live:
            while queue and len(live) < EVAL_WORKERS:
                arm, seed, sc = queue.pop(0)
                launch_job('eval_' + job_name(arm, seed, sc), ['eval', arm, str(seed), sc], EVAL_JOB_CAP)
                if os.environ.get('TEST_DRIVER_HANG_BEFORE_PHASE_DEADLINE') == '1':
                    state['driver_hang_monotonic'] = time.perf_counter()
                    save()
                    # Hang driver to simulate hung driver before phase deadline
                    time.sleep(120)
            reap()
            if live:
                time.sleep(poll_sleep)

        state['phase'] = 'aggregate'
        one('aggregate', ['aggregate'], EVAL_CAP)
        state.update(status='complete', verdict=load(ACTUAL / 'result.json')['verdict'])
    except BaseException as exc:
        tb = traceback.format_exc()
        is_timeout = isinstance(exc, TimeoutError)
        term_status = 'budget_stop' if is_timeout else 'technical_stop'
        term_reason = repr(exc)
        state.update(status=term_status, reason=term_reason, traceback=tb)
        event('stop', reason=term_reason, traceback=tb)
        try:
            (ACTUAL / 'driver_crash_diagnostics.log').write_text(f"{utc()} PID {os.getpid()}: {term_reason}\n{tb}", encoding='utf-8')
        except Exception:
            pass
    finally:
        # 1. Immediately terminate and clean up all child workers
        for name, (child, log, start, deadline) in list(live.items()):
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=10)
            except Exception:
                pass
            log.close()
            row = dict(name=name, pid=child.pid, exit_code=child.returncode, seconds=time.perf_counter() - start, interrupted=True, finished=utc())
            state['jobs'].append(row)
            event('job_exit', **row)
        state['active'] = {}
        state['finished'] = utc()

        # 2. Isolated, bounded teardown persistence:
        # Teardown has its own independent bounded deadline TEARDOWN_CAP (default 10s).
        teardown_t0 = time.perf_counter()
        teardown_deadline = teardown_t0 + TEARDOWN_CAP

        # Support test injection: delayed write after job exit
        teardown_sleep = float(os.environ.get('TEST_TEARDOWN_SLEEP', '0'))
        if teardown_sleep > 0:
            time.sleep(teardown_sleep)

        # Support test injection: driver hangs during teardown
        if os.environ.get('TEST_DRIVER_HANG_TEARDOWN') == '1':
            time.sleep(60)

        state['teardown_elapsed_seconds'] = time.perf_counter() - teardown_t0

        status_persisted = False
        try:
            save(deadline_monotonic=teardown_deadline)
            status_persisted = True
        except Exception as write_err:
            try:
                (ACTUAL / 'teardown_write_error.log').write_text(f"{utc()}: {repr(write_err)}\n{traceback.format_exc()}", encoding='utf-8')
            except Exception:
                pass

        # 3. If primary status.json is still unpersisted, save isolated terminal record
        if not status_persisted:
            try:
                term_record = dict(state, terminal_rescue=True)
                atomic(ACTUAL / 'terminal_state.json', term_record, deadline_monotonic=teardown_deadline)
                if state.get('status') == 'budget_stop':
                    atomic(ACTUAL / 'terminal_budget_stop.json', term_record, deadline_monotonic=teardown_deadline)
            except Exception:
                pass

    return 0 if state['status'] == 'complete' else 2

if __name__ == '__main__':
    sys.exit(main())

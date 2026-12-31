"""Independent single-use Windows watchdog; owns the entire process tree.
Enhanced with resilient status polling, directory ownership protection, bounded teardown window,
active job termination at phase deadline, and fallback terminal status persistence.
"""
import ctypes
from ctypes import wintypes as w
import subprocess
import traceback
import psutil
from settings import *

class Basic(ctypes.Structure):
    _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                ('LimitFlags', w.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t),
                ('ActiveProcessLimit', w.DWORD), ('Affinity', ctypes.c_size_t), ('PriorityClass', w.DWORD), ('SchedulingClass', w.DWORD)]

class IO(ctypes.Structure):
    _fields_ = [(k, ctypes.c_ulonglong) for k in ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

class Extended(ctypes.Structure):
    _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', IO), ('ProcessMemoryLimit', ctypes.c_size_t),
                ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

def safe_load_status(path, max_retries=3):
    """Resilient read of status.json on Windows against transient sharing violations."""
    for attempt in range(max_retries):
        try:
            return common.load(path)
        except (OSError, json.JSONDecodeError):
            if attempt == max_retries - 1:
                raise
            time.sleep(0.020)

def acquire_ownership(target_dir):
    """Attempt exclusive ownership of target_dir.
    Returns True if successfully created and owned; False if directory already exists.
    """
    try:
        target_dir.mkdir(parents=True, exist_ok=False)
        return True
    except FileExistsError:
        return False
    except OSError as e:
        if getattr(e, 'winerror', None) == 183:  # ERROR_ALREADY_EXISTS
            return False
        raise

def terminate_running_jobs(driver_pid, active_jobs=None):
    """Terminate all running child jobs and their descendant processes owned by driver at phase deadline.
    Returns: (kill_issued_monotonic, job_exit_monotonic, cleanup_records)
    """
    kill_issued = time.perf_counter()
    candidates = {}
    
    # 1. Inspect active jobs recorded in status.json
    if active_jobs and isinstance(active_jobs, dict):
        for name, job_info in active_jobs.items():
            if isinstance(job_info, dict) and 'pid' in job_info:
                candidates[job_info['pid']] = name

    # 2. Inspect OS child processes of the driver process
    try:
        driver_proc = psutil.Process(driver_pid)
        for child_proc in driver_proc.children(recursive=True):
            if child_proc.pid not in candidates:
                candidates[child_proc.pid] = f"child_proc_{child_proc.pid}"
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    procs_to_wait = []
    for pid, name in candidates.items():
        try:
            p = psutil.Process(pid)
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                # Terminate any sub-children first
                for sub in p.children(recursive=True):
                    try:
                        sub.kill()
                    except Exception:
                        pass
                p.kill()
                procs_to_wait.append((name, pid, p))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    cleaned = []
    job_exit = time.perf_counter()
    for name, pid, p in procs_to_wait:
        try:
            p.wait(timeout=3.0)
            ec = p.returncode
        except Exception:
            ec = -1
        t_exit = time.perf_counter()
        job_exit = max(job_exit, t_exit)
        cleaned.append({
            'name': name,
            'pid': pid,
            'exit_code': ec,
            'terminated_by_watchdog': True,
            'kill_issued_monotonic': kill_issued,
            'job_exit_monotonic': t_exit
        })

    # If no live child jobs were present, job_exit equals kill_issued
    if not procs_to_wait:
        job_exit = kill_issued

    return kill_issued, job_exit, cleaned

def main():
    t0 = time.perf_counter()
    
    # 1. Exclusive directory ownership check:
    if not acquire_ownership(ACTUAL):
        sys.stderr.write(f"[ERROR] Output directory '{ACTUAL}' already exists. "
                         f"Refusing duplicate launch to protect existing run records.\n")
        sys.stderr.flush()
        return 2

    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    api.SetInformationJobObject.restype = w.BOOL
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.AssignProcessToJobObject.restype = w.BOOL
    api.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
    api.TerminateJobObject.restype = w.BOOL
    api.CloseHandle.argtypes = [w.HANDLE]
    api.CloseHandle.restype = w.BOOL

    job = None
    child = None
    log = None
    state = dict(status='starting', pid=os.getpid(), started=utc())
    
    # Phase deadline & teardown tracking
    phase_deadline_triggered = False
    kill_issued_monotonic = None
    job_exit_monotonic = None
    cleanup_result = []
    teardown_deadline_monotonic = None
    phase_deadline_recorded = None

    try:
        launch = dict(pid=os.getpid(), started=utc(), start_monotonic=t0,
                      training_deadline_monotonic=t0 + REMAINING_TRAIN, old_charge_seconds=OLD_CHARGE,
                      training_limit=common.TRAIN_CAP, evaluation_limit=common.EVAL_CAP,
                      training_remaining_seconds=REMAINING_TRAIN,
                      git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=common.ROOT, text=True).strip())
        state.update(started=launch['started'])
        atomic(ACTUAL / 'launch.json', launch)
        event('supervisor_start', **launch)

        job = api.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000
        if not api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        atomic(ACTUAL / 'watchdog.json', dict(state, heartbeat_utc=utc(), heartbeat_monotonic=time.perf_counter()))
        log = (ACTUAL / 'driver.log').open('x', encoding='utf-8')
        child = subprocess.Popen([sys.executable, '-B', '-u', str(HERE / 'driver.py')], cwd=common.ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)
        state.update(driver_pid=child.pid, status='running')
        if not api.AssignProcessToJobObject(job, w.HANDLE(int(child._handle))):
            child.kill()
            child.wait(timeout=5)
            raise ctypes.WinError(ctypes.get_last_error())
        atomic(ACTUAL / 'watchdog_ready.json', dict(driver_pid=child.pid, job_kill_on_close=True, time=utc()))
        event('driver_start', driver_pid=child.pid, job_kill_on_close=True)

        heartbeat_timeout = float(os.environ.get('OVERRIDE_HEARTBEAT_TIMEOUT', 30.0))
        poll_interval = float(os.environ.get('OVERRIDE_WATCHDOG_POLL', '0.05'))
        last_watchdog_hb = 0.0

        while child.poll() is None:
            now = time.perf_counter()
            if now - last_watchdog_hb >= 0.5:
                atomic(ACTUAL / 'watchdog.json', dict(state, heartbeat_utc=utc(), heartbeat_monotonic=now, elapsed_seconds=now - t0))
                last_watchdog_hb = now
            path = ACTUAL / 'status.json'
            if path.exists():
                ds = safe_load_status(path)
                driver_heartbeat = ds.get('heartbeat_monotonic', now)
                phase_deadline = ds.get('phase_deadline_monotonic', t0 + REMAINING_TRAIN)
                phase_deadline_recorded = phase_deadline

                if not phase_deadline_triggered:
                    # Heartbeat check prior to phase deadline
                    if now - driver_heartbeat > heartbeat_timeout:
                        raise TimeoutError(f'driver heartbeat stale >{heartbeat_timeout}s')
                    
                    if now >= phase_deadline:
                        # 2. Phase deadline reached! Even if driver is hung, watchdog must terminate
                        # all running jobs and their descendant processes.
                        phase_deadline_triggered = True
                        active_dict = ds.get('active', {})
                        kill_issued_monotonic, job_exit_monotonic, cleanup_result = terminate_running_jobs(child.pid, active_dict)
                        
                        # Teardown window is strictly reserved for writing final status after jobs confirmed exited
                        teardown_deadline_monotonic = job_exit_monotonic + TEARDOWN_CAP
                        state.update(
                            phase_deadline_monotonic=phase_deadline,
                            kill_issued_monotonic=kill_issued_monotonic,
                            job_exit_monotonic=job_exit_monotonic,
                            cleanup_result=cleanup_result,
                            teardown_deadline_monotonic=teardown_deadline_monotonic
                        )
                        event('watchdog_phase_deadline_enforced',
                              phase_deadline=phase_deadline,
                              kill_issued_monotonic=kill_issued_monotonic,
                              job_exit_monotonic=job_exit_monotonic,
                              cleanup_count=len(cleanup_result))
                else:
                    # In teardown window! Teardown window is strictly reserved for final status write.
                    current_st = ds.get('status')
                    if current_st in ('complete', 'budget_stop'):
                        # Driver successfully wrote final status within teardown window
                        pass
                    elif now >= teardown_deadline_monotonic:
                        # Teardown window expired and driver failed to write final status (hung driver)
                        raise TimeoutError(f'driver exceeded bounded teardown window ({TEARDOWN_CAP}s) after phase deadline')
            elif now - t0 > 30:
                raise TimeoutError('driver did not create heartbeat')
            time.sleep(poll_interval)

        # Inspect driver final status upon exit
        driver_st = None
        path = ACTUAL / 'status.json'
        if path.exists():
            try:
                ds = safe_load_status(path)
                driver_st = ds.get('status')
            except Exception:
                pass
        if driver_st is None or driver_st == 'running':
            # Check for isolated terminal record if status.json is unavailable or stuck in running
            for term_fn in ['terminal_state.json', 'terminal_budget_stop.json', 'terminal_watchdog_stop.json']:
                term_path = ACTUAL / term_fn
                if term_path.exists():
                    try:
                        ts = common.load(term_path)
                        driver_st = ts.get('status')
                        break
                    except Exception:
                        pass

        state.update(status='complete' if (child.returncode == 0 and driver_st == 'complete') else 'stopped',
                     driver_exit_code=child.returncode,
                     driver_final_status=driver_st)
    except BaseException as exc:
        tb = traceback.format_exc()
        is_phase_or_teardown = isinstance(exc, TimeoutError) and ('phase' in str(exc) or 'teardown' in str(exc))
        term_status = 'budget_stop' if is_phase_or_teardown else 'technical_stop'
        state.update(status=term_status, reason=repr(exc), traceback=tb)
        try:
            (ACTUAL / 'supervisor_crash_diagnostics.log').write_text(f"{utc()} PID {os.getpid()}: {repr(exc)}\n{tb}", encoding='utf-8')
        except Exception:
            pass
        if job:
            api.TerminateJobObject(job, 125)
        if child:
            try:
                child.wait(timeout=10)
            except Exception:
                pass
            state['driver_exit_code'] = child.returncode

        # If driver hung or failed to persist final status, watchdog records budget_stop, reason, and cleanup
        t_persisted = time.perf_counter()
        state['final_status_persisted_monotonic'] = t_persisted
        try:
            watchdog_record = {
                'status': term_status,
                'reason': repr(exc),
                'terminated_by_watchdog': True,
                'driver_pid': child.pid if child else None,
                'supervisor_pid': os.getpid(),
                'finished': utc(),
                'elapsed_seconds': t_persisted - t0,
                'final_status_persisted_monotonic': t_persisted,
                'phase_deadline_monotonic': phase_deadline_recorded,
                'kill_issued_monotonic': kill_issued_monotonic,
                'job_exit_monotonic': job_exit_monotonic,
                'cleanup': cleanup_result,
                'traceback': tb
            }
            # Write both terminal fallback and update primary status.json
            atomic(ACTUAL / 'terminal_watchdog_stop.json', watchdog_record)
            atomic(ACTUAL / 'status.json', watchdog_record)
        except Exception:
            pass

        state['driver_final_status'] = term_status
    finally:
        if job:
            api.CloseHandle(job)
        if log:
            log.close()
        state.update(finished=utc(), elapsed_seconds=time.perf_counter() - t0, heartbeat_utc=utc(), heartbeat_monotonic=time.perf_counter())
        try:
            if ACTUAL.exists():
                atomic(ACTUAL / 'watchdog.json', state)
        except Exception:
            pass
        event('supervisor_finish', **state)
    return 0 if state['status'] == 'complete' else 2

if __name__ == '__main__':
    sys.exit(main())

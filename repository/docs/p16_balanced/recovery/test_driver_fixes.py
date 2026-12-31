"""Regression test suite for P16 recovery driver and supervisor fixes.

Test cases covered:
1. normal_exit: Standard complete execution of mock pipeline.
2. concurrent_io: Resilient writes during high-frequency concurrent status polling.
3. injected_single_failure: Injected single PermissionError(13), verifies bounded retry recovery.
4. persistent_write_failure: Injected persistent failure, verifies terminal snapshot and cleanup.
5. heartbeat_timeout: Frozen driver heartbeat, verifies watchdog timeout detection and job tree termination.
6. job_timeout: Single job hanging beyond its individual cap while phase budget is ample.
7. phase_budget_timeout: Active job running when phase budget expires. Driver terminates job and persists budget_stop.
8. teardown_delay_5s: Active job running when phase budget expires, child terminated, driver delays 5s before writing
   final status. Watchdog allows bounded teardown window, driver persists budget_stop.
9. driver_hang_teardown: Active job running when phase budget expires, child terminated, driver hangs during teardown.
   Watchdog detects teardown window expiration, forcibly terminates driver, and writes fallback record.
10. hung_driver_running_job_phase_deadline: [NEW REGRESSION]
    True fault scenario: Driver hangs while mock worker job is actively running.
    Preconditions asserted: Worker job is confirmed started and still alive, driver is confirmed hung before phase deadline.
    Watchdog enforcement: At phase deadline, watchdog directly terminates running job and child processes.
    Teardown window: Confirms job exit, reserves teardown window strictly for status write.
    Fallback persistence: Hung driver cannot write; watchdog forcibly terminates driver and persists budget_stop,
    reason, cleanup results, and monotonic timestamps.
    Monotonic clock verification: Uses identical monotonic clock across all events (job_start, driver_hang, phase_deadline,
    kill_issued, job_exit, final_status_persisted) with fixed pre-run tolerances.
11. duplicate_launch_after_complete: Duplicate launch against completed directory.
12. duplicate_launch_during_run: Duplicate launch while first run is actively executing.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import psutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# Fixed verification tolerances (in seconds) - only accommodating polling and OS scheduling
WATCHDOG_POLL_INTERVAL = 0.05
TOLERANCE_POLL = 0.25      # Watchdog polling and thread scheduling tolerance
TOLERANCE_EXIT = 0.30      # Child process kill-to-exit confirmation tolerance
TOLERANCE_PERSIST = 0.50   # Teardown expiration to final status persistence tolerance

MOCK_WORKER_CODE = '''
import json
import os
import sys
import time
from pathlib import Path

action = sys.argv[1] if len(sys.argv) > 1 else 'default'
hang_job = os.environ.get('MOCK_HANG_JOB')
worker_sleep = float(os.environ.get('MOCK_WORKER_SLEEP', '0.04'))

if hang_job and action == hang_job:
    time.sleep(30)
    sys.exit(0)

if action == 'preflight':
    time.sleep(0.02)
elif action == 'traces':
    time.sleep(0.02)
elif worker_sleep > 0:
    time.sleep(worker_sleep)

evidence = Path(os.environ['TEST_ACTUAL_DIR'])
if action == 'preflight':
    (evidence / 'preflight.json').write_text(json.dumps({'pass_gate': True}), encoding='utf-8')
elif action == 'verify_training':
    (evidence / 'training_integrity.json').write_text(json.dumps({'pass_gate': True}), encoding='utf-8')
elif action == 'aggregate':
    (evidence / 'result.json').write_text(json.dumps({'verdict': 'PASS'}), encoding='utf-8')

sys.exit(0)
'''

def calculate_dir_hashes(directory):
    hashes = {}
    p = Path(directory)
    if not p.exists():
        return hashes
    for root, _, files in os.walk(p):
        for fn in sorted(files):
            fp = Path(root) / fn
            rel = fp.relative_to(p).as_posix()
            hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
    return hashes

def check_no_leaked_processes(test_root_str):
    alive_pids = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = proc.info.get('cmdline') or []
            if any(test_root_str in arg for arg in cmd):
                alive_pids.append(proc.pid)
        except Exception:
            pass
    return alive_pids

def run_test_case(case_name):
    test_root = Path(tempfile.mkdtemp(prefix=f'p16_regress_{case_name}_'))
    actual_dir = test_root / 'actual'
    mock_worker = test_root / 'worker.py'
    mock_worker.write_text(MOCK_WORKER_CODE, encoding='utf-8')

    env = dict(os.environ)
    env['TEST_ACTUAL_DIR'] = str(actual_dir)
    env['PYTHONPATH'] = f"{str(test_root)};{str(HERE)};{str(ROOT)}"
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OVERRIDE_ACCEPT_CAP'] = '5'
    env['OVERRIDE_SEED_CAP'] = '5'
    env['OVERRIDE_TRACE_CAP'] = '5'
    env['OVERRIDE_EVAL_JOB_CAP'] = '5'
    env['OVERRIDE_EVAL_CAP'] = '10'
    env['OVERRIDE_TEARDOWN_CAP'] = '10'
    env['OVERRIDE_WATCHDOG_POLL'] = str(WATCHDOG_POLL_INTERVAL)
    env['OVERRIDE_DRIVER_POLL'] = '0.05'

    # Adapt driver script for testing
    driver_script = test_root / 'test_driver.py'
    driver_src = (HERE / 'driver.py').read_text(encoding='utf-8')
    driver_src = driver_src.replace("str(HERE / 'worker.py')", f"r'{str(mock_worker)}'")
    driver_src = driver_src.replace("for arm, seed in [('B', 1), ('A', 2), ('B', 2), ('A', 3), ('B', 3), ('A', 4), ('B', 4)]:",
                                    "for arm, seed in [('B', 1)]:")
    driver_src = driver_src.replace("queue = list(jobs())", "queue = [('A', 1, 'C0')]")
    driver_script.write_text(driver_src, encoding='utf-8')

    supervisor_script = test_root / 'test_supervise.py'
    super_src = (HERE / 'supervise.py').read_text(encoding='utf-8')
    super_src = super_src.replace("str(HERE / 'driver.py')", f"r'{str(driver_script)}'")
    supervisor_script.write_text(super_src, encoding='utf-8')

    reader_proc = None

    if case_name == 'concurrent_io':
        reader_code = f'''
import json, time
from pathlib import Path
target = Path(r"{str(actual_dir / 'status.json')}")
t_end = time.perf_counter() + 15
while time.perf_counter() < t_end:
    if target.exists():
        try:
            _ = json.loads(target.read_text(encoding='utf-8'))
        except Exception:
            pass
    time.sleep(0.002)
'''
        reader_script = test_root / 'reader.py'
        reader_script.write_text(reader_code, encoding='utf-8')
        reader_proc = subprocess.Popen([sys.executable, str(reader_script)])

    elif case_name == 'injected_single_failure':
        env['P16_INJECT_WRITE_FAILURE'] = 'single'

    elif case_name == 'persistent_write_failure':
        env['P16_INJECT_WRITE_FAILURE'] = 'status_persistent'

    elif case_name == 'job_timeout':
        env['MOCK_HANG_JOB'] = 'train'
        env['OVERRIDE_SEED_CAP'] = '0.8'
        env['OVERRIDE_ACCEPT_CAP'] = '5.0'

    elif case_name == 'phase_budget_timeout':
        # True running job phase timeout: mock eval job runs 3.0s, phase budget is 1.2s.
        env['TEST_SKIP_TRAIN'] = '1'
        env['TEST_EVAL_QUEUE'] = '1'
        env['MOCK_WORKER_SLEEP'] = '3.0'
        env['OVERRIDE_EVAL_JOB_CAP'] = '10.0'
        env['OVERRIDE_EVAL_CAP'] = '1.2'

    elif case_name == 'teardown_delay_5s':
        # True running job with delayed teardown write:
        # Mock eval job runs 3.0s, phase budget is 1.2s. Job is running when phase deadline hits.
        # Driver terminates job, enters teardown, delays 5.0s, then persists final status.
        env['TEST_SKIP_TRAIN'] = '1'
        env['TEST_EVAL_QUEUE'] = '1'
        env['MOCK_WORKER_SLEEP'] = '3.0'
        env['OVERRIDE_EVAL_JOB_CAP'] = '10.0'
        env['OVERRIDE_EVAL_CAP'] = '1.2'
        env['TEST_TEARDOWN_SLEEP'] = '5.0'
        env['OVERRIDE_TEARDOWN_CAP'] = '10.0'

    elif case_name == 'driver_hang_teardown':
        # True running job with hung driver during teardown:
        # Mock eval job runs 3.0s, phase budget is 1.2s.
        # Driver terminates job at phase limit, then hangs in teardown. Watchdog terminates after 3.0s.
        env['TEST_SKIP_TRAIN'] = '1'
        env['TEST_EVAL_QUEUE'] = '1'
        env['MOCK_WORKER_SLEEP'] = '3.0'
        env['OVERRIDE_EVAL_JOB_CAP'] = '10.0'
        env['OVERRIDE_EVAL_CAP'] = '1.2'
        env['OVERRIDE_TEARDOWN_CAP'] = '3.0'
        env['TEST_DRIVER_HANG_TEARDOWN'] = '1'

    elif case_name == 'hung_driver_running_job_phase_deadline':
        # [NEW REGRESSION TEST]
        # Active job running, driver completely hung BEFORE phase deadline.
        # Watchdog must terminate the running job at phase deadline, confirm exit,
        # then terminate the hung driver after teardown window and persist final status.
        env['TEST_SKIP_TRAIN'] = '1'
        env['TEST_EVAL_QUEUE'] = '1'
        env['MOCK_WORKER_SLEEP'] = '10.0'  # Mock job stays alive until killed
        env['OVERRIDE_EVAL_JOB_CAP'] = '10.0'  # Single job cap ample
        env['OVERRIDE_EVAL_CAP'] = '1.5'       # Phase budget short (1.5s)
        env['OVERRIDE_TEARDOWN_CAP'] = '3.0'   # Bounded teardown window
        env['TEST_DRIVER_HANG_BEFORE_PHASE_DEADLINE'] = '1'

    elif case_name == 'heartbeat_timeout':
        env['OVERRIDE_HEARTBEAT_TIMEOUT'] = '2.0'
        d_text = driver_script.read_text(encoding='utf-8')
        target_pattern = "one('preflight', ['preflight'], ACCEPT_CAP)"
        freeze_hook = "one('preflight', ['preflight'], ACCEPT_CAP)\n        time.sleep(3.5)"
        d_text = d_text.replace(target_pattern, freeze_hook)
        driver_script.write_text(d_text, encoding='utf-8')

    elif case_name == 'duplicate_launch_during_run':
        env['MOCK_WORKER_SLEEP'] = '1.5'

    # Launch supervisor (Run 1)
    t0 = time.perf_counter()
    p_super = subprocess.Popen([sys.executable, str(supervisor_script)], env=env)
    
    dup_proc_result = None
    precondition_records = {}

    if case_name == 'hung_driver_running_job_phase_deadline':
        # Assert preconditions:
        # 1. Mock worker job is launched and confirmed running with valid PID.
        # 2. Driver is hung before phase deadline.
        # 3. Worker job remains alive and running prior to phase deadline.
        status_file = actual_dir / 'status.json'
        worker_pid = None
        driver_hang_time = None
        phase_deadline = None
        job_start_time = None

        poll_limit = time.perf_counter() + 6.0
        while time.perf_counter() < poll_limit:
            if status_file.exists():
                try:
                    ds = json.loads(status_file.read_text(encoding='utf-8'))
                    active = ds.get('active', {})
                    if 'eval_A_s1_C0' in active and 'driver_hang_monotonic' in ds:
                        job_info = active['eval_A_s1_C0']
                        worker_pid = job_info['pid']
                        job_start_time = job_info['start_monotonic']
                        driver_hang_time = ds['driver_hang_monotonic']
                        phase_deadline = ds['phase_deadline_monotonic']

                        # Precondition assertion 1: Worker process exists in OS
                        assert psutil.pid_exists(worker_pid), f"Worker pid {worker_pid} not found in OS"
                        p_w = psutil.Process(worker_pid)
                        # Precondition assertion 2: Worker is actively running
                        assert p_w.is_running() and p_w.status() != psutil.STATUS_ZOMBIE, "Worker process not alive"
                        
                        # Precondition assertion 3: Driver hung before phase deadline
                        assert driver_hang_time < phase_deadline, \
                            f"Driver did not hang before deadline: hang={driver_hang_time}, deadline={phase_deadline}"
                        
                        # Precondition assertion 4: Current time is still prior to phase deadline
                        now_check = time.perf_counter()
                        assert now_check < phase_deadline, \
                            f"Phase deadline already passed before verification: now={now_check}, deadline={phase_deadline}"
                        
                        precondition_records = {
                            'worker_pid': worker_pid,
                            'job_start_monotonic': job_start_time,
                            'driver_hang_monotonic': driver_hang_time,
                            'phase_deadline_monotonic': phase_deadline,
                            'preconditions_verified': True
                        }
                        break
                except Exception:
                    pass
            time.sleep(0.02)

        assert precondition_records.get('preconditions_verified'), \
            "PRECONDITION FAILURE: Failed to assert worker running and driver hung prior to phase deadline!"

    elif case_name == 'duplicate_launch_during_run':
        time.sleep(0.4)
        p_dup = subprocess.Popen([sys.executable, str(supervisor_script)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        dup_out, dup_err = p_dup.communicate(timeout=10)
        dup_proc_result = {
            'exit_code': p_dup.returncode,
            'stderr': dup_err,
            'rejected': p_dup.returncode == 2 and 'already exists' in dup_err
        }

    try:
        exit_code = p_super.wait(timeout=35)
    except subprocess.TimeoutExpired:
        p_super.kill()
        exit_code = -999

    duration = time.perf_counter() - t0

    if reader_proc:
        try:
            reader_proc.terminate()
            reader_proc.wait(timeout=2)
        except Exception:
            pass

    status_file = actual_dir / 'status.json'
    watchdog_file = actual_dir / 'watchdog.json'
    watchdog_term_file = actual_dir / 'terminal_watchdog_stop.json'

    status_content = None
    final_driver_status = None
    final_driver_reason = None
    if status_file.exists():
        try:
            status_content = json.loads(status_file.read_text(encoding='utf-8'))
            final_driver_status = status_content.get('status')
            final_driver_reason = status_content.get('reason')
        except Exception as e:
            final_driver_status = f'corrupted: {e}'

    final_watchdog_status = None
    watchdog_content = None
    if watchdog_file.exists():
        try:
            watchdog_content = json.loads(watchdog_file.read_text(encoding='utf-8'))
            final_watchdog_status = watchdog_content.get('status')
        except Exception:
            final_watchdog_status = 'corrupted'

    term_watchdog_content = None
    if watchdog_term_file.exists():
        try:
            term_watchdog_content = json.loads(watchdog_term_file.read_text(encoding='utf-8'))
        except Exception:
            pass

    alive_pids = check_no_leaked_processes(str(test_root))

    # Assertions per test case
    case_assertions = {}

    if case_name == 'normal_exit':
        assert exit_code == 0
        assert final_driver_status == 'complete'
        assert final_watchdog_status == 'complete'
        assert len(alive_pids) == 0

    elif case_name == 'concurrent_io':
        assert exit_code == 0
        assert final_driver_status == 'complete'
        assert final_watchdog_status == 'complete'
        assert len(alive_pids) == 0

    elif case_name == 'injected_single_failure':
        assert exit_code == 0
        assert final_driver_status == 'complete'
        assert len(alive_pids) == 0

    elif case_name == 'persistent_write_failure':
        assert exit_code == 2
        assert final_watchdog_status == 'stopped'
        assert len(alive_pids) == 0

    elif case_name == 'heartbeat_timeout':
        assert exit_code == 2
        assert final_watchdog_status in ('technical_stop', 'stopped')
        assert len(alive_pids) == 0

    elif case_name == 'job_timeout':
        assert exit_code == 2
        assert final_driver_status == 'budget_stop'
        assert 'job hard limit' in str(final_driver_reason)
        assert final_watchdog_status == 'stopped'
        assert len(alive_pids) == 0

    elif case_name == 'phase_budget_timeout':
        assert exit_code == 2
        assert final_driver_status == 'budget_stop'
        assert ('phase' in str(final_driver_reason) or 'Deadline exceeded' in str(final_driver_reason)), \
            f"Expected phase hard limit or deadline, got {final_driver_reason}"
        assert len(status_content.get('jobs', [])) >= 1, "Job was not launched before timeout"
        assert any(j.get('interrupted') is True for j in status_content['jobs']), "Running job was not marked as interrupted"
        assert final_watchdog_status == 'stopped'
        assert len(alive_pids) == 0
        case_assertions['phase_timeout_verified'] = True
        case_assertions['running_job_interrupted'] = True
        case_assertions['status_persisted'] = True

    elif case_name == 'teardown_delay_5s':
        assert exit_code == 2, f"Expected 2, got {exit_code}"
        assert final_driver_status == 'budget_stop', f"Expected budget_stop, got {final_driver_status}"
        assert 'phase hard limit' in str(final_driver_reason), f"Expected phase hard limit, got {final_driver_reason}"
        assert status_content is not None
        assert status_content.get('teardown_elapsed_seconds', 0) >= 4.8, \
            f"Teardown sleep time not tracked: {status_content.get('teardown_elapsed_seconds')}"
        assert len(status_content.get('jobs', [])) >= 1, "Job exit record missing"
        assert any(j.get('interrupted') is True for j in status_content['jobs']), "Running job was not interrupted on teardown"
        assert any(j.get('finished') for j in status_content['jobs']), "Missing job exit time record"
        assert final_watchdog_status == 'stopped'
        assert len(alive_pids) == 0, f"Leaked processes: {alive_pids}"
        case_assertions['running_job_covered'] = True
        case_assertions['teardown_window_honored'] = True
        case_assertions['teardown_seconds_tracked_separately'] = True
        case_assertions['jobs_exit_recorded'] = True

    elif case_name == 'driver_hang_teardown':
        assert exit_code == 2, f"Expected 2, got {exit_code}"
        assert term_watchdog_content is not None, "Fallback terminal_watchdog_stop.json missing!"
        assert term_watchdog_content.get('status') == 'budget_stop', \
            f"Expected budget_stop in watchdog terminal, got {term_watchdog_content.get('status')}"
        assert term_watchdog_content.get('terminated_by_watchdog') is True
        assert 'teardown' in str(term_watchdog_content.get('reason')) or 'phase' in str(term_watchdog_content.get('reason'))
        assert watchdog_content.get('driver_final_status') == 'budget_stop'
        assert len(alive_pids) == 0, f"Leaked processes after watchdog termination: {alive_pids}"
        case_assertions['watchdog_killed_hung_driver'] = True
        case_assertions['fallback_terminal_record_present'] = True
        case_assertions['clean_tree'] = True

    elif case_name == 'hung_driver_running_job_phase_deadline':
        # Full validation of user requirements:
        assert exit_code == 2, f"Expected exit code 2, got {exit_code}"
        assert term_watchdog_content is not None, "terminal_watchdog_stop.json missing!"
        assert term_watchdog_content.get('status') == 'budget_stop'
        assert term_watchdog_content.get('terminated_by_watchdog') is True
        assert 'teardown' in str(term_watchdog_content.get('reason')) or 'phase' in str(term_watchdog_content.get('reason'))

        # Primary status.json was also updated with budget_stop by watchdog
        assert status_content is not None
        assert status_content.get('status') == 'budget_stop'
        assert status_content.get('terminated_by_watchdog') is True

        # Assert cleanup results recorded by watchdog
        cleanup_list = term_watchdog_content.get('cleanup', [])
        assert len(cleanup_list) >= 1, "No jobs cleaned up by watchdog!"
        target_pid = precondition_records['worker_pid']
        assert any(c.get('pid') == target_pid for c in cleanup_list), \
            f"Target worker pid {target_pid} not found in watchdog cleanup: {cleanup_list}"

        # Monotonic timeline validation under identical clock
        t_job_start = precondition_records['job_start_monotonic']
        t_driver_hang = precondition_records['driver_hang_monotonic']
        t_phase_deadline = precondition_records['phase_deadline_monotonic']
        t_kill_issued = term_watchdog_content['kill_issued_monotonic']
        t_job_exit = term_watchdog_content['job_exit_monotonic']
        t_final_persisted = term_watchdog_content['final_status_persisted_monotonic']

        # 1. Precondition order: job starts, driver hangs, then phase deadline arrives
        assert t_job_start < t_driver_hang < t_phase_deadline, \
            f"Precondition monotonic sequence violated: start={t_job_start}, hang={t_driver_hang}, deadline={t_phase_deadline}"

        # 2. Kill issuance: Issued immediately at/after phase deadline within fixed poll tolerance
        assert t_phase_deadline <= t_kill_issued <= t_phase_deadline + TOLERANCE_POLL, \
            f"Kill issuance out of tolerance: deadline={t_phase_deadline}, kill={t_kill_issued}, tol={TOLERANCE_POLL}"

        # 3. Job exit confirmation: Process terminated within exit tolerance
        assert t_kill_issued <= t_job_exit <= t_kill_issued + TOLERANCE_EXIT, \
            f"Job exit confirmation out of tolerance: kill={t_kill_issued}, exit={t_job_exit}, tol={TOLERANCE_EXIT}"

        # 4. Status persistence: Teardown window respected, persistence within teardown cap + persist tolerance
        teardown_cap = float(env['OVERRIDE_TEARDOWN_CAP'])
        assert t_job_exit <= t_final_persisted, \
            f"Persistence occurred before job exit: exit={t_job_exit}, persist={t_final_persisted}"
        assert t_final_persisted <= t_job_exit + teardown_cap + TOLERANCE_PERSIST, \
            f"Persistence exceeded teardown window: exit={t_job_exit}, persist={t_final_persisted}, cap={teardown_cap}, tol={TOLERANCE_PERSIST}"

        # 5. Clean process tree: No orphaned workers or processes
        assert len(alive_pids) == 0, f"Leaked processes in OS: {alive_pids}"

        timeline = {
            'job_start': t_job_start,
            'driver_hang': t_driver_hang,
            'phase_deadline': t_phase_deadline,
            'kill_issued': t_kill_issued,
            'job_exit': t_job_exit,
            'final_status_persisted': t_final_persisted,
            'dt_start_to_hang_ms': (t_driver_hang - t_job_start) * 1000.0,
            'dt_hang_to_deadline_ms': (t_phase_deadline - t_driver_hang) * 1000.0,
            'dt_deadline_to_kill_ms': (t_kill_issued - t_phase_deadline) * 1000.0,
            'dt_kill_to_exit_ms': (t_job_exit - t_kill_issued) * 1000.0,
            'dt_teardown_duration_ms': (t_final_persisted - t_job_exit) * 1000.0,
            'fixed_tolerances': {
                'tolerance_poll_ms': TOLERANCE_POLL * 1000.0,
                'tolerance_exit_ms': TOLERANCE_EXIT * 1000.0,
                'tolerance_persist_ms': TOLERANCE_PERSIST * 1000.0
            }
        }
        case_assertions['preconditions_verified'] = True
        case_assertions['watchdog_terminated_job_at_deadline'] = True
        case_assertions['job_exit_confirmed_before_teardown'] = True
        case_assertions['teardown_window_expired_driver_killed'] = True
        case_assertions['watchdog_persisted_budget_stop_and_cleanup'] = True
        case_assertions['timeline'] = timeline
        case_assertions['clean_tree'] = True

    elif case_name == 'duplicate_launch_after_complete':
        assert exit_code == 0
        assert final_driver_status == 'complete'
        assert final_watchdog_status == 'complete'
        hashes_before = calculate_dir_hashes(actual_dir)
        p_dup = subprocess.Popen([sys.executable, str(supervisor_script)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        dup_out, dup_err = p_dup.communicate(timeout=10)
        hashes_after = calculate_dir_hashes(actual_dir)
        dup_alive = check_no_leaked_processes(str(test_root))
        assert p_dup.returncode == 2
        assert "already exists. Refusing duplicate launch" in dup_err
        assert hashes_before == hashes_after
        wd_after = json.loads((actual_dir / 'watchdog.json').read_text(encoding='utf-8'))
        assert wd_after.get('status') == 'complete'
        assert len(dup_alive) == 0
        case_assertions['duplicate_exit_code'] = p_dup.returncode
        case_assertions['rejection_stderr_confirmed'] = True
        case_assertions['hash_preserved'] = True
        case_assertions['watchdog_remains_complete'] = True

    elif case_name == 'duplicate_launch_during_run':
        assert exit_code == 0
        assert final_driver_status == 'complete'
        assert final_watchdog_status == 'complete'
        assert dup_proc_result is not None
        assert dup_proc_result['exit_code'] == 2
        assert dup_proc_result['rejected']
        assert len(alive_pids) == 0
        case_assertions['concurrent_duplicate_rejected'] = True
        case_assertions['run1_completed_normally'] = True

    result = {
        'case_name': case_name,
        'passed': True,
        'exit_code': exit_code,
        'duration_seconds': duration,
        'final_driver_status': final_driver_status,
        'final_driver_reason': final_driver_reason,
        'final_watchdog_status': final_watchdog_status,
        'child_processes_cleaned': len(alive_pids) == 0,
        'case_assertions': case_assertions,
        'isolated_test_dir': str(test_root)
    }
    return result

if __name__ == '__main__':
    cases = [
        'normal_exit',
        'concurrent_io',
        'injected_single_failure',
        'persistent_write_failure',
        'heartbeat_timeout',
        'job_timeout',
        'phase_budget_timeout',
        'teardown_delay_5s',
        'driver_hang_teardown',
        'hung_driver_running_job_phase_deadline',
        'duplicate_launch_after_complete',
        'duplicate_launch_during_run'
    ]
    results = {}
    all_passed = True
    print(f"=== Starting P16 Recovery Driver Regression Suite ({len(cases)} cases) ===")
    for c in cases:
        print(f"Running [{c}]...")
        try:
            res = run_test_case(c)
            results[c] = res
            print(f"  -> PASS | Exit: {res['exit_code']} | Driver: {res['final_driver_status']} | Watchdog: {res['final_watchdog_status']} | Clean: {res['child_processes_cleaned']}")
            if 'timeline' in res.get('case_assertions', {}):
                tl = res['case_assertions']['timeline']
                print(f"     [Timeline] Start: {tl['job_start']:.4f}s | Hang: {tl['driver_hang']:.4f}s | Deadline: {tl['phase_deadline']:.4f}s")
                print(f"     [Timeline] Kill: {tl['kill_issued']:.4f}s (+{tl['dt_deadline_to_kill_ms']:.1f}ms) | Exit: {tl['job_exit']:.4f}s (+{tl['dt_kill_to_exit_ms']:.1f}ms) | Persist: {tl['final_status_persisted']:.4f}s (+{tl['dt_teardown_duration_ms']:.1f}ms)")
        except Exception as exc:
            all_passed = False
            results[c] = {'case_name': c, 'passed': False, 'error': repr(exc)}
            print(f"  -> FAIL: {exc}")
            import traceback
            traceback.print_exc()

    out_file = HERE / 'test_verification_results.json'
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f"=== Suite Finished. Overall Result: {'ALL PASS' if all_passed else 'SOME FAILED'} ===")
    sys.exit(0 if all_passed else 1)

"""Path-only recovery adapter. Original production and experiment code stays frozen.
Enhanced with robust Windows atomic writes, diagnostic logging, and bounded retries.
"""
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
sys.path.insert(0, str(DOC))
import common

ORIGINAL_EVIDENCE = common.EVIDENCE
RESTART2_EVIDENCE = HERE / 'actual_restart2'
if os.environ.get('TEST_ACTUAL_DIR'):
    ACTUAL = Path(os.environ['TEST_ACTUAL_DIR'])
else:
    ACTUAL = HERE / 'actual_restart3'
PREREG_SHA = '73da40e468d2079955ff978107b2792cb37dfa07'
INTERRUPT_SHA = 'c9bc01b72642b6a4eb0dd81f2fb2370969274011'
INTERRUPT2_SHA = '929ce03df148da6f37103d072abaee359939b4b9'
OLD_CHARGE = 5887.93
REMAINING_TRAIN = common.TRAIN_CAP - OLD_CHARGE
TEARDOWN_CAP = float(os.environ.get('OVERRIDE_TEARDOWN_CAP', 10.0))
original_source = common.source

def source(arm, seed):
    if (arm, seed) == ('B', 1):
        return common.OUT / 'train/B_s1_restart2'
    if (arm, seed) == ('B', 3):
        return common.OUT / 'train/B_s3_restart3'
    return original_source(arm, seed)

def configure():
    common.EVIDENCE = ACTUAL
    common.source = source

def utc():
    return datetime.now(timezone.utc).isoformat()

def write_diagnostic_record(target_dir, record):
    """Safely append an isolated diagnostic record to disk."""
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        diag_file = target_dir / f"diagnostics_write_{os.getpid()}.jsonl"
        with diag_file.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass

def atomic(path, value, deadline_monotonic=None, max_retries=5):
    """Write value to path atomically on Windows with bounded retry and diagnostic logging.
    
    Constraints:
    - Retries are strictly triggered ONLY on lock/permission conflicts (errno=13, WinError 5/32).
    - Retry count is bounded (default 5).
    - Retries must NOT extend deadlines (strictly bounded by deadline_monotonic).
    - Every failure produces an isolated diagnostic record on disk with full stack trace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    # Unique temp name to avoid collisions across threads or rapid sequential calls
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.perf_counter_ns()}.tmp")
    tmp.write_text(serialized, encoding='utf-8')
    
    # Test injection hook for verification suite
    inject_mode = os.environ.get('P16_INJECT_WRITE_FAILURE')
    injected_this_call = False
    
    retry_delay = 0.010  # Initial 10ms
    last_exception = None
    
    for attempt in range(1, max_retries + 1):
        now = time.perf_counter()
        if deadline_monotonic is not None and now >= deadline_monotonic:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise TimeoutError(f"Deadline exceeded during atomic write to {path.name}")
            
        try:
            # Handle testing injection if requested
            if inject_mode == 'single' and path.name == 'status.json' and not getattr(atomic, '_injected_single_done', False):
                atomic._injected_single_done = True
                raise PermissionError(13, "[WinError 5] 拒绝访问。(Injected single failure for testing)")
            elif inject_mode in ('persistent', 'status_persistent') and (path.name == 'status.json' or inject_mode == 'persistent'):
                raise PermissionError(13, "[WinError 5] 拒绝访问。(Injected persistent failure for testing)")
                
            os.replace(tmp, path)
            return  # Succeeded
        except OSError as exc:
            last_exception = exc
            errno_val = getattr(exc, 'errno', None)
            winerror_val = getattr(exc, 'winerror', None)
            
            # Condition constraint: lock or sharing violation on Windows (errno=13 or winerror in 5, 32)
            is_lock_conflict = (errno_val == 13) or (winerror_val in (5, 32))
            
            diag_record = {
                'timestamp': utc(),
                'pid': os.getpid(),
                'target': str(path),
                'tmp_file': str(tmp),
                'attempt': attempt,
                'max_retries': max_retries,
                'is_lock_conflict': is_lock_conflict,
                'error_type': type(exc).__name__,
                'error_str': str(exc),
                'errno': errno_val,
                'winerror': winerror_val,
                'traceback': traceback.format_exc(),
                'elapsed_monotonic': time.perf_counter()
            }
            write_diagnostic_record(path.parent, diag_record)
            
            # If not a lock conflict or reached max retries, fail immediately
            if not is_lock_conflict or attempt >= max_retries:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                # Save critical terminal failure snapshot
                try:
                    fail_snapshot = path.parent / f"status_write_failure_{os.getpid()}.json"
                    fail_snapshot.write_text(json.dumps(diag_record, indent=2, ensure_ascii=False), encoding='utf-8')
                except Exception:
                    pass
                raise
                
            # Bounded exponential backoff with ceiling
            time.sleep(min(retry_delay, 0.100))
            retry_delay *= 2

def event(kind, **fields):
    rec = dict(time=utc(), pid=os.getpid(), kind=kind)
    rec.update(fields)
    try:
        ACTUAL.mkdir(parents=True, exist_ok=True)
        with (ACTUAL / ('events_' + str(os.getpid()) + '.jsonl')).open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass

"""Reproduce Windows concurrent os.replace file lock contention.

This standalone diagnostic script simulates the concurrent execution pattern
observed between driver.py (writing status.json atomically via os.replace)
and supervise.py (reading status.json periodically) on Windows platforms.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

WORKER_CODE = '''
import json
import os
import sys
import time
import traceback
from pathlib import Path

target = Path(sys.argv[1])
role = sys.argv[2]
out_json = Path(sys.argv[3])

if role == "writer":
    count = 0
    err_info = None
    t_end = time.perf_counter() + 15
    while time.perf_counter() < t_end:
        count += 1
        data = {"count": count, "time": time.time(), "pid": os.getpid()}
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, target)
        except Exception as e:
            err_info = {
                "call": "os.replace(tmp, target)",
                "source_path": str(tmp),
                "target_path": str(target),
                "exception_type": type(e).__name__,
                "exception_str": str(e),
                "repr": repr(e),
                "errno": getattr(e, "errno", None),
                "winerror": getattr(e, "winerror", None),
                "traceback": traceback.format_exc(),
                "loop_iteration": count
            }
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass
            break
        time.sleep(0.001)
    if err_info:
        out_json.write_text(json.dumps(err_info, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(13)
    sys.exit(0)

elif role == "reader":
    t_end = time.perf_counter() + 15
    while time.perf_counter() < t_end:
        if target.exists():
            try:
                text = target.read_text(encoding="utf-8")
                if text:
                    _ = json.loads(text)
            except Exception:
                pass
        time.sleep(0.0005)
    sys.exit(0)
'''

def run_reproduction(output_path=None):
    temp_dir = Path(tempfile.mkdtemp(prefix='p16_win_repro_'))
    worker_script = temp_dir / 'repro_worker.py'
    worker_script.write_text(WORKER_CODE, encoding='utf-8')
    
    target_file = temp_dir / 'status.json'
    failure_json = temp_dir / 'failure_record.json'
    
    p_reader = subprocess.Popen([sys.executable, str(worker_script), str(target_file), 'reader', str(failure_json)])
    p_writer = subprocess.Popen([sys.executable, str(worker_script), str(target_file), 'writer', str(failure_json)])
    
    writer_code = p_writer.wait(timeout=25)
    try:
        p_reader.terminate()
        p_reader.wait(timeout=5)
    except Exception:
        pass
    
    wv = sys.getwindowsversion() if hasattr(sys, 'getwindowsversion') else None
    result = {
        'platform': sys.platform,
        'windows_version': {
            'major': wv.major, 'minor': wv.minor, 'build': wv.build,
            'platform': wv.platform, 'service_pack': wv.service_pack
        } if wv else None,
        'temp_directory': str(temp_dir),
        'writer_exit_code': writer_code,
        'failure_reproduced': writer_code == 13 and failure_json.exists()
    }
    
    if failure_json.exists():
        err_details = json.loads(failure_json.read_text(encoding='utf-8'))
        result['failure_details'] = err_details
    else:
        result['failure_details'] = None
        
    if output_path:
        Path(output_path).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        
    return result

if __name__ == '__main__':
    out = Path(__file__).resolve().parent / 'reproduction_report.json'
    res = run_reproduction(out)
    print("Reproduction completed:")
    print(json.dumps(res, indent=2, ensure_ascii=False))

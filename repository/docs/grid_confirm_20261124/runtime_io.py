"""Single-writer append-only runtime journal; no replace/delete of observed files."""
from common import *

def append_record(path,record,timeout=10.,retry_delay=.05,opener=open):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n'
    start=time.monotonic()
    while True:
        try:
            # Retry only opening a file. A failure after write begins is ambiguous,
            # so it propagates instead of silently duplicating an event.
            f=opener(path,'a',encoding='utf8')
            break
        except PermissionError:
            if time.monotonic()-start>=timeout:raise
            time.sleep(retry_delay)
    with f:
        f.write(data);f.flush();os.fsync(f.fileno())

def last_record(path):
    path=Path(path)
    if not path.exists():return None
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-262144));data=f.read()
    for line in reversed(data.splitlines()):
        try:return json.loads(line)
        except (ValueError,UnicodeDecodeError):continue
    return None

def write_once(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        f.write(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False));f.flush();os.fsync(f.fileno())

def read_complete(path):
    try:return load(path)
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):return None

FINAL_RUNTIME=HERE/os.environ.get('HDAS_GRID_FINAL_RUNTIME','recovery_runtime')
DELIVERY_RUNTIME=HERE/os.environ.get('HDAS_GRID_DELIVERY_RUNTIME','delivery_runtime')

"""Isolated sharing-lock, transient-open and torn-tail checks. No model/evaluation."""
from runtime_io import *
import ctypes,uuid
from ctypes import wintypes

directory=HERE/'management_io_checks'/str(uuid.uuid4());directory.mkdir(parents=True)
p=directory/'heartbeat.jsonl';append_record(p,{'sequence':0})
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
kernel.CreateFileW.restype=wintypes.HANDLE
kernel.CloseHandle.argtypes=[wintypes.HANDLE]
# A typical reader permits read/write sharing but not DELETE sharing.
handle=kernel.CreateFileW(str(p),0x80000000,0x1|0x2,None,3,0x80,None)
assert handle not in (None,wintypes.HANDLE(-1).value)
blocked=False
try:
    temp=directory/'replace_probe.tmp';temp.write_text('replacement',encoding='utf8')
    try:os.replace(temp,p)
    except PermissionError:blocked=True
    assert blocked,'The lock probe must reproduce replace rejection'
    for i in range(1,11):append_record(p,{'sequence':i})
    assert last_record(p)=={'sequence':10}
finally:kernel.CloseHandle(handle)
attempts=[0]
def transient_open(*args,**kwargs):
    attempts[0]+=1
    if attempts[0]<=3:raise PermissionError('injected transient sharing failure')
    return open(*args,**kwargs)
append_record(p,{'sequence':11},opener=transient_open,retry_delay=.001)
assert attempts[0]==4 and last_record(p)=={'sequence':11}
with p.open('ab') as f:f.write(b'{"sequence":')
assert last_record(p)=={'sequence':11}
write_once(HERE/'evidence/RUNTIME_IO_CHECK.json',{'pass':True,'replace_lock_reproduced':blocked,
    'append_under_same_lock_pass':True,'transient_open_attempts':attempts[0],'torn_tail_retains_last_valid':True,
    'directory':str(directory),'utc':time.time(),'scope':'management I/O only; no model updates or evaluation'})
print('RUNTIME_IO_CHECK_PASS')

"""Verify surviving jobs and conservatively account for orphan execution."""
from runtime_io import *
import psutil
from datetime import datetime

start=time.monotonic()
assert load(HERE/'evidence/RUNTIME_IO_CHECK.json')['pass']
for pid in [162784,153388,162164,152080,162812]:
    if psutil.pid_exists(pid):
        cmd=' '.join(psutil.Process(pid).cmdline()).lower()
        assert str(HERE).lower() not in cmd,('previous own process still active',pid)
frozen=load(HERE/'FINAL_FREEZE.json')
for p,h in frozen['source_sha256'].items():assert sha(ROOT/p)==h,('frozen source',p)
for item in frozen['models'].values():
    for p,h in item['files'].items():assert sha(p)==h,('source model',p)
for item in load(HERE/'evidence/FINAL_INPUT_HASHES.json')['files']:assert sha(item['file'])==item['sha256']
resolution=load(HERE/'JOB_RESOLUTION.json');done=[];pending=[];archives=[];evidence={};last_marker=0.
for name,directory in resolution.items():
    out=Path(directory);marker=out/'EVAL_COMPLETE.json'
    if marker.exists():
        c=load(marker);summary=load(out/'evaluation/summary.json')
        assert c['episodes']==200 and c['optimizer_updates']==0 and c['checkpoint_unchanged']
        assert len(summary['episodes'])==200 and {e['test_seed'] for e in summary['episodes']}==set(range(32001,32201))
        for file,key in [('summary.json','summary_sha256'),('workflows.jsonl','workflows_sha256')]:
            assert sha(out/'evaluation'/file)==c[key],(name,file)
        assert {p.name:sha(p) for p in (out/'models').glob('*.pt')}==c['checkpoint_sha256']
        done.append(name);last_marker=max(last_marker,marker.stat().st_mtime)
        evidence[name]={'marker_sha256':sha(marker),'model_files':len(c['checkpoint_sha256']),
                        'marker_mtime_utc':marker.stat().st_mtime,'summary_sha256':c['summary_sha256'],'workflows_sha256':c['workflows_sha256']}
        if not (out/'LOG_ARCHIVE.json').exists():archives.append(name)
    else:
        assert not (out/'evaluation').exists(),('unexpected partial evaluation; inspect before proceeding',name)
        pending.append(name)
assert len(done)==15 and len(pending)==41 and len(archives)==2
old=load(HERE/'recovery_runtime/START.json')
# Previous status inspection verified both orphan child PIDs absent at this time.
# Use that observation as an upper bound, rather than treating the stale heartbeat as the endpoint.
absence=datetime.fromisoformat('2026-11-24T18:29:09.946782+08:00').timestamp()
assert last_marker<=absence
orphan_inclusive=absence-old['utc']
prep=time.monotonic()-start
charge=old['budget_prior_charge']+orphan_inclusive+prep
records={str(p.relative_to(HERE)):sha(p) for base in [HERE/'recovery_runtime',HERE/'delivery_runtime'] for p in base.rglob('*') if p.is_file()}
write_once(HERE/'evidence/RESUME2_PREFLIGHT.json',{'pass':True,'utc':time.time(),'completed':done,'pending':pending,
    'archive_only':archives,'verified_jobs':evidence,'preserved_runtime_sha256':records,
    'old_budget_prior_charge':old['budget_prior_charge'],'recovery1_start_utc':old['utc'],
    'last_completed_marker_utc':last_marker,'all_old_processes_absent_verified_utc':absence,
    'absence_evidence':'read-only status tool at 2026-11-24T18:29:09.946782+08:00: driver and both children absent',
    'recovery1_execution_upper_bound_seconds':orphan_inclusive,'preflight_seconds':prep,
    'budget_charge_before_resume2':charge,'remaining_eval_seconds_before_resume2':43200-charge,
    'new_sealed_wait_seconds':time.time()-absence,'historical_logs_unchanged':True,
    'unknown_exit_codes':'last two children completed valid artifacts after parent exit; process exit codes were not captured'})
print(json.dumps({'reuse':len(done),'pending':len(pending),'archive_only':archives,'budget_charge':charge,'remaining_seconds':43200-charge}))

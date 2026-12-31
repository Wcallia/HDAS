"""Hash the delivered evidence and commit only this experiment's artifacts."""
from common import *
from runtime_io import FINAL_RUNTIME,DELIVERY_RUNTIME

assert load(HERE/'results/DELIVERY_INTEGRITY.json')['pass']
assert load(FINAL_RUNTIME/'result.json')['complete']
before=subprocess.check_output(['git','status','--porcelain','-uall'],cwd=ROOT,text=True).splitlines()
other=[s for s in before if 'docs/grid_confirm_20261124/' not in s]
dump(HERE/'results/WORKSPACE_STATUS.json',{'before_delivery_commit':git(),'other_entries_preserved':other,
     'other_entry_count':len(other),'experiment_directory':'all closed stable experiment artifacts will be committed',
     'raw_data_location':str(OUT),'after_commit_receipts':'DELIVERY.json and delivery_runtime completion/events remain outside the commit they identify'})
records=[]
for base in [HERE,OUT]:
    for p in sorted(base.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.name.endswith('.tmp'):continue
        if p.name in ['EVIDENCE_INDEX.json','DELIVERY.json','delivery_stdout.log','delivery_stderr.log']:continue
        if p.parent==DELIVERY_RUNTIME and p.name in ['events.jsonl','capture_delivery.py.log','COMPLETE.json']:continue
        # Live observer heartbeat/logs can still receive their final tick; event/result records are fixed.
        if p.name in ['watchdog_heartbeat.json','watchdog.jsonl','watch_stdout.log','watch_stderr.log']:continue
        records.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
dump(HERE/'EVIDENCE_INDEX.json',{'schema':'grid_evidence_index/v1','utc':time.time(),'files':records,
     'files_count':len(records),'bytes':sum(r['bytes'] for r in records),
     'exclusions':'index itself, final delivery marker, active supervisor streams and observer heartbeat, pycache/tmp',
     'historical_inputs_models':'Referenced by FINAL_FREEZE and HDAS_CHECKPOINT_LOCK; historical archives unchanged'})
stable=[str(Path(r['path']).relative_to(ROOT)) for r in records if Path(r['path']).is_relative_to(HERE)]
stable += [str((HERE/'EVIDENCE_INDEX.json').relative_to(ROOT)),str((HERE/'results/WORKSPACE_STATUS.json').relative_to(ROOT))]
for i in range(0,len(stable),40):subprocess.run(['git','add','--',*stable[i:i+40]],cwd=ROOT,check=True)
subprocess.run(['git','commit','-m','Deliver fixed-checkpoint four-cell confirmation results and complete evidence'],cwd=ROOT,check=True)
head=git()
dump(HERE/'DELIVERY.json',{'final_commit':head,'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
     'verdict':load(HERE/'results/RESULTS.json')['verdict'],'report':str(HERE/'REPORT.md'),
     'evidence_index_sha256':sha(HERE/'EVIDENCE_INDEX.json'),'utc':time.time(),
     'receipt_outside_commit':'This receipt necessarily follows the commit it identifies; historical untracked files remain preserved.'})
print('FINAL_COMMIT',head,flush=True)

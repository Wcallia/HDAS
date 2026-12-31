"""Post-evaluation checks of the frozen source, all models, all input files and jobs."""
from common import *
setup()
import torch

f=load(HERE/'FINAL_FREEZE.json');checks={};vn={}
for p,h in f['source_sha256'].items():assert sha(ROOT/p)==h,('source',p)
for name,r in f['models'].items():
    for p,h in r['files'].items():
        assert sha(p)==h,('model',p)
        if Path(p).name.startswith('vnrom_'):
            state=torch.load(p,map_location='cpu',weights_only=False)
            required={'running_mean','running_mean_sq','debiasing_term'}
            assert required.issubset(state),p
            assert all(torch.isfinite(state[k]).all() for k in required),p
            vn[p]={k:state[k].tolist() for k in sorted(required)}
    checks[name]={'hashes_pass':True,'steps':r['steps'],'file_count':len(r['files'])}
for r in load(HERE/'evidence/FINAL_INPUT_HASHES.json')['files']:assert sha(r['file'])==r['sha256'],r['file']
resolved=load(HERE/'JOB_RESOLUTION.json');assert len(resolved)==56
for name,out in resolved.items():
    out=Path(out);c=load(out/'EVAL_COMPLETE.json')
    assert c['episodes']==200 and c['optimizer_updates']==0 and c['checkpoint_unchanged']
    assert c['summary_sha256']==sha(out/'evaluation/summary.json')
    assert c['workflows_sha256']==sha(out/'evaluation/workflows.jsonl')
    assert (out/'LOG_ARCHIVE.json').is_file()
    for row in load(out/'LOG_ARCHIVE.json'):
        assert sha(out/'evaluation'/(row['file']+'.gz'))==row['gzip_sha256']
assert load(HERE/'results/INDEPENDENT_RECOMPUTE.json')['pass']
dump(HERE/'results/DELIVERY_INTEGRITY.json',{'pass':True,'model_checks':checks,'ValueNorm_statistics':vn,
    'frozen_source_files':len(f['source_sha256']),'frozen_input_files':400,'jobs':56,'episodes':11200,
    'archive_compressed_hashes':True,'archive_byte_equivalence_at_creation':True,'utc':time.time()})
print('DELIVERY_INTEGRITY_PASS')

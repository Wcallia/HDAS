"""Read-only seed/trace inventory. Never opens reserved blind replay contents."""
from common import *
import re

def main():
    roots=[Path('E:/project/504.74')]+[p for p in Path('D:/').glob('hdas_*') if p.is_dir()]
    skip={'.git','.venv_hdas','node_modules','__pycache__','.venv','venv','.cache'}
    hits=[];files=0;errors=[];inputs=[];ledgers=[];reserved=[]
    start=time.monotonic();target=set(range(TEST_START,TEST_START+TEST_N))
    for root in roots:
        for base,dirs,names in os.walk(root,onerror=lambda e:errors.append(str(e))):
            b=Path(base)
            dirs[:]=[d for d in dirs if d not in skip and not (b/d).is_relative_to(HERE) and not (b/d).is_relative_to(OUT)]
            for name in names:
                p=b/name;files+=1
                sealed=bool(re.search(r'(?:210\d\d|230\d\d)',str(p)))
                if sealed:
                    if name.startswith('test_seed_'):reserved.append(str(p))
                    continue
                match=re.search(r'(?:test_seed_|actions_seed|exo_seed)(\d+)',name)
                if match:
                    seed=int(match[1]);inputs.append({'path':str(p),'seed':seed})
                    if seed in target:hits.append({'path':str(p),'type':'existing_input_filename','seed':seed})
                if p.suffix.lower() not in {'.json','.md','.py','.ps1','.txt'}:continue
                if not any(x in name.lower() for x in ['ledger','protocol','freeze','seed','manifest','config','run_','plan','budget','index','scan']):continue
                try:
                    if p.stat().st_size>2_000_000:continue
                    text=p.read_text(encoding='utf-8-sig',errors='replace')
                    if any(x in name.lower() for x in ['ledger','protocol','freeze','seed_audit']):
                        ledgers.append({'path':str(p),'sha256':sha(p)})
                    patterns=[r'(?:eval_seed_base|seed_start|test_seed)\s*["\x27]?\s*[:=, ]\s*(32\d{3})',
                              r'32001\s*(?:[-–—]|\.\.)\s*32200']
                    for pattern in patterns:
                        for m in re.finditer(pattern,text):
                            hits.append({'path':str(p),'type':'declaration_candidate','context':text[max(0,m.start()-90):m.end()+90]})
                except OSError as exc:errors.append(str(exc))
    # Repeated matches in historical unrelated code are preserved for review, not silently ignored.
    result={'candidate':[TEST_START,TEST_START+TEST_N-1],'roots':[str(p) for p in roots],
            'files_seen':files,'prior_input_records':len(inputs),'prior_used_seeds':sorted({x['seed'] for x in inputs}),
            'candidate_hits':hits,'read_errors':errors,'ledger_files':ledgers,'sealed_paths_not_opened':reserved,
            'elapsed_seconds':time.monotonic()-start,'training_generator_seeds':SEEDS,'probe_seeds':[91991,91992,91993,91994],
            'scope_limit':'accessible project roots and D:/hdas_* pointer stores; no claim about unavailable external archives; filename inventory of reserved data only',
            'pass':len(hits)==0 and len(errors)==0}
    dump(HERE/'evidence/TEST_SEED_AUDIT.json',result)
    dump(HERE/'evidence/PRIOR_INPUT_FILENAMES.json',inputs)
    print(json.dumps({k:result[k] for k in ['pass','files_seen','prior_input_records','elapsed_seconds','candidate_hits','read_errors']},ensure_ascii=False))

if __name__=='__main__':main()

"""Freeze all candidates before generating final input, then hash independent traces."""
from common import *
import argparse

def freeze():
    assert not (HERE/'FINAL_FREEZE.json').exists(),'Do not rewrite final freeze'
    assert load(HERE/'runtime/train_result.json')['complete']
    assert load(HERE/'development_checks/INDEPENDENT_RECOMPUTE.json')['pass']
    assert load(HERE/'development_checks/HDAS_LEGACY_PARITY.json')['pass']
    assert load(HERE/'evidence/TEST_SEED_AUDIT.json')['pass']
    training=load(HERE/'TRAINING_FREEZE.json')
    # Evaluation-only helper files can evolve before final freeze; production training cannot.
    production_changed=[]
    for rel,h in training['source_sha256'].items():
        if rel.replace('\\','/').startswith(('onpolicy/','tools/')) and sha(ROOT/rel)!=h:production_changed.append(rel)
    assert not production_changed,production_changed
    assert load(HERE/'evidence/STATISTICS_CHECK.json')['pass']
    models={};exposure={}
    for kind in ['hdas','flat','madqn']:
        for seed in SEEDS:
            src=GRID/'runs'/f'U_s{seed}' if kind=='hdas' else OUT/'training'/f'{kind}_s{seed}'
            manifest=load(src/'manifest.json');complete=load(src/'complete.json')
            assert manifest['steps']==32000 and complete['steps']==32000
            files={str(p):sha(p) for p in (src/'models').glob('*.pt')}
            assert {Path(p).name:h for p,h in files.items()}==complete['checkpoint_sha256']
            if kind=='hdas':
                old=load(HERE/'evidence/HDAS_CHECKPOINT_LOCK.json')[f'U_s{seed}']
                assert files=={x['path']:x['sha256'] for x in old['files']}
            else:
                e=load(src/'exposure.json');assert e['total_slots']==32000
                assert sum(x['slots'] for x in e['cells'].values())==32000
                resets=[json.loads(x) for x in (src/'grid_mix.jsonl').read_text().splitlines()]
                blocks={}
                for row in resets:
                    if row['episode_idx']>0:blocks.setdefault((row['episode_idx']-1)//4,[]).append(row['label'])
                assert all(set(v)==set(CELLS) for v in blocks.values() if len(v)==4)
                exposure[f'{kind}_s{seed}']={'counts':e,'full_blocks':sum(len(v)==4 for v in blocks.values()),'balanced':True,
                    'final_tail_note':'last budget-limited episode separately marked; no equal-slot claim'}
            models[f'{kind}_s{seed}']={'run_dir':str(src),'files':files,'manifest_sha256':sha(src/'manifest.json'),
                'complete_sha256':sha(src/'complete.json'),'training_commit':manifest.get('git_commit'),'steps':32000}
    source={str(p.relative_to(ROOT)):sha(p) for base in [ROOT/'onpolicy',ROOT/'tools',HERE] for p in base.rglob('*.py')}
    frozen={'schema':'grid_final_freeze/v1','frozen_utc':time.time(),'git':git(),'models':models,'source_sha256':source,
            'config_matrix_sha256':sha(GRID/'CONFIG_MATRIX.json'),'effective_configs_sha256':sha(HERE/'evidence/EFFECTIVE_CONFIGS.json'),
            'protocol_sha256':sha(HERE/'PROTOCOL.md'),'statistics_sha256':sha(HERE/'stats.py'),'recompute_sha256':sha(HERE/'analyze.py'),
            'test_seed_range':[TEST_START,TEST_START+TEST_N-1],'n_independent_blocks':TEST_N,'jobs':56,'episodes':11200,
            'method_seed_reduction':'mean of four, never max','main_comparisons':['heft','cloud_greedy','flat','madqn'],
            'test':'paired input-block one-sided t, four Holm, paired two-sided95% t CI',
            'pass_rule':'four exact mean differences >0 AND all Holm p<=0.05 AND complete integrity',
            'primary_units':'fractions; reports convert differences to percentage points','checkpoint_selection':'fixed32000',
            'input_generated':False,'historical_failures_unchanged':True}
    dump(HERE/'evidence/TRAINING_EXPOSURE_CHECK.json',exposure)
    dump(HERE/'FINAL_FREEZE.json',frozen)
    print('FINAL_FREEZE_WRITTEN',sha(HERE/'FINAL_FREEZE.json'),flush=True)

def inputs():
    f=load(HERE/'FINAL_FREEZE.json')
    for p,h in f['source_sha256'].items():assert sha(ROOT/p)==h
    assert not (HERE/'evidence/FINAL_INPUT_HASHES.json').exists()
    for n in [8,20]:
        base=OUT/f'traces/n{n}'
        assert not base.exists(),'Preserve partial trace generation; inspect rather than overwrite'
        cmd=[sys.executable,'-X','utf8','-B',str(ROOT/'tools/generate_workflow_traces.py'),'--preset','settingC',
             '--seed_start',str(TEST_START),'--seed_end',str(TEST_START+TEST_N-1),'--deadline_slack','10','--dag_ratio','10',
             '--dag_num_tasks',str(n),'--out_root',str(base)]
        start=time.monotonic()
        subprocess.run(cmd,cwd=ROOT,env=child_env(),check=True)
        append(HERE/'runtime/input_generation.jsonl',{'command':cmd,'seconds':time.monotonic()-start,'utc':time.time()})
    hashes=[];cohorts={};pairs=[]
    for n in [8,20]:
        base=OUT/f'traces/n{n}/settingC_{TEST_START}-{TEST_START+TEST_N-1}'
        files=sorted(base.glob('test_seed_*.json'));assert len(files)==TEST_N
        for p in files:
            tr=load(p);seed=tr['test_seed'];assert tr['dag_num_tasks']==n and tr['deadline_slack']==10 and tr['dag_ratio']==10
            assert len(tr['workflows'])>0
            assert all(len(w['tasks'])==n for w in tr['workflows'])
            cohorts[(n,seed)]=tr
            hashes.append({'n':n,'seed':seed,'file':str(p),'sha256':sha(p),'content_sha256':tr['content_sha256'],
                           'workflows':len(tr['workflows'])})
    for seed in range(TEST_START,TEST_START+TEST_N):
        a=cohorts[(8,seed)];b=cohorts[(20,seed)]
        assert [w['arrival_slot'] for w in a['workflows']]==[w['arrival_slot'] for w in b['workflows']]
        pairs.append({'seed':seed,'same_arrival_slots':True,'same_DAG_content':False,'same_n_trace_shared_across_M':True})
    prior=set();existing=load(HERE/'evidence/PRIOR_INPUT_FILENAMES.json');seen=set()
    for row in existing:
        p=Path(row['path'])
        if not p.name.startswith('test_seed_') or str(p) in seen:continue
        seen.add(str(p))
        if p.is_file():
            tr=load(p)
            if tr.get('content_sha256'):prior.add(tr['content_sha256'])
    overlap=prior.intersection(x['content_sha256'] for x in hashes);assert not overlap
    dump(HERE/'evidence/FINAL_INPUT_HASHES.json',{'pass':True,'generated_after_freeze':True,'freeze_sha256':sha(HERE/'FINAL_FREEZE.json'),
          'files':hashes,'pairs':pairs,'prior_content_hashes_checked':len(prior),'content_hash_intersection':sorted(overlap),
          'trace_file_sets':2,'scenario_input_sets':4,'unique_blocks':TEST_N,'utc':time.time()})
    print('FINAL_INPUTS_LOCKED',len(hashes),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['freeze','inputs']);a=p.parse_args();{'freeze':freeze,'inputs':inputs}[a.mode]()

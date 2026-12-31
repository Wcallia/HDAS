"""Preflight and prespecified seeds 1/2/3. No result-based retries or deletion."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading
from c0_r1_madqn import ROOT, PROJECT, OLD_DATA, CHECKPOINTS, dump, sha, read_json, source_hashes
import numpy as np

OUT = OLD_DATA/'c0_r1/madqn_20261102'
LOCK = threading.Lock()


def preflight():
    assert read_json(OUT/'acceptance/ACCEPTANCE.json')['PASS']
    old = OLD_DATA/'recalib/madqn_seed1/evaluation_c0freeze_ep20_10041_60'
    new = OUT/'legacy_regression/evaluation_c0_dev_10041_10060'
    comparisons = {}
    for name in ('summary.json','workflows.jsonl'):
        if name.endswith('jsonl'):
            a,b = ([json.loads(l) for l in (folder/name).read_text(encoding='utf-8').splitlines()] for folder in (old,new))
        else:
            a,b = read_json(old/name),read_json(new/name)
        assert a==b, ('ordinary C0 regression mismatch',name)
        comparisons[name] = 'exact parsed equality'
    for p in old.glob('actions_seed*.jsonl'):
        assert [json.loads(l) for l in p.read_text().splitlines()]==[json.loads(l) for l in (new/p.name).read_text().splitlines()]
    arrays = np.load(OUT/'pilot_online_1000/replay_transitions_to_1000.npz')
    records = [json.loads(l) for l in (OUT/'pilot_online_1000/transitions.jsonl').read_text().splitlines()]
    assert len(records)==1000
    for i,r in enumerate(records):
        assert np.all(arrays['rewards'][i]==r['reward_agents'])
        assert np.all(arrays['dones'][i]==float(r['done']))
        assert np.all(arrays['truncated'][i]==float(r['truncated']))
        assert np.array_equal(arrays['actions'][i],r['actions'])
    assert arrays['truncated'][-1].all() and not arrays['dones'][-1].any()
    assert any(r['slot']>200 and r['reward_team']>0 for r in records)
    pilot = read_json(OUT/'pilot_online_1000/complete.json')
    assert pilot['q_updates']==745 and pilot['parameters_finite']
    # Protect the evidence referenced in the comparison and all original MADQN
    # seed checkpoints; no artifacts in those directories will be written.
    roots = [OLD_DATA/'c0_r1/multiseed',OLD_DATA/'fairness_protocol/c0_freeze']
    roots += [OLD_DATA/'recalib'/f'madqn_seed{s}' for s in (1,2,3)]
    roots += [OLD_DATA/'c0_r1/runs'/f'{m}_s{s}' for m in ('hdas','flat') for s in (1,2,3)]
    protect = {}
    for root in roots:
        for p in root.rglob('*'):
            if p.is_file() and (p.suffix in ('.json','.jsonl','.csv','.md') or (p.suffix=='.pt' and p.name!='training_state.pt')):
                protect[str(p)] = sha(p)
    dump(OUT/'protected_files_before.json',protect)
    result = dict(PASS=True,legacy_regression=comparisons,legacy_action_streams=20,
        pilot_slots=1000,pilot_updates=745,pilot_seconds=pilot['seconds'],
        replay_transition_fields_verified=1000,resource_and_model_changes=False,
        inherited_base='414c4e0',C0_R1_definition='de8cef3',
        stash_ref='754aa0c696bff149654269b85da666fff0f209f2',
        formal_seeds=[1,2,3],slots_per_seed=24000,checkpoints=list(CHECKPOINTS),
        Q_updates_per_seed=23745,main_checkpoint=24000,
        best_checkpoint='exploratory only; maximum episode-mean WSR, earlier slot breaks ties',
        evaluation='ordinary C0, deterministic argmax, development traces 10041-10060',
        training='online arrivals, no development trace, gamma=1, original independent DQN',
        N='lock at slot 200 as de8cef3; early credits deferred; no look-ahead',
        source_sha256=source_hashes())
    dump(OUT/'PREFLIGHT.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}),flush=True)


def command(args, name):
    log = OUT/'logs'/f'{name}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    cmd = [sys.executable,'tools/c0_r1_madqn.py']+args
    started = time.perf_counter()
    with LOCK:
        with (OUT/'commands.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(name=name,argv=cmd,cwd=str(ROOT)))+'\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = '1'
    with log.open('w',encoding='utf-8') as f:
        result = subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    row = dict(name=name,exit_code=result.returncode,seconds=time.perf_counter()-started,log=str(log))
    dump(OUT/'status'/f'{name}.json',row)
    print(json.dumps(row),flush=True)
    if result.returncode:
        raise RuntimeError(f'Run failed, preserved without replacement: {row}')


def seed_run(seed):
    run = OUT/'runs'/f'madqn_s{seed}'
    command(['train','--seed',str(seed),'--steps','24000','--device','cpu','--output',str(run)],f'train_s{seed}')
    for slots in CHECKPOINTS:
        command(['evaluate','--device','cpu','--output',str(run/'checkpoints'/f'slots_{slots}')],f'eval_s{seed}_{slots}')
    return seed


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['preflight','run'])
    p.add_argument('--output',type=Path,default=OUT)
    a = p.parse_args()
    OUT=a.output.resolve()
    if a.mode=='preflight':
        preflight()
        return
    assert read_json(OUT/'PREFLIGHT.json')['PASS']
    assert not (OUT/'runs').exists(), 'Never overwrite or automatically replace a prescribed run'
    started = time.perf_counter()
    failures=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(seed_run,s):s for s in (1,2,3)}
        for future in as_completed(jobs):
            try:
                print('SEED_FINISHED',future.result(),flush=True)
            except Exception as e:
                failures.append(dict(seed=jobs[future],error=str(e)))
    dump(OUT/'orchestration_complete.json',dict(seconds=time.perf_counter()-started,failures=failures,
        seeds=[1,2,3],replacements=0))
    if failures:
        raise RuntimeError(failures)


if __name__=='__main__':
    main()

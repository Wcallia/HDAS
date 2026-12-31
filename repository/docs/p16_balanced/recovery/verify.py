"""Read-only checks; no model construction, environment sampling or parameter updates."""
import shutil
import subprocess
import torch
from common import *
from settings import *

def checkpoint(arm, seed):
    folder = EVIDENCE / 'train' / f'{arm}_s{seed}'
    complete = load(folder / 'complete.json')
    snap = model_dir(arm, seed)
    require(complete['slots'] == 8000 and complete['valuenorm_match'], 'incomplete checkpoint')
    require((snap / 'slots.txt').read_text().strip() == '8000', 'checkpoint step')
    hashes = {p.name: sha(p) for p in snap.glob('*.pt')}
    require(hashes == complete['sha256'] and len(hashes) == 31, 'checkpoint hashes')
    vn = {}
    for agent in range(10):
        state = torch.load(snap / f'vnrom_agent{agent}.pt', map_location='cpu', weights_only=True)
        require(set(state) == {'running_mean', 'running_mean_sq', 'debiasing_term'}, 'ValueNorm keys')
        require(all(torch.isfinite(v).all().item() for v in state.values()), 'nonfinite ValueNorm')
        require(state['debiasing_term'].item() > 0, 'empty ValueNorm')
        vn[agent] = {k: v.tolist() for k,v in state.items()}
    init = load(folder / 'initial.json')
    require(init == load(EVIDENCE / 'accept/result.json')['initial_states'][str(seed)][0], 'initial mismatch')
    manifest = load(source(arm, seed) / 'manifest.json')
    from accept import flags
    require(manifest['flags'] == flags(seed, arm == 'B') and manifest['steps'] == 8000, 'flags mismatch')
    rows = [json.loads(x) for x in (folder / 'slots.jsonl').read_text().splitlines()]
    require([r['slot'] for r in rows] == list(range(1, 8001)), 'slot gaps or duplicate')
    exposure = load(folder / 'exposure.json')
    require(exposure['slots'] == 8000 and sum(c['slots'] for c in exposure['scenarios'].values()) == 8000, 'exposure total')
    if arm == 'B':
        eps = exposure['episodes']
        for i in range(1, max(map(int,eps)) + 1, 4):
            block = [eps.get(str(j)) for j in range(i,i+4)]
            if all(e and e['complete'] for e in block):
                require(sorted(e['scenario'] for e in block) == sorted(SCENARIOS), 'balanced block')
        require(init == load(EVIDENCE / 'train' / f'A_s{seed}' / 'initial.json'), 'A/B init')
        cfg_a = load(source('A',seed) / 'manifest.json')['config']
        cfg_b = manifest['config']
        diff = {k:[cfg_a.get(k),cfg_b.get(k)] for k in set(cfg_a)|set(cfg_b) if cfg_a.get(k)!=cfg_b.get(k)}
        require(diff == {'train_scenario_balanced':[False,True]}, 'config differs beyond sampler')
    return dict(arm=arm, seed=seed, checkpoint=str(snap), sha256=hashes, ValueNorm=vn,
                initial_matches=True, flags_match=True, slots=8000, exposure=exposure)

def preflight():
    checks = {}
    frozen = load(ORIGINAL_EVIDENCE / 'SHA256SUMS.json')
    require(all(sha(DOC/p) == h for p,h in frozen.items()), 'original evidence changed')
    checks['original_evidence_files'] = len(frozen)
    paths = subprocess.check_output(['git','ls-tree','-r','--name-only',PREREG_SHA],cwd=ROOT,text=True).splitlines()
    protected = [p for p in paths if p.endswith('.py') and (p.startswith(('onpolicy/','tools/')) or p.startswith('docs/p16_balanced/'))]
    for p in protected:
        old = subprocess.check_output(['git','show',PREREG_SHA+':'+p],cwd=ROOT)
        # Git text checkout can use CRLF; compare canonical newlines.
        require((ROOT/p).read_bytes().replace(b'\r\n',b'\n') == old.replace(b'\r\n',b'\n'), 'code drift '+p)
    checks['protected_code_files'] = len(protected)
    require(load(RESTART2_EVIDENCE/'accept/result.json')['pass_gate'], 'acceptance check')
    require(not source('B',3).exists(), 'B3 restart3 already exists')
    require(not source('A',4).exists(), 'A4 already exists')
    require(not source('B',4).exists(), 'B4 already exists')
    require(not (OUT/'traces').exists() and not (OUT/'eval').exists(), 'existing eval inputs/results need inspection')
    
    shutil.copytree(RESTART2_EVIDENCE/'accept', EVIDENCE/'accept')
    for a, s in [('A',1), ('B',1), ('A',2), ('B',2), ('A',3)]:
        shutil.copytree(RESTART2_EVIDENCE/'train'/f'{a}_s{s}', EVIDENCE/'train'/f'{a}_s{s}')
        checks[f'{a}{s}'] = checkpoint(a, s)
        
    checks.update(pass_gate=True, sampled_slots=0, optimizer_steps=0,
                  reused=['A_s1', 'B_s1', 'A_s2', 'B_s2', 'A_s3'],
                  copied_evidence_source=str(RESTART2_EVIDENCE), original_charge_seconds=OLD_CHARGE)
    dump(EVIDENCE/'preflight.json', checks)
    print('PREFLIGHT PASS; reuse A1, B1, A2, B2, A3', flush=True)

def verify_training():
    rows = [checkpoint(a,s) for s in SEEDS for a in ('A','B')]
    dump(EVIDENCE/'training_integrity.json', dict(pass_gate=True, candidates=rows, total_candidate_slots=64000,
         original_interrupted_extra_slots=2787, original_acceptance_slots=32))
    print('ALL EIGHT 8K CHECKPOINTS VERIFIED', flush=True)

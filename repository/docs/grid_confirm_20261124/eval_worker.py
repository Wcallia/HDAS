"""Use the production evaluators with frozen manifests, no optimizer updates."""
from common import *
setup()
import argparse
from types import SimpleNamespace
import torch
import revision_experiment as rev

def run(kind,out,trace,seed_start,n):
    torch.set_num_threads(1)
    manifest=load(out/'manifest.json')
    before={p.name:sha(p) for p in (out/'models').glob('*.pt')}
    if kind=='madqn':
        from onpolicy.scripts.train.train_adapted_madqn_settingA import evaluate_checkpoint
        evaluate_checkpoint(out,' '.join(manifest['flags']),device='cpu',eval_episodes=n,
                            workflow_trace_dir=str(trace),eval_seed_base=seed_start)
        dump(out/'evaluation/effective_config.json',{'frozen_flags':manifest['flags'],'frozen_cell':manifest['cell'],
              'interface':{'obs':17,'action':10,'max_servers':8},'source':'manifest plus accepted four-cell probe'})
    else:
        rev.evaluate(SimpleNamespace(output=out,baseline=kind if kind in ['heft','cloud_greedy'] else None,
                seed=manifest['seed'],steps=manifest['steps'],env_flags=' '.join(manifest['flags']),
                device='cpu',eval_episodes=n,eval_seed_base=seed_start,workflow_trace_dir=str(trace),evaluation_dirname='evaluation'))
    assert before=={p.name:sha(p) for p in (out/'models').glob('*.pt')}
    j=load(out/'evaluation/summary.json')
    assert len(j['episodes'])==n and [e['test_seed'] for e in j['episodes']]==list(range(seed_start,seed_start+n))
    assert all(e['admitted']>0 for e in j['episodes'])
    dump(out/'EVAL_COMPLETE.json',{'kind':kind,'cell':manifest['cell'],'episodes':n,'input_seed_start':seed_start,
             'checkpoint_sha256':before,'checkpoint_unchanged':True,'summary_sha256':sha(out/'evaluation/summary.json'),
             'workflows_sha256':sha(out/'evaluation/workflows.jsonl'),'git':git(),'optimizer_updates':0})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--kind',required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--trace',type=Path,required=True);ap.add_argument('--seed-start',type=int,required=True);ap.add_argument('--episodes',type=int,required=True)
    a=ap.parse_args();run(a.kind,a.output,a.trace,a.seed_start,a.episodes)

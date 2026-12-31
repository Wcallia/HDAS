from common import *
setup()
import random
import numpy as np
import torch
import check_critic_consistency
from onpolicy.config import get_config
from onpolicy.scripts.train.train_my import parse_args
from onpolicy.envs.my.MY_env import MECEnv
from onpolicy.algorithms.adapted_madqn import AdaptedMADQNConfig,AdaptedMADQNTrainer
from onpolicy.envs.my.grid_interface import native_to_padded_action

def args_for(kind,cell,padded=True):
    f=flags_for(kind,91991,400,cell)
    if not padded:f=strip_flags(f,valued=['--max_servers'])
    return parse_args(['--env_name','MEC','--scenario_name','simple_spread','--use_dag']+f,get_config())

def main():
    torch.set_num_threads(1);checks={};configs={}
    # Load and hash the exact frozen H-DAS checkpoints, including full ValueNorm state.
    lock=load(ROOT/'docs/stress_20261123/evidence/checkpoint_lock.json')
    frozen={}
    for seed in SEEDS:
        name=f'U_s{seed}';base=GRID/'runs'/name
        files=[]
        for item in lock['runs'][name]['files']:
            p=base/'models'/item['name'];actual=sha(p)
            assert actual==item['sha256'],p
            files.append({'path':str(p),'sha256':actual})
            if item['name'].startswith('vnorm') or item['name'].startswith('vnrom'):
                s=torch.load(p,map_location='cpu',weights_only=True)
                assert {'running_mean','running_mean_sq','debiasing_term'}<=set(s),p
        frozen[name]={'manifest':load(base/'manifest.json'),'complete':load(base/'complete.json'),'files':files}
        assert frozen[name]['manifest']['steps']==32000
        assert frozen[name]['complete']['meta_max_parameter_delta']==0.0
    dump(HERE/'evidence/HDAS_CHECKPOINT_LOCK.json',frozen)
    # Four-cell physics and interface probes use training generator seed91991 only.
    for cell,(n,m) in CELLS.items():
        runs={}
        for kind in ['hdas','flat','madqn']:
            args=args_for(kind,cell);random.seed(91991);np.random.seed(91991);torch.manual_seed(91991)
            env=MECEnv(args);env.seed(91991);obs,_,avail=env.reset()
            assert np.asarray(obs).shape==(10,17)
            assert np.asarray(avail).shape==(10,10)
            if m==4:assert np.all(np.asarray(avail)[:,5:9]==0)
            for _ in range(12):
                acts=[int(np.flatnonzero(a>0)[-1]) for a in np.asarray(avail)]
                obs,_,rew,done,_,avail=env.step(np.eye(10)[acts])
                assert np.isfinite(obs).all() and np.isfinite(rew).all()
            runs[kind]={'args':vars(args),'resources':resources(env.world),'obs_dim':17,'act_dim':10}
            assert len(env.world.servers)==m and env.world._dag_num_tasks==n
            env.close()
        assert runs['hdas']['resources']==runs['flat']['resources']==runs['madqn']['resources']
        configs[cell]=runs
    dump(HERE/'evidence/EFFECTIVE_CONFIGS.json',configs)
    # Native and padded environment step parity under the same native actions.
    for cell,(n,m) in CELLS.items():
        traces=[]
        for padded in [False,True]:
            random.seed(91992);np.random.seed(91992);torch.manual_seed(91992)
            env=MECEnv(args_for('madqn',cell,padded));env.seed(91992);obs,_,av=env.reset();rows=[]
            for slot in range(16):
                idx=native_to_padded_action(0,m,8,1) if padded else 0
                obs,_,rew,done,_,av=env.step(np.eye(10 if padded else m+2)[[idx]*10])
                ob=np.asarray(obs);mask=np.asarray(av)
                if padded and m==4:
                    ob=np.concatenate([ob[:,:8],ob[:,12:]],axis=1)
                    mask=np.concatenate([mask[:,:5],mask[:,9:]],axis=1)
                rows.append(np.concatenate([ob.ravel(),mask.ravel(),np.asarray(rew).ravel(),np.asarray(done).ravel()]))
            traces.append(np.asarray(rows));env.close()
        err=float(np.abs(traces[0]-traces[1]).max());assert err==0, (cell,err)
        checks[cell+'_env_padding_parity_max_abs']=err
    AdaptedMADQNConfig().validate_protocol()
    AdaptedMADQNConfig(obs_dim=17,action_dim=10,num_servers=8,max_servers=8).validate_protocol()
    try:AdaptedMADQNConfig(obs_dim=17,action_dim=10).validate_protocol()
    except ValueError:checks['legacy_rejects_unapproved_dimensions']=True
    else:raise AssertionError('legacy guard bypassed')
    # A real DQN update on an isolated synthetic batch verifies the opt-in head.
    t=AdaptedMADQNTrainer(AdaptedMADQNConfig(obs_dim=17,action_dim=10,num_servers=8,max_servers=8))
    b={'obs':torch.zeros(64,10,17),'actions':torch.zeros(64,10,dtype=torch.long),'rewards':torch.ones(64,10),
       'next_obs':torch.ones(64,10,17),'dones':torch.zeros(64,10),'truncated':torch.zeros(64,10),
       'available_actions':torch.ones(64,10,10),'next_available_actions':torch.ones(64,10,10)}
    checks['padded_DQN_update']=t.train_on_batch(b)
    dump(HERE/'evidence/PREFLIGHT.json',{'pass':True,'checks':checks,'probe_seeds':[91991,91992],
         'scope':'training/synthetic probes only; no final inputs; no U weight changes','git':git()})
    print('PREFLIGHT_PASS',flush=True)

if __name__=='__main__':main()

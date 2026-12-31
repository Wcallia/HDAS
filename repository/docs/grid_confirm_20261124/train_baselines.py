import argparse, sys, os, time, random
from dataclasses import asdict
from types import SimpleNamespace
from common import *
setup()
import numpy as np
import torch
import revision_experiment as rev

def flat(seed,steps,out):
    original=rev.build
    recorder=[]
    def build(flags,run_dir=None,device='cpu'):
        args,runner=original(flags,run_dir,device)
        recorder.append(ExposureRecorder(runner.envs.envs[0],out))
        dump(out/'initial_effective_args.json',vars(args))
        return args,runner
    rev.build=build
    rev.train(SimpleNamespace(output=out,case='flat_hist',seed=seed,steps=steps,
              env_flags=' '.join(flags_for('flat',seed,steps)),device='cpu'))
    recorder[0].finish(False)
    assert recorder[0].total==steps

def madqn(seed,steps,out):
    import c0_r1_madqn as r1
    from onpolicy.config import get_config
    from onpolicy.scripts.train.train_my import parse_args
    from onpolicy.algorithms.adapted_madqn import AdaptedMADQNConfig,AdaptedMADQNTrainer
    from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    flags=['--env_name','MEC','--scenario_name','simple_spread','--algorithm_name','rmappo',
           '--num_agents','10','--n_rollout_threads','1','--use_dag']+flags_for('madqn',seed,steps)
    args=parse_args(flags,get_config());args.use_wandb=False;args.use_load_mask=False
    assert not args.workflow_trace_dir
    cfg=AdaptedMADQNConfig(obs_dim=17,action_dim=10,num_servers=8,max_servers=8,gamma=1.,epsilon_decay_steps=32000)
    trainer=AdaptedMADQNTrainer(cfg,device='cpu')
    buf=JointReplayBuffer(10000,10,17,10)
    action_rng=np.random.default_rng(seed);replay_rng=np.random.default_rng(seed+3000000)
    class PaddedR1(r1.R1Env):
        def step(self,actions,budget_end=False):
            obs,_,rewards,dones,_,avail=self.env.step(np.eye(10,dtype=np.float32)[actions])
            done=bool(r1.is_episode_done(self.world))
            assert all(bool(d)==done for d in dones)
            rewards=np.asarray(rewards,dtype=np.float32).reshape(10)
            assert np.all(rewards==rewards[0])
            self.stream_return+=float(rewards[0])
            info=dict(getattr(self.world,'_c0_r1_reward_info',{}))
            if info.get('issued'):self.reward_events.append(dict(slot=self.world.time,**info))
            return (np.asarray(obs,dtype=np.float32),rewards,np.full(10,float(done),np.float32),
                    np.full(10,float(budget_end and not done),np.float32),np.asarray(avail,dtype=np.float32))
    env=PaddedR1(args);rec=ExposureRecorder(env.env,out)
    obs,avail=env.reset()
    manifest={'case':'adapted_madqn','seed':seed,'steps':steps,'flags':flags,'config':vars(args),
              'madqn_config':asdict(cfg),'obs_dim':17,'action_dim':10,'max_servers':8,'interface_num_servers':8,
              'env_flags':' '.join(flags),'git_commit':git(),'device':'cpu','training_trace':'',
              'replay':{'capacity':10000,'warmup':256,'batch':64,'updates_per_slot_after_warmup':1},
              'checkpoint_selection':'fixed final32000 only; intermediate snapshots are archival, never scored'}
    dump(out/'manifest.json',manifest)
    start=time.monotonic();raw=[];metadata=[]
    for step in range(1,steps+1):
        acts=trainer.act(obs,avail,step-1,rng=action_rng)
        result=env.step(acts,budget_end=step==steps)
        tr=r1.transition(obs,acts,avail,result);buf.push(tr)
        raw.append(tr);metadata.append({'env_step':step,'episode':env.episode,'slot':int(env.world.time)})
        if len(buf)>=256:
            metrics=trainer.train_on_batch(buf.sample(64,'cpu',rng=replay_rng))
            assert all(np.isfinite(v) for v in metrics.values())
            append(out/'q_updates.jsonl',{'env_step':step,'update':trainer.train_steps,**metrics})
        obs,avail=tr.next_obs,tr.next_available_actions
        if tr.dones[0]:
            cohort=env.record(True)
            dump(out/'cohorts'/f'episode_{env.episode:04d}.json',cohort)
            if step<steps:obs,avail=env.reset()
        if step%200==0:
            print('TRAIN_PROGRESS',json.dumps({'kind':'madqn','seed':seed,'slots':step,'updates':trainer.train_steps,'elapsed':time.monotonic()-start}),flush=True)
        if step%8000==0 or step==steps:
            snap=out/'checkpoints'/f'slots_{step}';(snap/'models').mkdir(parents=True)
            torch.save({f'q{i}':n.state_dict() for i,n in enumerate(trainer.q_networks)},snap/'models/madqn.pt')
            torch.save({'online':trainer.q_networks.state_dict(),'target':trainer.target_networks.state_dict(),
                        'optimizer':trainer.optimizer.state_dict(),'steps':trainer.train_steps,
                        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                        'action_rng':action_rng.bit_generator.state,'replay_rng':replay_rng.bit_generator.state},snap/'training_state.pt')
            r1.save_transitions(out/f'replay_to_{step}.npz',raw,metadata);raw=[];metadata=[]
            dump(snap/'checkpoint.json',{'steps':step,'seconds':time.monotonic()-start,'sha256':sha(snap/'models/madqn.pt'),
                                        'resume_scope':'weights/optimizer/RNG only; no exact environment continuation'})
    rec.finish(False);env.env.close()
    (out/'models').mkdir()
    import shutil
    shutil.copy2(out/'checkpoints'/f'slots_{steps}/models/madqn.pt',out/'models/madqn.pt')
    assert trainer.train_steps==max(0,steps-255)
    dump(out/'complete.json',{'steps':steps,'seconds':time.monotonic()-start,'updates':trainer.train_steps,
         'checkpoint_sha256':{'madqn.pt':sha(out/'models/madqn.pt')},'meta_updates':0})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('kind',choices=['flat','madqn']);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--steps',type=int,default=32000);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();os.environ['HDAS_TRAIN_GRID_LOG']=str(a.output/'grid_mix.jsonl')
    # make_world logs reset0 before rev.train creates its run directory; rev.train creates it first.
    {'flat':flat,'madqn':madqn}[a.kind](a.seed,a.steps,a.output)

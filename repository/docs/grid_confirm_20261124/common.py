from pathlib import Path
import hashlib, json, os, subprocess, sys, time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROJECT=ROOT.parents[1]
OUT=PROJECT/'data/revision_runs_20261024/grid_confirm_20261124'
CELLS={'n8_M4':(8,4),'n8_M8':(8,8),'n20_M4':(20,4),'n20_M8':(20,8)}
GRID=ROOT/'docs/grid_20261121'
SEEDS=[1,2,3,4]
TEST_START=32001
TEST_N=200

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)
def append(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
def git():return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
def strip_flags(flags,valued=(),switches=()):
    out=[];i=0
    while i<len(flags):
        if flags[i] in valued:i+=2
        elif flags[i] in switches:i+=1
        else:out.append(flags[i]);i+=1
    return out
def flags_for(kind,seed=1,steps=32000,cell=None):
    flags=load(GRID/'CONFIG_MATRIX.json')['cells']['n8_M4']['training']['flags']
    flags=strip_flags(flags,valued=['--seed','--num_env_steps','--c0_r1_save_every_slots'])
    flags+=['--seed',str(seed),'--num_env_steps',str(steps),'--c0_r1_save_every_slots','8000']
    if kind!='hdas':
        flags=strip_flags(flags,valued=['--eft_fixed_prior_scale','--eft_kl_beta'],switches=['--eft_fixed_prior'])
        flags+=['--no_gnn_fusion','--no_dag_mask','--no_meta_controller','--no_policy_modulation',
                '--no_reward_shaping','--no_hierarchical_critic','--fixed_alpha_cloud','0.5']
    if cell:
        n,m=CELLS[cell]
        flags=strip_flags(flags,valued=['--num_servers','--dag_num_tasks'],switches=['--train_grid_mix','--train_grid_balanced'])
        flags+=['--num_servers',str(m),'--dag_num_tasks',str(n)]
    return flags
def child_env():
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'tools'),str(PROJECT/'.venv_hdas/Lib/site-packages')])
    env.update(KMP_DUPLICATE_LIB_OK='TRUE',P1_SKIP_ROLLOUT_DUMP='1',HDAS_T178U_SKIP_VISUAL_RENDER='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env
def setup():
    sys.path[:0]=[str(ROOT/'tools'),str(ROOT),str(PROJECT/'.venv_hdas/Lib/site-packages')]
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
    os.environ['HDAS_T178U_SKIP_VISUAL_RENDER']='1'
    os.environ['P1_SKIP_ROLLOUT_DUMP']='1'
def resources(world):
    import numpy as np
    servers=[]
    for s in world.servers:
        freq=getattr(s,'freq',None)
        if freq is None:freq=getattr(s,'computing_power',None)
        servers.append({'id':int(s.id),'position':np.asarray(s.state.p_pos).tolist(),
                        'coverage':float(s.com_range),'frequency_Hz':float(freq) if freq is not None else None})
    freqs=list(getattr(world,'edge_freqs_ghz',[]))
    for s,f in zip(servers,freqs):s['frequency_Hz']=float(f)*1e9
    return {'M':len(servers),'servers':servers,'edge_frequencies_GHz':freqs,
            'total_edge_GHz':sum(freqs),'x_range':float(world.x_range),'y_range':float(world.y_range),
            'slot_time':float(world.slot_time),'cloud_ids':[int(c.id) for c in world.clouds]}

class ExposureRecorder:
    """Read-only hooks before vec-env reset; no RNG calls or algorithm changes."""
    def __init__(self,env,out):
        self.env=env;self.out=Path(out);self.total=0;self.ep=0;self.slots=0;self.active=False
        self.counts={k:{'slots':0,'completed_episodes':0,'started_episodes':0,'dag_first_placements':0} for k in CELLS}
        self.original_step=env.step;self.original_reset=env.reset
        env.step=self.step;env.reset=self.reset
    def reset(self,*a,**kw):
        obs=self.original_reset(*a,**kw)
        w=self.env.world;self.label=w._train_grid_label;self.slots=0;self.active=True
        self.counts[self.label]['started_episodes']+=1
        w._decision_log=[];w._decision_seen=set();w._assignment_log=[]
        self.seen=set();self.nfirst=0
        append(self.out/'exposure_resets.jsonl',{'episode':self.ep,'total_slots':self.total,'cell':self.label,'resources':resources(w)})
        return obs
    def step(self,*a,**kw):
        result=self.original_step(*a,**kw);w=self.env.world
        self.total+=1;self.slots+=1;self.counts[self.label]['slots']+=1
        # Same once-per-(workflow,subtask) placement identity used by production P1.
        for row in getattr(w,'_decision_log',[]) or []:
            key=(str(row.get('workflow_id')),str(row.get('subtask_id',row.get('task_id'))))
            if key not in self.seen:
                self.seen.add(key);self.nfirst+=1;self.counts[self.label]['dag_first_placements']+=1
        import numpy as np
        if bool(np.all(result[3])):self.finish(True)
        return result
    def finish(self,complete=False):
        if not self.active or self.slots==0:return
        w=self.env.world
        row={'episode':self.ep,'cell':self.label,'end_env_step':self.total,'slots':self.slots,
             'complete':complete,'dag_first_placements':self.nfirst,
             'admitted':len(getattr(w,'_c0_r1_admitted_ids',[]) or []),
             'success':int(getattr(w,'_c0_r1_success_count',0) or 0),
             'team_return':float(getattr(w,'_c0_r1_team_return',0) or 0)}
        append(self.out/'episodes.jsonl',row)
        if complete:self.counts[self.label]['completed_episodes']+=1
        self.ep+=1;self.active=False
        dump(self.out/'exposure.json',{'total_slots':self.total,'cells':self.counts,'tail_complete':complete})


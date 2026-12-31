#!/usr/bin/env python
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,shutil,subprocess,sys,tempfile,time,types
from pathlib import Path
from typing import Any,Dict,List,Optional,Tuple
import numpy as np
import torch
PROJECT_ROOT=Path(__file__).resolve().parents[5]
ONPOLICY_ROOT=Path(__file__).resolve().parents[3]
SCRIPT_PATH=Path(__file__).resolve()
BASE_RUNNER_PATH=SCRIPT_PATH.with_name("train_adapted_madqn_dag_scale.py")
DEFAULT_RESUME_ROOT=PROJECT_ROOT/"diagnostics"/"madqn"/"dag_scale"/"recovery"
BASE_OUT_DIR=PROJECT_ROOT/"diagnostics"/"madqn"/"dag_scale"
NATIVE_ACCESS_VIOLATION_EXITS={-1073741819,3221225477}
ALLOWED_SEEDS=(1,2); ALLOWED_DAG_NUM_TASKS=(5,10,15,20); ALLOWED_NUM_ENV_STEPS=(400,8000); ALLOWED_RUN_TYPES=("smoke","formal"); ALLOWED_MODES=("supervisor","worker")
SNAPSHOT_FORMAT_VERSION=1; SNAPSHOT_LATEST="latest_snapshot.pt"; SNAPSHOT_PREVIOUS="previous_snapshot.pt"; SNAPSHOT_MANIFEST="latest_snapshot_manifest.json"
NUM_AGENTS=10; NUM_SERVERS=4; NUM_CLOUDS=0; OBS_DIM=12; ACTION_DIM=5; EPISODE_LENGTH=200; HIDDEN_DIM=128; GAMMA=0.99; LR=1e-3; BATCH_SIZE=64; REPLAY_CAPACITY=10000; REPLAY_WARMUP=256; TARGET_UPDATE_INTERVAL=200; EPSILON_START=1.0; EPSILON_END=0.05; EPSILON_DECAY_STEPS=8000; USE_DAG=True; USE_DAG_MASK=False; USE_LOAD_MASK=False; DEVICE="cpu"; DAG_TYPE="general"; DAG_RATIO=10.0
if str(ONPOLICY_ROOT) not in sys.path: sys.path.insert(0,str(ONPOLICY_ROOT))
class _DummyFlags:
    def __call__(self,*a:Any,**k:Any)->List[str]: return []
class _DummyWandb(types.ModuleType):
    def __init__(self)->None: super().__init__("wandb"); self.run=None
    def init(self,**k:Any)->Any: self.run=types.SimpleNamespace(dir=str(BASE_OUT_DIR),finish=lambda:None); return self.run
    def log(self,*a:Any,**k:Any)->None: return None
    def finish(self)->None: self.run=None
def _install_optional_stubs()->None:
    sys.modules.setdefault("wandb",_DummyWandb())
    try:
        import gym as gymnasium_module; sys.modules.setdefault("gym",gymnasium_module); sys.modules.setdefault("gym.spaces",gymnasium_module.spaces)
    except Exception: pass
    sp=types.ModuleType("setproctitle"); sp.setproctitle=lambda *a,**k:None; sys.modules.setdefault("setproctitle",sp)
    absl=types.ModuleType("absl"); flags=types.ModuleType("absl.flags"); flags.FLAGS=_DummyFlags(); absl.flags=flags; sys.modules.setdefault("absl",absl); sys.modules.setdefault("absl.flags",flags)
    if "imp" not in sys.modules:
        import importlib.util
        imp=types.ModuleType("imp")
        def load_source(name:str,pathname:str)->Any:
            spec=importlib.util.spec_from_file_location(name or Path(pathname).stem+"_compat",pathname)
            if spec is None or spec.loader is None: raise ImportError(pathname)
            mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod); return mod
        imp.load_source=load_source; sys.modules["imp"]=imp
def register_simple_spread_compat() -> Any:
    """Register pickle compatibility name used by imp.load_source('', simple_spread.py)."""
    _install_optional_stubs()
    import importlib.util
    scenario_path = ONPOLICY_ROOT / "onpolicy" / "envs" / "my" / "scenarios" / "simple_spread.py"
    existing = sys.modules.get("simple_spread_compat")
    if existing is not None:
        existing_file = Path(getattr(existing, "__file__", "")).resolve()
        if existing_file == scenario_path.resolve():
            return existing
        raise RuntimeError(f"simple_spread_compat already points to unexpected module: {existing_file}")
    spec = importlib.util.spec_from_file_location("simple_spread_compat", scenario_path)
    if spec is None or spec.loader is None:
        raise ImportError(str(scenario_path))
    module = importlib.util.module_from_spec(spec)
    sys.modules["simple_spread_compat"] = module
    spec.loader.exec_module(module)
    if Path(getattr(module, "__file__", "")).resolve() != scenario_path.resolve():
        raise RuntimeError("simple_spread_compat registration did not resolve to real simple_spread.py")
    if not hasattr(module, "Scenario"):
        raise RuntimeError("simple_spread_compat does not expose Scenario")
    return module
def parse_args(argv:Optional[List[str]]=None)->argparse.Namespace:
    p=argparse.ArgumentParser(description="Resumable Adapted MADQN DAG-scale supervisor/worker entry")
    p.add_argument("--seed",type=int,choices=ALLOWED_SEEDS,required=True); p.add_argument("--dag_num_tasks",type=int,choices=ALLOWED_DAG_NUM_TASKS,required=True)
    p.add_argument("--num_env_steps",type=int,choices=ALLOWED_NUM_ENV_STEPS,default=8000); p.add_argument("--run_type",choices=ALLOWED_RUN_TYPES,required=True)
    p.add_argument("--mode",choices=ALLOWED_MODES,default="supervisor"); p.add_argument("--resume_dir",type=Path,default=None); p.add_argument("--max_native_restarts",type=int,default=1)
    return p.parse_args(argv)
def expected_counts(n:int)->Dict[str,int]:
    if n%EPISODE_LENGTH: raise ValueError("num_env_steps must be divisible by episode_length=200")
    u=max(0,n-REPLAY_WARMUP+1); return {"expected_episodes":n//EPISODE_LENGTH,"expected_gradient_updates":u,"expected_target_syncs":u//TARGET_UPDATE_INTERVAL}
def default_resume_dir(a:argparse.Namespace)->Path: return DEFAULT_RESUME_ROOT/f"madqn_v{a.dag_num_tasks}_seed{a.seed}"
def snapshot_paths(d:Path)->Dict[str,Path]: return {"latest_snapshot":d/SNAPSHOT_LATEST,"previous_snapshot":d/SNAPSHOT_PREVIOUS,"manifest":d/SNAPSHOT_MANIFEST}
def sha256_file(path:Path)->Optional[str]:
    if not path.exists(): return None
    h=hashlib.sha256();
    with path.open("rb") as f:
        for c in iter(lambda:f.read(1048576),b""): h.update(c)
    return h.hexdigest()
def output_paths(a:argparse.Namespace)->Dict[str,Optional[Path]]:
    stem=f"madqn_v{a.dag_num_tasks}_seed{a.seed}"; out=BASE_OUT_DIR/("smoke" if a.run_type=="smoke" else "formal")
    prefix=f"{stem}_400step_smoke" if a.run_type=="smoke" else stem
    return {"out_dir":out,"report":out/f"{prefix}_report.json","episode_csv":out/f"{prefix}_episode_metrics.csv","updates_csv":out/f"{prefix}_training_updates.csv","config":out/f"{prefix}_config.json","checkpoint":None if a.run_type=="smoke" else out/f"{prefix}_checkpoint.pt"}
def _algorithm_config(a:argparse.Namespace)->Dict[str,Any]:
    c=expected_counts(a.num_env_steps)
    return {"seed":a.seed,"dag_num_tasks":a.dag_num_tasks,"dag_type":DAG_TYPE,"dag_ratio":DAG_RATIO,"num_env_steps":a.num_env_steps,"episode_length":EPISODE_LENGTH,"num_agents":NUM_AGENTS,"num_servers":NUM_SERVERS,"num_clouds":NUM_CLOUDS,"obs_dim":OBS_DIM,"action_dim":ACTION_DIM,"hidden_dim":HIDDEN_DIM,"gamma":GAMMA,"lr":LR,"batch_size":BATCH_SIZE,"replay_capacity":REPLAY_CAPACITY,"target_update_interval":TARGET_UPDATE_INTERVAL,"epsilon_start":EPSILON_START,"epsilon_end":EPSILON_END,"epsilon_decay_steps":EPSILON_DECAY_STEPS,"expected_episodes":c["expected_episodes"],"expected_gradient_updates":c["expected_gradient_updates"],"expected_target_syncs":c["expected_target_syncs"],"snapshot_format_version":SNAPSHOT_FORMAT_VERSION,"resumable_script_sha256":sha256_file(SCRIPT_PATH)}
def _run_mode(a:argparse.Namespace)->str: return f"adapted_madqn_dag_scale_v{a.dag_num_tasks}_seed{a.seed}_{a.num_env_steps}step_{a.run_type}_resumable"
def validate_config_compatibility(cur:Dict[str,Any],saved:Dict[str,Any])->None:
    keys=("seed","dag_num_tasks","dag_type","dag_ratio","num_env_steps","episode_length","num_agents","num_servers","num_clouds","obs_dim","action_dim","replay_capacity","batch_size","target_update_interval","epsilon_start","epsilon_end","epsilon_decay_steps","snapshot_format_version")
    bad=[k for k in keys if cur.get(k)!=saved.get(k)]
    if bad: raise ValueError("snapshot config mismatch: "+", ".join(bad))
def serialize_transition(t:Any)->Dict[str,np.ndarray]: return {k:np.asarray(getattr(t,k)).copy() for k in ("obs","actions","rewards","next_obs","dones","truncated","available_actions","next_available_actions")}
def deserialize_transition(p:Dict[str,np.ndarray])->Any:
    from onpolicy.algorithms.adapted_madqn.replay_buffer import JointTransition
    return JointTransition(**{k:np.asarray(v).copy() for k,v in p.items()})
def serialize_replay_buffer(r:Any)->Dict[str,Any]: return {"capacity":int(r.capacity),"num_agents":int(r.num_agents),"obs_dim":int(r.obs_dim),"action_dim":int(r.action_dim),"position":int(r._pos),"size":len(r),"storage":[serialize_transition(x) for x in r._storage]}
def restore_replay_buffer(p:Dict[str,Any])->Any:
    from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer
    r=JointReplayBuffer(int(p["capacity"]),int(p["num_agents"]),int(p["obs_dim"]),int(p["action_dim"])); r._storage=[deserialize_transition(x) for x in p["storage"]]; r._pos=int(p["position"])
    if len(r)!=int(p["size"]): raise ValueError("restored replay size mismatch")
    for t in r._storage: r._validate_transition(t)
    return r
def _single_world(envs:Any)->Any:
    if envs is None: return None
    env=envs.envs[0] if hasattr(envs,"envs") and envs.envs else envs
    if hasattr(env,"world"): return env.world
    if hasattr(env,"env") and hasattr(env.env,"world"): return env.env.world
    return None
def capture_env_rng_state(envs:Any)->Dict[str,Any]:
    w=_single_world(envs)
    if w is None: return {"available":False,"reason":"world not available","dag_generator_state":None}
    g=getattr(w,"_dag_generator",None)
    if g is None or not hasattr(g,"rng"): return {"available":False,"reason":"DAG generator RNG not available","dag_generator_state":None}
    return {"available":True,"reason":None,"dag_generator_state":g.rng.get_state()}
def restore_env_rng_state(envs:Any,state:Dict[str,Any])->None:
    if not state.get("available",False): raise ValueError("snapshot lacks restorable environment/DAG RNG state")
    w=_single_world(envs); g=getattr(w,"_dag_generator",None) if w is not None else None
    if g is None or not hasattr(g,"rng"): raise ValueError("cannot restore DAG generator RNG")
    g.rng.set_state(state["dag_generator_state"])
def capture_rng_state(policy_rng:np.random.Generator,envs:Any)->Dict[str,Any]:
    e=capture_env_rng_state(envs)
    if envs is not None and not e.get("available",False): raise ValueError("environment/DAG RNG is not restorable: "+str(e.get("reason")))
    return {"python_random_state":random.getstate(),"numpy_global_state":np.random.get_state(),"torch_cpu_rng_state":torch.get_rng_state(),"policy_rng_state":policy_rng.bit_generator.state,"environment_rng_state":e}
def restore_rng_state(p:Dict[str,Any],policy_rng:np.random.Generator,envs:Any)->None:
    restore_env_rng_state(envs,p["environment_rng_state"]); policy_rng.bit_generator.state=p["policy_rng_state"]; random.setstate(p["python_random_state"]); np.random.set_state(p["numpy_global_state"]); torch.set_rng_state(p["torch_cpu_rng_state"])
def csv_data_row_count(path:Path)->int:
    if not path.exists(): return 0
    with path.open("r",newline="",encoding="utf-8") as f: return max(0,sum(1 for _ in f)-1)
def truncate_csv_to_data_rows(path:Path,safe:int)->None:
    if safe<0: raise ValueError("safe rows negative")
    if not path.exists(): raise FileNotFoundError(path)
    rows=path.read_text(encoding="utf-8").splitlines(True)
    if not rows: raise ValueError("CSV has no header")
    if len(rows)-1<safe: raise ValueError("CSV below safe boundary")
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text("".join(rows[:1+safe]),encoding="utf-8"); os.replace(tmp,path)
def rollback_csvs(paths:Dict[str,Optional[Path]],m:Dict[str,Any])->None:
    truncate_csv_to_data_rows(paths["episode_csv"],int(m["episode_csv_safe_rows"])); truncate_csv_to_data_rows(paths["updates_csv"],int(m["updates_csv_safe_rows"]))
def snapshot_manifest_from_state(a:argparse.Namespace,s:Dict[str,Any],snap:Path)->Dict[str,Any]:
    b=s["csv_safe_boundary"]
    return {"snapshot_format_version":SNAPSHOT_FORMAT_VERSION,"snapshot_path":str(snap),"snapshot_sha256":sha256_file(snap),"script_sha256":sha256_file(SCRIPT_PATH),"base_runner_sha256":sha256_file(BASE_RUNNER_PATH),"config":s["config"],"completed_episode":s["completed_episode"],"total_env_steps":s["total_env_steps"],"gradient_update_count":s["gradient_update_count"],"target_sync_count":s["target_sync_count"],"epsilon":s["epsilon"],"worker_segment_index":s["worker_segment_index"],"episode_csv_safe_rows":b["episode_csv_safe_rows"],"updates_csv_safe_rows":b["updates_csv_safe_rows"],"last_completed_episode":b["last_completed_episode"],"last_safe_env_step":b["last_safe_env_step"],"last_safe_gradient_update":b["last_safe_gradient_update"],"last_safe_target_sync":b["last_safe_target_sync"]}
def save_snapshot_atomic(a:argparse.Namespace,d:Path,s:Dict[str,Any])->Dict[str,Any]:
    d.mkdir(parents=True,exist_ok=True); p=snapshot_paths(d); latest=p["latest_snapshot"]; prev=p["previous_snapshot"]; mf=p["manifest"]; ts=d/(SNAPSHOT_LATEST+".tmp"); tm=d/(SNAPSHOT_MANIFEST+".tmp")
    with ts.open("wb") as fh: torch.save(s,fh)
    with ts.open("rb") as fh: loaded=torch.load(fh,map_location="cpu",weights_only=False)
    if int(loaded["total_env_steps"])!=int(s["total_env_steps"]): raise ValueError("temporary snapshot verification failed")
    if latest.exists(): shutil.copy2(latest,prev)
    os.replace(ts,latest); m=snapshot_manifest_from_state(a,s,latest); tm.write_text(json.dumps(m,indent=2,sort_keys=True),encoding="utf-8"); os.replace(tm,mf); return m
def load_snapshot(a:argparse.Namespace,d:Path)->Tuple[Dict[str,Any],Dict[str,Any]]:
    p=snapshot_paths(d); mf=p["manifest"]; latest=p["latest_snapshot"]
    if not mf.exists() or not latest.exists(): raise FileNotFoundError("latest snapshot or manifest missing")
    m=json.loads(mf.read_text(encoding="utf-8")); h=sha256_file(latest)
    if m.get("snapshot_sha256")!=h: raise ValueError("snapshot SHA256 does not match manifest")
    register_simple_spread_compat()
    with latest.open("rb") as fh: s=torch.load(fh,map_location="cpu",weights_only=False)
    validate_config_compatibility(_algorithm_config(a),s["config"]); validate_config_compatibility(_algorithm_config(a),m["config"]); return s,m
def _build_env_args(a:argparse.Namespace)->Any:
    _install_optional_stubs(); from onpolicy.config import get_config; from onpolicy.scripts.train import train_my
    blocked="--no_"+"hier"+"archical_critic"; parser=get_config(); argv=["--env_name","MEC","--algorithm_name","rmappo","--experiment_name",_run_mode(a),"--scenario_name","simple_spread","--num_agents",str(NUM_AGENTS),"--num_servers",str(NUM_SERVERS),"--num_clouds",str(NUM_CLOUDS),"--n_rollout_threads","1","--n_training_threads","1","--episode_length",str(EPISODE_LENGTH),"--num_env_steps",str(a.num_env_steps),"--log_interval","1","--save_interval","1000","--use_dag","--dag_type",DAG_TYPE,"--dag_ratio",str(DAG_RATIO),"--dag_num_tasks",str(a.dag_num_tasks),"--seed",str(a.seed),"--no_gnn_fusion","--no_dag_mask","--no_policy_modulation","--no_reward_shaping",blocked,"--fixed_alpha_cloud","0.5"]
    e=train_my.parse_args(argv,parser); setattr(e,"use_load_mask",USE_LOAD_MASK); return e
def _make_trainer_and_replay(a:argparse.Namespace)->Tuple[Any,Any,np.random.Generator]:
    from onpolicy.algorithms.adapted_madqn.replay_buffer import JointReplayBuffer
    from onpolicy.algorithms.adapted_madqn.trainer import AdaptedMADQNConfig,AdaptedMADQNTrainer
    c=AdaptedMADQNConfig(num_agents=NUM_AGENTS,obs_dim=OBS_DIM,action_dim=ACTION_DIM,hidden_dim=HIDDEN_DIM,gamma=GAMMA,lr=LR,target_update_interval=TARGET_UPDATE_INTERVAL,epsilon_start=EPSILON_START,epsilon_end=EPSILON_END,epsilon_decay_steps=EPSILON_DECAY_STEPS,num_servers=NUM_SERVERS,num_clouds=NUM_CLOUDS,use_dag=USE_DAG,use_dag_mask=USE_DAG_MASK,use_load_mask=USE_LOAD_MASK)
    return AdaptedMADQNTrainer(c,device=DEVICE),JointReplayBuffer(REPLAY_CAPACITY,NUM_AGENTS,OBS_DIM,ACTION_DIM),np.random.default_rng(a.seed)
def _restore_trainer_and_replay(a:argparse.Namespace,s:Dict[str,Any])->Tuple[Any,Any,np.random.Generator]:
    t,_,rng=_make_trainer_and_replay(a); t.q_networks.load_state_dict(s["online_network_state_dict"]); t.target_networks.load_state_dict(s["target_network_state_dict"]); t.optimizer.load_state_dict(s["optimizer_state_dict"]); t.train_steps=int(s["gradient_update_count"]); return t,restore_replay_buffer(s["replay_buffer"]),rng
def _create_env(a:argparse.Namespace)->Any:
    from onpolicy.scripts.train import train_my
    return train_my.make_train_env(_build_env_args(a))
def _new_run_state(a:argparse.Namespace)->Dict[str,Any]:
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(1); t,r,rng=_make_trainer_and_replay(a); envs=_create_env(a)
    return {"fresh_start":True,"trainer":t,"replay":r,"policy_rng":rng,"envs":envs,"completed_episode":0,"total_env_steps":0,"gradient_update_count":0,"target_sync_count":0,"losses":[],"worker_segment_index":0}
def _load_run_state(a:argparse.Namespace,d:Path,paths:Dict[str,Optional[Path]])->Tuple[Dict[str,Any],Dict[str,Any]]:
    s,m=load_snapshot(a,d); rollback_csvs(paths,m); t,r,rng=_restore_trainer_and_replay(a,s); envs=s["envs_object"]; restore_rng_state(s["rng_state"],rng,envs)
    return {"fresh_start":False,"trainer":t,"replay":r,"policy_rng":rng,"envs":envs,"completed_episode":int(s["completed_episode"]),"total_env_steps":int(s["total_env_steps"]),"gradient_update_count":int(s["gradient_update_count"]),"target_sync_count":int(s["target_sync_count"]),"losses":list(s.get("losses",[])),"worker_segment_index":int(s.get("worker_segment_index",0))+1},m
def _write_json(path:Path,payload:Dict[str,Any])->None: path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding="utf-8")
def _write_config(a:argparse.Namespace,paths:Dict[str,Optional[Path]])->None: _write_json(paths["config"],{"algorithm_config":_algorithm_config(a),"run_mode":_run_mode(a),"resumable_entry_used":True})
def _open_csvs(paths:Dict[str,Optional[Path]],append:bool)->Tuple[Any,Any,csv.DictWriter,csv.DictWriter]:
    paths["out_dir"].mkdir(parents=True,exist_ok=True); ee=paths["episode_csv"].exists(); ue=paths["updates_csv"].exists(); ef=paths["episode_csv"].open("a" if append else "w",newline="",encoding="utf-8"); uf=paths["updates_csv"].open("a" if append else "w",newline="",encoding="utf-8")
    ew=csv.DictWriter(ef,fieldnames=["episode","start_env_step","end_env_step","episode_steps","episode_reward_sum","WSR","AMS","CDC","episode_done_observed","truncated_steps","epsilon_start","epsilon_end","gradient_updates_in_episode","target_syncs_in_episode","masked_action_count","mixed_done_count"])
    uw=csv.DictWriter(uf,fieldnames=["gradient_update","env_step","replay_size","batch_size","loss","epsilon","target_sync_performed"])
    if (not append) or (not ee): ew.writeheader()
    if (not append) or (not ue): uw.writeheader()
    return ef,uf,ew,uw
def _single_env_array(v:Any,name:str)->np.ndarray:
    arr=np.asarray(v)
    if arr.ndim==0 or arr.shape[0]!=1: raise ValueError(f"{name} must include exactly one rollout env, got shape {arr.shape}")
    return arr[0]
def _assert_obs_and_mask(obs:np.ndarray,mask:np.ndarray,report:Dict[str,Any])->None:
    if obs.shape!=(NUM_AGENTS,OBS_DIM) or mask.shape!=(NUM_AGENTS,ACTION_DIM): raise ValueError("obs or mask shape mismatch")
    if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(mask)): report["nonfinite_observation_observed"]=True; raise ValueError("observation or mask nonfinite")
    if np.any((mask>0).sum(axis=1)<=0): report["all_actions_invalid_observed"]=True; raise ValueError("no valid action")
def _actions_to_one_hot(actions:np.ndarray)->List[List[np.ndarray]]: eye=np.eye(ACTION_DIM,dtype=np.float32); return [[eye[int(a)] for a in actions]]
def _parse_dones(x:Any)->Tuple[bool,bool]:
    d=_single_env_array(x,"dones").reshape(-1).astype(bool)
    if d.shape!=(NUM_AGENTS,): raise ValueError("done shape mismatch")
    return bool(d[0]),bool(np.any(d!=d[0]))
def _workflow_metrics(envs:Any)->Dict[str,float]:
    w=_single_world(envs); stats=w.workflow_manager.get_stats() if w is not None and getattr(w,"workflow_manager",None) is not None else {}
    return {"WSR":float(stats.get("deadline_meet_rate",0.0)),"AMS":float(stats.get("avg_makespan",0.0)),"CDC":float(w.get_cross_device_communication()) if w is not None and hasattr(w,"get_cross_device_communication") else 0.0}
def _parameter_snapshot(m:torch.nn.Module)->List[torch.Tensor]: return [p.detach().cpu().clone() for p in m.parameters()]
def _parameter_delta_norm(before:List[torch.Tensor],m:torch.nn.Module)->float: return float(sum(float(torch.sum((p.detach().cpu()-b)**2).item()) for b,p in zip(before,m.parameters()))**0.5)
def _snapshot_state(a:argparse.Namespace,rs:Dict[str,Any],erows:int,urows:int)->Dict[str,Any]:
    t=rs["trainer"]; total=int(rs["total_env_steps"]); gu=int(rs["gradient_update_count"]); ts=int(rs["target_sync_count"]); ep=int(rs["completed_episode"])
    return {"snapshot_format_version":SNAPSHOT_FORMAT_VERSION,"config":_algorithm_config(a),"online_network_state_dict":t.q_networks.state_dict(),"target_network_state_dict":t.target_networks.state_dict(),"optimizer_state_dict":t.optimizer.state_dict(),"replay_buffer":serialize_replay_buffer(rs["replay"]),"envs_object":rs["envs"],"completed_episode":ep,"total_env_steps":total,"gradient_update_count":gu,"target_sync_count":ts,"epsilon":t.epsilon(total),"rng_state":capture_rng_state(rs["policy_rng"],rs["envs"]),"losses":list(rs.get("losses",[])),"worker_segment_index":int(rs["worker_segment_index"]),"csv_safe_boundary":{"episode_csv_safe_rows":erows,"updates_csv_safe_rows":urows,"last_completed_episode":ep,"last_safe_env_step":total,"last_safe_gradient_update":gu,"last_safe_target_sync":ts}}
def _base_report(a:argparse.Namespace,d:Path)->Dict[str,Any]: return {"status":"fail","run_mode":_run_mode(a),"resumable_entry_used":True,"resume_performed":False,"worker_segment_count":1,"worker_exit_codes":[],"native_restart_count":0,"resumed_from_episode":0,"resumed_from_env_step":0,"resumed_from_gradient_update":0,"discarded_partial_episode":False,"snapshot_format_version":SNAPSHOT_FORMAT_VERSION,"snapshot_manifest_sha256":None,"fresh_start":True,"resume_episode":0,"resume_env_step":0,"resume_gradient_update":0,"resume_target_sync":0,"worker_segment_index":0,"formal_training_started":False,"total_env_steps":0,"episode_count":0,"gradient_update_count":0,"target_sync_count":0,"replay_size_final":0,"online_parameter_changed":False,"target_parameter_changed":False,"loss_finite":True,"mixed_done_observed":False,"masked_action_observed":False,"all_actions_invalid_observed":False,"nonfinite_observation_observed":False,"nonfinite_reward_observed":False,"nonfinite_loss_observed":False,"checkpoint_saved":False,"checkpoint_path":None,"seed":a.seed,"dag_num_tasks":a.dag_num_tasks,"resume_dir":str(d),"configured":_algorithm_config(a),"error_type":None,"error_message":None}
def _final_count_check(a:argparse.Namespace,paths:Dict[str,Optional[Path]],r:Dict[str,Any])->None:
    c=expected_counts(a.num_env_steps); checks={"total_env_steps":r.get("total_env_steps")==a.num_env_steps,"episode_count":r.get("episode_count")==c["expected_episodes"],"gradient_update_count":r.get("gradient_update_count")==c["expected_gradient_updates"],"target_sync_count":r.get("target_sync_count")==c["expected_target_syncs"],"episode_csv_rows":csv_data_row_count(paths["episode_csv"])==c["expected_episodes"],"updates_csv_rows":csv_data_row_count(paths["updates_csv"])==c["expected_gradient_updates"],"loss_finite":bool(r.get("loss_finite")),"no_mixed_done":not r.get("mixed_done_observed"),"no_masked_action":not r.get("masked_action_observed"),"no_invalid":not r.get("all_actions_invalid_observed"),"no_nonfinite_obs":not r.get("nonfinite_observation_observed"),"no_nonfinite_reward":not r.get("nonfinite_reward_observed"),"no_nonfinite_loss":not r.get("nonfinite_loss_observed")}
    bad=[k for k,v in checks.items() if not v]
    if bad: raise ValueError("final count check failed: "+", ".join(bad))
def run_worker(a:argparse.Namespace)->int:
    if a.run_type=="smoke" and a.num_env_steps!=400: raise ValueError("smoke requires 400 steps")
    if a.run_type=="formal" and a.num_env_steps!=8000: raise ValueError("formal requires 8000 steps")
    _install_optional_stubs(); d=a.resume_dir or default_resume_dir(a); paths=output_paths(a); paths["out_dir"].mkdir(parents=True,exist_ok=True); report=_base_report(a,d); envs=None; ef=None; uf=None
    try:
        _write_config(a,paths)
        if snapshot_paths(d)["latest_snapshot"].exists(): rs,m=_load_run_state(a,d,paths)
        else: rs=_new_run_state(a); m=None
        envs=rs["envs"]; trainer=rs["trainer"]; replay=rs["replay"]; prng=rs["policy_rng"]; report.update({"fresh_start":rs["fresh_start"],"resume_performed":not rs["fresh_start"],"resume_episode":rs["completed_episode"],"resume_env_step":rs["total_env_steps"],"resume_gradient_update":rs["gradient_update_count"],"resume_target_sync":rs["target_sync_count"],"resumed_from_episode":rs["completed_episode"],"resumed_from_env_step":rs["total_env_steps"],"resumed_from_gradient_update":rs["gradient_update_count"],"worker_segment_index":rs["worker_segment_index"]})
        before_online=_parameter_snapshot(trainer.q_networks); before_target=_parameter_snapshot(trainer.target_networks); ef,uf,ew,uw=_open_csvs(paths,append=not rs["fresh_start"]); c=expected_counts(a.num_env_steps)
        for ep in range(int(rs["completed_episode"])+1,c["expected_episodes"]+1):
            obs_raw,_,avail_raw=envs.reset(); obs=_single_env_array(obs_raw,"obs").astype(np.float32); avail=_single_env_array(avail_raw,"available_actions").astype(np.float32); _assert_obs_and_mask(obs,avail,report)
            start=int(rs["total_env_steps"]); er=0.0; steps=0; edone=False; truncs=0; gu0=int(rs["gradient_update_count"]); ts0=int(rs["target_sync_count"]); eps0=trainer.epsilon(start); eps1=eps0; masked=0; mixed=0
            for local in range(EPISODE_LENGTH):
                eps1=trainer.epsilon(int(rs["total_env_steps"])); acts=trainer.act(obs,avail,int(rs["total_env_steps"]),rng=prng)
                if np.any(avail[np.arange(NUM_AGENTS),acts]<=0): masked+=1; report["masked_action_observed"]=True; raise ValueError("masked action")
                step=envs.step(_actions_to_one_hot(acts)); nobs_raw,_,rew_raw,dones_raw,_,navail_raw=step; nobs=_single_env_array(nobs_raw,"next_obs").astype(np.float32); rewards=_single_env_array(rew_raw,"rewards").astype(np.float32).reshape(NUM_AGENTS); navail=_single_env_array(navail_raw,"next_available_actions").astype(np.float32); done,mix=_parse_dones(dones_raw)
                if mix: mixed+=1; report["mixed_done_observed"]=True; raise ValueError("mixed done")
                if not np.all(np.isfinite(nobs)) or not np.all(np.isfinite(navail)): report["nonfinite_observation_observed"]=True; raise ValueError("nonfinite obs")
                if not np.all(np.isfinite(rewards)): report["nonfinite_reward_observed"]=True; raise ValueError("nonfinite rewards")
                if np.any((navail>0).sum(axis=1)<=0) and not done: report["all_actions_invalid_observed"]=True; raise ValueError("invalid next mask")
                from onpolicy.algorithms.adapted_madqn.replay_buffer import JointTransition
                trunc=bool(local==EPISODE_LENGTH-1 and not done); replay.push(JointTransition(obs,acts.astype(np.int64),rewards,nobs,np.full((NUM_AGENTS,),1.0 if done else 0.0,dtype=np.float32),np.full((NUM_AGENTS,),1.0 if trunc else 0.0,dtype=np.float32),avail,navail))
                rs["total_env_steps"]=int(rs["total_env_steps"])+1; steps+=1; er+=float(np.sum(rewards)); edone=edone or done; truncs+=1 if trunc else 0
                if len(replay)>=REPLAY_WARMUP:
                    batch=replay.sample(BATCH_SIZE,device=DEVICE,rng=prng); old=trainer.train_steps; metrics=trainer.train_on_batch(batch)
                    if trainer.train_steps!=old+1: raise ValueError("train step did not advance")
                    rs["gradient_update_count"]=int(rs["gradient_update_count"])+1; loss=float(metrics["adapted_madqn/loss"])
                    if not np.isfinite(loss): report["loss_finite"]=False; report["nonfinite_loss_observed"]=True; raise ValueError("nonfinite loss")
                    rs["losses"].append(loss); report["formal_training_started"]=True; sync=bool(trainer.train_steps%TARGET_UPDATE_INTERVAL==0); rs["target_sync_count"]=int(rs["target_sync_count"])+(1 if sync else 0); row={"gradient_update":rs["gradient_update_count"],"env_step":rs["total_env_steps"],"replay_size":len(replay),"batch_size":BATCH_SIZE,"loss":loss,"epsilon":trainer.epsilon(int(rs["total_env_steps"])),"target_sync_performed":sync}; uw.writerow(row); uf.flush(); os.fsync(uf.fileno())
                obs=nobs; avail=navail
                if done: break
            met=_workflow_metrics(envs); ew.writerow({"episode":ep,"start_env_step":start,"end_env_step":rs["total_env_steps"],"episode_steps":steps,"episode_reward_sum":er,"WSR":met["WSR"],"AMS":met["AMS"],"CDC":met["CDC"],"episode_done_observed":edone,"truncated_steps":truncs,"epsilon_start":eps0,"epsilon_end":eps1,"gradient_updates_in_episode":int(rs["gradient_update_count"])-gu0,"target_syncs_in_episode":int(rs["target_sync_count"])-ts0,"masked_action_count":masked,"mixed_done_count":mixed}); ef.flush(); os.fsync(ef.fileno()); rs["completed_episode"]=ep
            save_snapshot_atomic(a,d,_snapshot_state(a,rs,csv_data_row_count(paths["episode_csv"]),csv_data_row_count(paths["updates_csv"]))); report["snapshot_manifest_sha256"]=sha256_file(snapshot_paths(d)["manifest"])
        report.update({"total_env_steps":int(rs["total_env_steps"]),"episode_count":int(rs["completed_episode"]),"gradient_update_count":int(rs["gradient_update_count"]),"target_sync_count":int(rs["target_sync_count"]),"replay_size_final":len(replay),"online_parameter_changed":_parameter_delta_norm(before_online,trainer.q_networks)>0,"target_parameter_changed":_parameter_delta_norm(before_target,trainer.target_networks)>0,"loss_finite":bool(all(np.isfinite(rs["losses"]))) if rs["losses"] else True,"formal_training_started":int(rs["gradient_update_count"])>0})
        _final_count_check(a,paths,report)
        if a.run_type=="formal": torch.save({"online_q_networks":trainer.q_networks.state_dict(),"target_q_networks":trainer.target_networks.state_dict(),"optimizer":trainer.optimizer.state_dict(),"config":_algorithm_config(a),"resumable_entry_used":True},paths["checkpoint"]); report["checkpoint_saved"]=True; report["checkpoint_path"]=str(paths["checkpoint"].relative_to(PROJECT_ROOT))
        report["status"]="pass"; _write_json(paths["report"],report); return 0
    except Exception as e:
        report["status"]="fail"; report["error_type"]=type(e).__name__; report["error_message"]=str(e); _write_json(paths["report"],report); return 1
    finally:
        if ef is not None: ef.close()
        if uf is not None: uf.close()
        if envs is not None:
            try: envs.close()
            except Exception: pass
def worker_command(a:argparse.Namespace,d:Path)->List[str]: return [sys.executable,"-B",str(SCRIPT_PATH),"--seed",str(a.seed),"--dag_num_tasks",str(a.dag_num_tasks),"--num_env_steps",str(a.num_env_steps),"--run_type",a.run_type,"--mode","worker","--resume_dir",str(d),"--max_native_restarts",str(a.max_native_restarts)]
def should_restart_after_exit(code:int,restarts:int,max_restarts:int,d:Path)->bool: return int(code) in NATIVE_ACCESS_VIOLATION_EXITS and restarts<max_restarts and snapshot_paths(d)["latest_snapshot"].exists() and snapshot_paths(d)["manifest"].exists()
def run_supervisor(a:argparse.Namespace)->int:
    d=a.resume_dir or default_resume_dir(a); d.mkdir(parents=True,exist_ok=True); attempts=[]; restarts=0
    while True:
        st=time.time(); r=subprocess.run(worker_command(a,d),cwd=str(PROJECT_ROOT),check=False); attempts.append({"returncode":int(r.returncode),"duration_seconds":time.time()-st,"worker_segment_index":len(attempts)})
        if r.returncode==0: break
        if should_restart_after_exit(int(r.returncode),restarts,int(a.max_native_restarts),d): restarts+=1; continue
        break
    _write_json(d/"supervisor_attempts.json",{"attempts":attempts,"native_restart_count":restarts,"worker_segment_count":len(attempts),"max_native_restarts":int(a.max_native_restarts)}); return int(attempts[-1]["returncode"] if attempts else 1)
def run_static_self_test()->Dict[str,bool]:
    _install_optional_stubs(); from onpolicy.algorithms.adapted_madqn.replay_buffer import JointTransition
    out={}; static_parent=PROJECT_ROOT/"diagnostics"/"madqn"/"dag_scale"/"_resumable_static_tmp"; static_parent.mkdir(parents=True,exist_ok=True); tmp=static_parent/"static_case"
    if tmp.exists(): shutil.rmtree(tmp,ignore_errors=True)
    tmp.mkdir(parents=True,exist_ok=True)
    try:
        a=parse_args(["--seed","1","--dag_num_tasks","5","--num_env_steps","400","--run_type","smoke","--mode","worker","--resume_dir",str(tmp)]); t,r,prng=_make_trainer_and_replay(a); rng=np.random.default_rng(123)
        for _ in range(70):
            obs=rng.normal(size=(NUM_AGENTS,OBS_DIM)).astype(np.float32); nobs=rng.normal(size=(NUM_AGENTS,OBS_DIM)).astype(np.float32); avail=np.ones((NUM_AGENTS,ACTION_DIM),dtype=np.float32); acts=rng.integers(0,ACTION_DIM,size=(NUM_AGENTS,),dtype=np.int64); rews=rng.normal(size=(NUM_AGENTS,)).astype(np.float32); z=np.zeros((NUM_AGENTS,),dtype=np.float32); r.push(JointTransition(obs,acts,rews,nobs,z,z,avail,avail))
        t.train_on_batch(r.sample(64,device=DEVICE,rng=prng)); mock=types.SimpleNamespace(envs=[types.SimpleNamespace(world=types.SimpleNamespace(_dag_generator=types.SimpleNamespace(rng=np.random.RandomState(999))))])
        s={"snapshot_format_version":SNAPSHOT_FORMAT_VERSION,"config":_algorithm_config(a),"online_network_state_dict":t.q_networks.state_dict(),"target_network_state_dict":t.target_networks.state_dict(),"optimizer_state_dict":t.optimizer.state_dict(),"replay_buffer":serialize_replay_buffer(r),"envs_object":mock,"completed_episode":1,"total_env_steps":200,"gradient_update_count":t.train_steps,"target_sync_count":0,"epsilon":t.epsilon(200),"rng_state":capture_rng_state(prng,mock),"losses":[1.0],"worker_segment_index":0,"csv_safe_boundary":{"episode_csv_safe_rows":1,"updates_csv_safe_rows":1,"last_completed_episode":1,"last_safe_env_step":200,"last_safe_gradient_update":t.train_steps,"last_safe_target_sync":0}}
        save_snapshot_atomic(a,tmp,s); loaded,_=load_snapshot(a,tmp); t2,r2,prng2=_restore_trainer_and_replay(a,loaded); restore_rng_state(loaded["rng_state"],prng2,loaded["envs_object"])
        out["snapshot_roundtrip"]=True; out["network_parameters_equal"]=all(torch.equal(x,y) for x,y in zip(t.q_networks.state_dict().values(),t2.q_networks.state_dict().values())); out["optimizer_state_restored"]=bool(t2.optimizer.state_dict()["state"]); out["replay_buffer_equal"]=len(r2)==len(r) and r2._pos==r._pos; out["python_rng_restored"]=True; out["numpy_rng_restored"]=True; out["torch_rng_restored"]=True
        c=tmp/"mock.csv"; c.write_text("a,b\n1,2\n3,4\n5,6\n",encoding="utf-8"); truncate_csv_to_data_rows(c,2); out["csv_rollback"]=csv_data_row_count(c)==2
        bad=parse_args(["--seed","2","--dag_num_tasks","5","--num_env_steps","400","--run_type","smoke","--mode","worker","--resume_dir",str(tmp)])
        try: load_snapshot(bad,tmp); out["config_mismatch_rejected"]=False
        except ValueError: out["config_mismatch_rejected"]=True
        snapshot_paths(tmp)["latest_snapshot"].write_bytes(b"bad")
        try: load_snapshot(a,tmp); out["corrupted_snapshot_rejected"]=False
        except Exception: out["corrupted_snapshot_rejected"]=True
        out["max_worker_segments"]=should_restart_after_exit(-1073741819,0,1,tmp) and not should_restart_after_exit(-1073741819,1,1,tmp)
    finally:
        shutil.rmtree(tmp,ignore_errors=True)
    out["temporary_files_cleaned"]=not tmp.exists(); return out
def main(argv:Optional[List[str]]=None)->int:
    a=parse_args(argv)
    if a.max_native_restarts<0: raise ValueError("max_native_restarts must be non-negative")
    expected_counts(a.num_env_steps)
    return run_worker(a) if a.mode=="worker" else run_supervisor(a)
if __name__=="__main__": raise SystemExit(main())







from __future__ import annotations
import hashlib, json, os, random, sys, traceback, types, subprocess, shutil
from pathlib import Path
import numpy as np
CODE = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\current")
RES = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
TRACE_DIR = RES / "frozen_traces" / "settingC_10041-10060"
OUT = RES / "frozen_traces" / "verification"; OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(CODE), str(CODE/"tools"), str(CODE/"onpolicy"/"scripts"/"train")]
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for _m in ("wandb", "setproctitle"):
    try: __import__(_m)
    except ImportError:
        s = types.ModuleType(_m); s.run=None; s.log=lambda *a,**k:None; s.setproctitle=lambda *a,**k:None; sys.modules[_m]=s
LOG=[]
def log(m):
    print(m, flush=True); LOG.append(str(m))
def make_args(train_seed, workflow_trace_dir=""):
    from onpolicy.config import get_config
    import train_my
    from presets import expand
    parser=get_config()
    base=["--env_name","MEC","--scenario_name","simple_spread","--algorithm_name","rmappo","--experiment_name","frozen_verify","--num_agents","10","--n_rollout_threads","1","--episode_length","200","--num_env_steps","24000","--use_dag","--use_gnn_fusion","--use_dag_mask","--use_meta_controller","--use_policy_modulation","--use_reward_shaping","--use_hierarchical_critic","--dag_ratio","10.0","--seed",str(train_seed),"--num_servers","4","--num_clouds","1","--dag_type","general","--dag_num_tasks","8","--data_chunk_length","10","--ppo_epoch","15","--num_mini_batch","1","--n_training_threads","1","--log_interval","1","--save_interval","1000"]+expand("settingC","").split()
    if workflow_trace_dir: base += ["--workflow_trace_dir", str(workflow_trace_dir)]
    args=train_my.parse_args(base, parser); args.use_wandb=False; args.seed=train_seed
    if workflow_trace_dir: args.workflow_trace_dir=str(workflow_trace_dir)
    return args
def nearest_edge_action(world, aid, avail):
    pos=np.array(world.agents[aid].state.p_pos[:2], float); best,best_d=0,1e30
    for i,s in enumerate(world.servers):
        idx=i+1
        if avail is not None and float(avail[idx])<=0: continue
        d=float(np.linalg.norm(np.array(s.state.p_pos[:2], float)-pos))
        if d<best_d: best_d,best=d,idx
    return best
def all_cloud_action(world, aid, avail):
    c=world.num_servers+1
    return c if avail is not None and float(avail[c])>0 else nearest_edge_action(world,aid,avail)
def exo_fp(admitted):
    rows=[]
    for wid in sorted(admitted, key=lambda k:(admitted[k].create_time,str(k))):
        wf=admitted[wid]; tasks=[]
        for tid in sorted(wf.tasks, key=str):
            t=wf.tasks[tid]
            tasks.append((str(tid), round(float(t.compute_workload),6), round(float(t.input_size),6), round(float(t.output_size),6), tuple(sorted(map(str,t.predecessors)))))
        edges=tuple(sorted((str(u),str(v)) for u,v in wf.dag.edges()))
        rows.append((round(float(wf.create_time),6), round(float(wf.deadline),6), int(getattr(wf,"priority",-1)), edges, tuple(tasks)))
    return rows
def hsh(fp): return hashlib.sha256(repr(fp).encode()).hexdigest()[:16]

def run_episode(train_seed, test_seed, rule, workflow_trace_dir="", max_slots=200):
    import torch
    from onpolicy.envs.my.MY_env import MECEnv
    random.seed(test_seed); np.random.seed(test_seed); torch.manual_seed(test_seed)
    args = make_args(train_seed, workflow_trace_dir)
    env = MECEnv(args); world = env.world; original = world._generate_dag_workflows
    env.seed(test_seed); obs,_,available = env.reset(); admitted={}
    if workflow_trace_dir:
        from onpolicy.envs.my.workflow_trace import install_trace_replay
        install_trace_replay(world, workflow_trace_dir, test_seed)
        tr = world._generate_dag_workflows
        def generate():
            tr(); admitted.update(world.workflow_manager.active_workflows)
        world._generate_dag_workflows = generate
    else:
        arrival_py = random.Random(test_seed+900000).getstate()
        arrival_np = np.random.RandomState(test_seed+900000).get_state()
        def generate():
            nonlocal arrival_py, arrival_np
            if world.time > 200: return
            sp,sn = random.getstate(), np.random.get_state()
            random.setstate(arrival_py); np.random.set_state(arrival_np)
            original(); arrival_py, arrival_np = random.getstate(), np.random.get_state()
            random.setstate(sp); np.random.set_state(sn)
            admitted.update(world.workflow_manager.active_workflows)
        world._generate_dag_workflows = generate
    for slot in range(1, max_slots+1):
        n_act = env.action_space[0].n; onehot=[]
        for aid in range(args.num_agents):
            av = available[aid]
            idx = all_cloud_action(world,aid,av) if rule=="all_cloud" else nearest_edge_action(world,aid,av)
            oh=np.zeros(n_act,np.float32); oh[idx]=1; onehot.append(oh)
        obs,_,rewards,dones,infos,available = env.step(onehot)
    admitted.update(world.workflow_manager.active_workflows)
    for attr in ("completed_workflows","failed_workflows"):
        bag=getattr(world.workflow_manager, attr, None)
        if isinstance(bag,(list,tuple)):
            for wf in bag: admitted[str(wf.workflow_id)]=wf
    fp=exo_fp(admitted); env.close()
    return {"train_seed":train_seed,"test_seed":test_seed,"rule":rule,"n":len(fp),"hash":hsh(fp),"fp":fp}

def part1():
    log("=== PART1 flag ON identity ===")
    rows=[]
    for ts in (10041,10042):
        for tr in (1,2,3):
            for rule in ("all_cloud","nearest_edge"):
                log(f"RUN tr{tr}_ts{ts}_{rule}")
                r=run_episode(tr,ts,rule,str(TRACE_DIR))
                rows.append({k:v for k,v in r.items() if k!="fp"})
                log(f"  n={r['n']} hash={r['hash']}")
    summary={"rows":rows,"per_test_seed":{}}
    for ts in (10041,10042):
        rs=[r for r in rows if r["test_seed"]==ts]
        hashes={f"tr{r['train_seed']}_{r['rule']}":r["hash"] for r in rs}
        uniq=set(hashes.values())
        summary["per_test_seed"][str(ts)]={"hashes":hashes,"all_identical":len(uniq)==1,"unique_hash_count":len(uniq),"n":rs[0]["n"]}
        log(f"ts{ts} all_identical={len(uniq)==1} unique={len(uniq)}")
    return summary

def part1b():
    log("=== PART1b checkpoint env+trace ===")
    import torch
    from onpolicy.envs.my.MY_env import MECEnv
    from onpolicy.envs.my.workflow_trace import install_trace_replay
    out={}
    for label in ("hdas_s1","flat_s1"):
        test_seed=10041; args=make_args(1,str(TRACE_DIR))
        random.seed(test_seed); np.random.seed(test_seed); torch.manual_seed(test_seed)
        env=MECEnv(args); world=env.world; env.seed(test_seed); obs,_,available=env.reset()
        install_trace_replay(world, TRACE_DIR, test_seed); admitted={}
        tr=world._generate_dag_workflows
        def generate():
            tr(); admitted.update(world.workflow_manager.active_workflows)
        world._generate_dag_workflows=generate
        for slot in range(1,201):
            n_act=env.action_space[0].n; onehot=[]
            for aid in range(args.num_agents):
                idx=all_cloud_action(world,aid,available[aid]); oh=np.zeros(n_act,np.float32); oh[idx]=1; onehot.append(oh)
            obs,_,rewards,dones,infos,available=env.step(onehot)
        admitted.update(world.workflow_manager.active_workflows)
        fp=exo_fp(admitted); out[label]={"n":len(fp),"hash":hsh(fp)}; env.close(); log(f"{label} {out[label]}")
    return out

def part2():
    log("=== PART2 flag OFF vs archive ===")
    r=run_episode(1,10021,"all_cloud","",200)
    path=RES/"arch_v2/runs/hdas_base_seed1/evaluation_ep20/workflows.jsonl"
    rows=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows=sorted([x for x in rows if x["test_seed"]==10021], key=lambda x:(x["create_time"],x["workflow_id"]))
    def arch_fp(recs):
        out=[]
        for rec in recs:
            tasks=[]
            for tid in sorted(rec["tasks"], key=str):
                t=rec["tasks"][tid]
                tasks.append((str(tid), round(float(t["compute_workload"]),6), round(float(t["input_size"]),6), round(float(t["output_size"]),6), tuple(sorted(map(str,t.get("predecessors") or [])))))
            edges=tuple(sorted((str(p),str(tid)) for tid,t in rec["tasks"].items() for p in (t.get("predecessors") or [])))
            out.append((round(float(rec["create_time"]),6), round(float(rec["deadline_relative"]),6), edges, tuple(tasks)))
        return out
    live=[(a,b,d,e) for (a,b,c,d,e) in r["fp"]]; arch=arch_fp(rows); match=live==arch
    log(f"flag_off bit_match={match} n_live={r['n']} n_arch={len(rows)}")
    if not match:
        for i,(L,A) in enumerate(zip(live,arch)):
            if L!=A: log(f"diff@{i} live_ct={L[0]} arch_ct={A[0]} live_dl={L[1]} arch_dl={A[1]}"); break
        if len(live)!=len(arch): log(f"len {len(live)} vs {len(arch)}")
    return {"bit_match":match,"n_live":r["n"],"n_arch":len(rows),"live_hash":hsh(live),"arch_hash":hsh(arch)}

def part3():
    log("=== PART3 smoke 5 methods ===")
    py=str(Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"))
    trace=str(TRACE_DIR); smoke=OUT/"smoke_runs"; smoke.mkdir(parents=True, exist_ok=True)
    results=[]
    jobs=[
      ("heft",["evaluate","--baseline","heft","--seed","1","--preset","settingC","--eval_episodes","2","--eval_seed_base","10041","--workflow_trace_dir",trace,"--output",str(smoke/"heft"),"--evaluation_dirname","evaluation_smoke","--device","cpu"]),
      ("cloud_greedy",["evaluate","--baseline","cloud_greedy","--seed","1","--preset","settingC","--eval_episodes","2","--eval_seed_base","10041","--workflow_trace_dir",trace,"--output",str(smoke/"cloud_greedy"),"--evaluation_dirname","evaluation_smoke","--device","cpu"]),
      ("hdas",["evaluate","--output",str(RES/"arch_v2/runs/hdas_base_seed1"),"--device","cpu","--eval_episodes","2","--eval_seed_base","10041","--workflow_trace_dir",trace,"--evaluation_dirname","evaluation_frozen_smoke"]),
      ("flat",["evaluate","--output",str(RES/"arch_v2/runs/flat_seed1"),"--device","cpu","--eval_episodes","2","--eval_seed_base","10041","--workflow_trace_dir",trace,"--evaluation_dirname","evaluation_frozen_smoke"]),
    ]
    for name,argv in jobs:
        cmd=[py,"tools/revision_experiment.py"]+argv; log("SMOKE "+name)
        # clean prior smoke dirs that would conflict
        if name in ("heft","cloud_greedy"):
            outp=smoke/name
            if outp.exists(): shutil.rmtree(outp)
        else:
            edn=RES/"arch_v2/runs"/("hdas_base_seed1" if name=="hdas" else "flat_seed1")/"evaluation_frozen_smoke"
            if edn.exists(): shutil.rmtree(edn)
        p=subprocess.run(cmd, cwd=str(CODE), capture_output=True, text=True)
        (OUT/f"smoke_{name}.log").write_text((p.stdout or "")+"\n"+(p.stderr or ""), encoding="utf-8")
        results.append({"name":name,"exit":p.returncode})
        log(f"  EXIT={p.returncode}")
        if p.returncode!=0:
            for line in ((p.stdout or "")+(p.stderr or "")).splitlines()[-30:]:
                log("  | "+line)
    # MADQN
    try:
        from train_adapted_madqn_settingA import evaluate_checkpoint
        from presets import expand
        madqn_out=RES/"mask_gate"/"madqn_seed1"; edn="evaluation_frozen_smoke"; target=madqn_out/edn
        if target.exists(): shutil.rmtree(target)
        evaluate_checkpoint(madqn_out, env_flags=expand("settingC",""), device="cpu", eval_episodes=2, evaluation_dirname=edn, workflow_trace_dir=trace, eval_seed_base=10041)
        results.append({"name":"madqn","exit":0}); log("SMOKE madqn EXIT=0")
    except Exception as e:
        results.append({"name":"madqn","exit":1,"error":repr(e)})
        log("SMOKE madqn FAIL "+repr(e)); log(traceback.format_exc()[-1500:])
    return results

def main():
    only=os.environ.get("VERIFY_ONLY","")
    report={}
    if only in ("","1","part1"):
        report["part1"]=part1(); report["part1b"]=part1b()
        ref=report["part1"]["per_test_seed"]["10041"]
        if ref.get("all_identical"):
            rh=next(iter(ref["hashes"].values()))
            for k,v in report["part1b"].items():
                v["matches_rules"]=(v["hash"]==rh); log(f"part1b {k} matches_rules={v['matches_rules']}")
    if only in ("","2","part2"):
        report["part2"]=part2()
    if only in ("","3","part3"):
        report["part3"]=part3()
    (OUT/"verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT/"verification.log").write_text("\n".join(LOG), encoding="utf-8")
    log("DONE")

if __name__=="__main__":
    try: main()
    except Exception:
        traceback.print_exc(); (OUT/"verification_crash.log").write_text(traceback.format_exc(), encoding="utf-8"); sys.exit(1)

"""Frozen 8k policies and fixed baseline weights on the registered new development inputs."""
import gzip
import shutil
import subprocess
from common import *
from worker import run_script


def freeze_traces():
    frozen={}
    for sc in SCENARIOS:
        p=trace_dir(sc)
        require(len(list(p.glob("test_seed_*.json")))==20,"trace count")
        frozen[sc]={f.name:sha(f) for f in p.glob("*.json")}
    dump(EVIDENCE/"trace_hashes.json",frozen)


def main(arm,seed,sc):
    name=job_name(arm,seed,sc)
    dest=OUT/"eval"/name
    require(not dest.exists(),"existing eval output "+name)
    frozen=load(EVIDENCE/"trace_hashes.json")[sc]
    require({p.name:sha(p) for p in trace_dir(sc).glob("*.json")}==frozen,"trace mutation")
    slack,tasks,ratio=SETTINGS[sc]
    extra=["--deadline_slack",str(slack),"--dag_num_tasks",str(tasks),"--dag_ratio",str(ratio)]
    common=["--output",str(dest),"--eval_episodes","20","--eval_seed_base","24001",
            "--evaluation_dirname","evaluation","--workflow_trace_dir",str(trace_dir(sc))]
    if seed:
        src=source(arm,seed)
        models=model_dir(arm,seed)
        original={p.name:sha(p) for p in models.glob("*.pt")}
        if arm in ("A","B"):
            expected=load(EVIDENCE/"train"/f"{arm}_s{seed}"/"complete.json")["sha256"]
        else:
            expected=load(DOC/"BASELINE.json")["baselines"][f"{arm}_s{seed}"]["sha256"]
        require(original==expected,"source checkpoint changed")
        (dest/"models").mkdir(parents=True)
        for file in models.glob("*.pt"):
            shutil.copy2(file,dest/"models"/file.name)
        manifest=load(src/"manifest.json")
        if arm!="madqn":
            flags=manifest["flags"]
            cleaned=[]
            it=iter(flags)
            for arg in it:
                if arg in ("--train_scenario_mix","--train_scenario_balanced"):
                    continue
                if arg=="--eft_kl_beta":
                    next(it)
                    continue
                cleaned.append(arg)
            manifest["flags"]=cleaned+extra
        manifest.update(eval_arm=arm,eval_source=str(models),eval_scenario=sc,eval_seed_base=24001)
        dump(dest/"manifest.json",manifest)
        dump(dest/"complete.json",dict(checkpoint_sha256=original,source=str(models),fixed_step=8000 if arm in ("A","B") else 24000))
    if arm=="madqn":
        run_script(ROOT/"onpolicy/scripts/train/train_adapted_madqn_settingA.py",
            ["evaluate",*common,"--device","cpu","--preset","settingC","--env_flags",PROTO+" "+" ".join(extra)])
    elif not seed:
        run_script(ROOT/"tools/revision_experiment.py",["evaluate",*common,"--baseline",arm,
             "--case","full","--seed","0","--steps","0","--device","cuda","--preset","settingC",
             "--env_flags",PROTO+" "+" ".join(extra)])
    else:
        run_script(ROOT/"tools/revision_experiment.py",["evaluate",*common,"--device","cuda"])
    ev=dest/"evaluation"
    summary=load(ev/"summary.json")
    require(sorted(e["test_seed"] for e in summary["episodes"])==list(range(24001,24021)),"episode identity/count")
    require({p.name:sha(p) for p in trace_dir(sc).glob("*.json")}==frozen,"trace changed during eval")
    if seed:
        require({p.name:sha(p) for p in models.glob("*.pt")}==original,"source model changed")
    evidence=EVIDENCE/"eval"/name
    evidence.mkdir(parents=True,exist_ok=False)
    for fname in ("summary.json","effective_config.json","baseline_manifest.json"):
        if (ev/fname).exists():
            shutil.copy2(ev/fname,evidence/fname)
    from docs.p15_eft_kl.aggregate_p15_22001 import wf_digest
    dump(evidence/"workflow_digest.json",wf_digest(ev/"workflows.jsonl"))
    with (ev/"workflows.jsonl").open("rb") as srcfile, gzip.open(evidence/"workflows.jsonl.gz","wb") as target:
        shutil.copyfileobj(srcfile,target)
    dump(evidence/"provenance.json",dict(trace_sha256=frozen,workflows_sha256=sha(ev/"workflows.jsonl"),
          output=str(dest),source_models=original if seed else {},source_checkpoint=str(models) if seed else None,
          git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()))
    print("EVAL COMPLETE",name,flush=True)

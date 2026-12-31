"""Preserve and audit the interrupted P16 run using existing files only."""
from collections import Counter
from datetime import datetime, timezone
import json
import shutil
from common import *


def read_complete_lines(path):
    raw=path.read_bytes()
    lines=raw.splitlines(keepends=True)
    complete=[json.loads(line) for line in lines if line.endswith(b"\n")]
    return complete, bool(lines and not lines[-1].endswith(b"\n"))


def main():
    destination=EVIDENCE/"interruption.json"
    require(not destination.exists(),"interruption already sealed")
    status=load(EVIDENCE/"status.json")
    acceptance=load(EVIDENCE/"accept/result.json")
    observed={}
    for arm in ("A","B"):
        for seed in SEEDS:
            folder=EVIDENCE/"train"/f"{arm}_s{seed}"
            run=source(arm,seed)
            if not run.exists():
                observed[f"{arm}_s{seed}"]=dict(started=False)
                continue
            production=folder/"production"
            production.mkdir(exist_ok=False)
            files=("manifest.json","training.jsonl","complete.json","c0_r1_train_summary.json")
            for filename in files:
                p=run/filename
                if p.exists():
                    shutil.copy2(p,production/filename)
            rows,partial=read_complete_lines(folder/"slots.jsonl")
            training,partial_training=read_complete_lines(run/"training.jsonl")
            ids=[r["slot"] for r in rows]
            require(ids==list(range(1,len(rows)+1)),"slot gaps or duplicates")
            episodes={}
            for r in rows:
                ep=episodes.setdefault(r["episode"],dict(scenario=r["scenario"],slots=0,
                    first_placements=0,complete=False))
                require(ep["scenario"]==r["scenario"],"scenario changed within episode")
                ep["slots"]+=1
                ep["first_placements"]+=r["first_placements"]
                ep["complete"]|=r["done"]
            counts={sc:dict(started=0,completed=0,slots=0,first_placements=0) for sc in SCENARIOS}
            for ep in episodes.values():
                x=counts[ep["scenario"]]
                x["started"]+=1
                x["completed"]+=int(ep["complete"])
                x["slots"]+=ep["slots"]
                x["first_placements"]+=ep["first_placements"]
            complete_blocks=[]
            for start in range(1,max(episodes)+1,4):
                block=[episodes.get(i) for i in range(start,start+4)]
                if all(x and x["complete"] for x in block):
                    labels=[x["scenario"] for x in block]
                    if arm=="B":
                        require(sorted(labels)==sorted(SCENARIOS),"complete block mismatch")
                    complete_blocks.append(dict(first_episode=start,scenarios=labels))
            checkpoints={}
            for snap in sorted((run/"models").glob("checkpoint_slots_*")):
                checkpoints[snap.name]={p.name:sha(p) for p in sorted(snap.glob("*.pt"))}
            init=load(folder/"initial.json")
            require(init==acceptance["initial_states"][str(seed)][0],"initialization mismatch")
            last=training[-1] if training else {}
            observed[f"{arm}_s{seed}"]=dict(started=True,production_complete=(run/"complete.json").exists(),
                fixed_8k_checkpoint=(run/"models/checkpoint_slots_8000").is_dir(),
                slots=len(rows),slot_tail_partial=partial,training_tail_partial=partial_training,
                completed_ppo_chunks=len(training),last_trained_slots=last.get("steps",0),
                last_training_elapsed_seconds=last.get("elapsed_seconds"),
                complete_episodes=sum(x["complete"] for x in episodes.values()),
                episodes=episodes,scenarios=counts,complete_four_episode_blocks=complete_blocks,
                initialization_matches_acceptance=True,checkpoints=checkpoints,
                optimizer_and_rng_state_file=(run/"models/training_state.pt").exists(),
                source=str(run))
    result=dict(status="INCOMPLETE",reason="driver and training processes disappeared; exit cause unobserved",
                sealed_utc=datetime.now(timezone.utc).isoformat(),baseline=BASE_SHA,
                implementation_sha=status["git_commit"],acceptance_pass=acceptance["pass_gate"],
                acceptance_sampled_slots=acceptance["sampled_slots"],
                original_status_preserved=True,original_status_sha256=sha(EVIDENCE/"status.json"),
                original_status_last_write_utc=datetime.fromtimestamp(
                    (EVIDENCE/"status.json").stat().st_mtime,timezone.utc).isoformat(),
                last_observed_driver_elapsed_seconds=status["elapsed_seconds"],
                exact_exit_time_known=False,original_limits=status["limits"],
                completed_jobs=status["jobs"],training=observed,
                official_training_slots=sum(x.get("slots",0) for x in observed.values()),
                missing_fixed_8k=[name for name,r in observed.items() if not r.get("fixed_8k_checkpoint")],
                new_trace_directory_exists=(OUT/"traces").exists(),
                evaluation_directory_exists=(OUT/"eval").exists(),
                development_gate="NOT_ASSESSABLE",candidate_frozen=False,
                replay_24001_24020="RESERVED_UNGENERATED",
                no_trial_restarted=True)
    dump(destination,result)
    print(json.dumps({k:v for k,v in result.items() if k!="training"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

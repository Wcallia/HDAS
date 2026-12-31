"""Production training with read-only episode and first-placement accounting."""
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
import revision_experiment as revision
from common import *
from accept import flags,initial


def main(arm,seed):
    folder=EVIDENCE/"train"/f"{arm}_s{seed}"
    folder.mkdir(parents=True,exist_ok=False)
    f=flags(seed,arm=="B")
    prefix=revision.config_flags("full",seed,8000)
    require(f[:len(prefix)]==prefix,"training prefix differs")
    original_build=revision.build
    records=[]
    observer={}
    def build_observed(argv,run_dir,device):
        require(argv==f,"effective argv")
        args,r=original_build(argv,run_dir,device)
        init=initial(r)
        expected=load(EVIDENCE/"accept/result.json")["initial_states"][str(seed)][0]
        require(init==expected,"training init differs from frozen same-seed initialization")
        if arm=="B":
            require(init==load(EVIDENCE/"train"/f"A_s{seed}"/"initial.json"),"A/B init differs")
        dump(folder/"initial.json",init)
        config=vars(args).copy()
        if arm=="B":
            a=load(source("A",seed)/"manifest.json")["config"]
            diff={k:[a.get(k),v] for k,v in config.items() if a.get(k)!=v}
            require(diff=={"train_scenario_balanced":[False,True]},"A/B config difference "+str(diff))
            dump(folder/"config_difference.json",diff)
        env=r.envs.envs[0]
        w=env.world
        decode,step= w.update_agent_action_state,env.step
        first=[]
        def observed_decode(agent):
            bound=bool(w._current_agent_subtasks.get(agent.id))
            out=decode(agent)
            first.append(int(bound and agent._p1_placement_decision))
            return out
        def observed_step(actions):
            first.clear()
            ep=int(w._train_mix_episode_idx)
            label=w._train_scenario_mix_label
            result=step(actions)
            require(len(first)==10,"physical decision callbacks")
            row=dict(episode=ep,scenario=label,slot=len(records)+1,
                     first_placements=sum(first),done=bool(np.all(result[3])))
            records.append(row)
            with (folder/"slots.jsonl").open("a",encoding="utf-8") as handle:
                handle.write(__import__("json").dumps(row,separators=(",",":"))+"\n")
            return result
        w.update_agent_action_state,env.step=observed_decode,observed_step
        observer["runner"]=r
        return args,r
    revision.build=build_observed
    try:
        revision.train(SimpleNamespace(case="full",seed=seed,steps=8000,output=source(arm,seed),
                       device="cuda",env_flags=" ".join(f[len(prefix):])))
    finally:
        episodes={}
        for row in records:
            e=episodes.setdefault(row["episode"],dict(scenario=row["scenario"],slots=0,first_placements=0,complete=False))
            e["slots"]+=1
            e["first_placements"]+=row["first_placements"]
            e["complete"]|=row["done"]
        counts={sc:dict(started=0,completed=0,slots=0,first_placements=0) for sc in SCENARIOS}
        for e in episodes.values():
            c=counts[e["scenario"]]
            c["started"]+=1
            c["completed"]+=int(e["complete"])
            c["slots"]+=e["slots"]
            c["first_placements"]+=e["first_placements"]
        dump(folder/"exposure.json",dict(arm=arm,seed=seed,slots=len(records),episodes=episodes,scenarios=counts))
    require(len(records)==8000,"incomplete training slots")
    complete_ids=[i for i,e in episodes.items() if e["complete"]]
    blocks=[list(range(i,i+4)) for i in range(1,max(episodes)+1,4)
            if all(j in complete_ids for j in range(i,i+4))]
    if arm=="B":
        require(all(sorted(episodes[i]["scenario"] for i in block)==sorted(SCENARIOS) for block in blocks),
                "real completed four-episode block unbalanced")
    r=observer["runner"]
    snapshot=model_dir(arm,seed)
    require((snapshot/"slots.txt").read_text().strip()=="8000","wrong checkpoint")
    from docs.training_signal_pilot.probe import digest
    for aid,tr in enumerate(r.trainer):
        state=torch.load(snapshot/f"vnrom_agent{aid}.pt",weights_only=True,map_location="cpu")
        require(digest(state)==digest(tr.value_normalizer.state_dict()),"8k ValueNorm mismatch")
    dump(folder/"complete.json",dict(arm=arm,seed=seed,slots=8000,complete_four_episode_blocks=len(blocks),
         snapshot=str(snapshot),sha256={p.name:sha(p) for p in snapshot.glob("*.pt")},valuenorm_match=True))
    print("TRAIN COMPLETE",arm,seed,flush=True)

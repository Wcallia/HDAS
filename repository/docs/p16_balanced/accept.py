"""Pre-run acceptance. Fixed seeds, no optimizer steps or evaluation replays."""
import copy
import subprocess
from types import ModuleType,SimpleNamespace
import numpy as np
import torch
from common import *
from check_critic_consistency import build
from onpolicy.envs.my import train_scenario_mix as mix
from docs.training_signal_pilot.probe import digest,rng


def flags(seed,balanced):
    f = load(DATA/f"p15_eft_kl_20261113/runs_p15/seed{seed}/manifest.json")["flags"].copy()
    return f+(["--train_scenario_balanced"] if balanced else [])


def initial(r):
    return dict(actor=[digest(t.policy.actor.state_dict()) for t in r.trainer],
                critic=[digest(t.policy.critic.state_dict()) for t in r.trainer],
                value=[digest(t.value_normalizer.state_dict()) for t in r.trainer],
                optimizer=[digest((t.policy.actor_optimizer.state_dict(),t.policy.critic_optimizer.state_dict()))
                           for t in r.trainer],meta=digest(r.meta_controller.network.state_dict()),
                meta_optimizer=digest(r.meta_controller.optimizer.state_dict()),rng=digest(rng()))


def main():
    folder = EVIDENCE/"accept"
    folder.mkdir(parents=True,exist_ok=False)
    result = dict(pass_gate=False, sampled_slots=0, optimizer_steps=0, tests=[])
    try:
        old = ModuleType("p16_original_mix")
        code = subprocess.check_output(["git","show",BASE_SHA+":onpolicy/envs/my/train_scenario_mix.py"],cwd=ROOT)
        exec(compile(code,"original_mix","exec"),old.__dict__)
        for seed in SEEDS:
            for balanced in (False,True):
                args = SimpleNamespace(seed=seed,train_scenario_mix=True,train_scenario_balanced=balanced)
                world = SimpleNamespace(_dag_generator=SimpleNamespace(deadline_slack=10))
                legacy = copy.deepcopy(world)
                oldargs = copy.deepcopy(args)
                sequence = []
                global_before = digest(rng())
                for ep in range(401):
                    label = mix.apply_on_reset(world,args)
                    sequence.append(label)
                    if not balanced:
                        expected = old.apply_on_reset(legacy,oldargs)
                        require(label==expected and world._train_scenario_mix_log==legacy._train_scenario_mix_log,
                                "off switch differs from legacy sequence")
                require(digest(rng())==global_before,"scenario sampler changed external RNG")
                blocks = [sequence[i:i+4] for i in range(1,401,4)]
                if balanced:
                    require(all(sorted(b)==sorted(mix.MIX_LABELS) for b in blocks),"unbalanced block")
                result["tests"].append(dict(seed=seed,balanced=balanced,resets=401,
                     complete_training_blocks=len(blocks),rng_unchanged=True,sequence=sequence))
        initial_states = {}
        for seed in SEEDS:
            pair = []
            for balanced in (False,True):
                args,r = build(flags(seed,balanced),run_dir=OUT/"accept_objects"/f"{seed}_{balanced}",device="cuda")
                pair.append(initial(r))
                r.envs.close()
                r.writter.close()
                del r
            require(pair[0]==pair[1],"A/B initialization mismatch seed "+str(seed))
            initial_states[seed]=pair
        result["initial_states"]=initial_states
        # Compare the real env's reset and 16 fixed-action steps with old vs new-off sampler.
        histories=[]
        for label,fn in (("legacy",old.apply_on_reset),("off",mix.apply_on_reset)):
            saved = mix.apply_on_reset
            mix.apply_on_reset = fn
            try:
                args,r=build(flags(1,False),run_dir=OUT/"accept_objects"/label,device="cuda")
                before=initial(r)
                sequence=[r.envs.reset()]
                action=np.zeros((1,10,6),dtype=np.float32)
                action[:,:,0]=1
                for _ in range(16):
                    sequence.append(r.envs.step(action))
                    result["sampled_slots"]+=1
                # infos can contain dictionaries; compare arrays/rewards/dones and RNG directly.
                payload=[(s[0],s[1],s[2]) if len(s)==3 else (s[0],s[1],s[2],s[3],s[5]) for s in sequence]
                histories.append(dict(initial=before,trajectory=digest(payload),rng=digest(rng()),
                                      scenario=r.envs.envs[0].world._train_scenario_mix_label))
                r.envs.close()
                r.writter.close()
            finally:
                mix.apply_on_reset=saved
        require(histories[0]==histories[1],"legacy/off real-env mismatch")
        result["legacy_off"]=histories
        result["pass_gate"]=True
    finally:
        dump(folder/"result.json",result)
    print("ACCEPT PASS",flush=True)


if __name__=="__main__":
    main()

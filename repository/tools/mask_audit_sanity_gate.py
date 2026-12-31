"""Quick sanity: legacy hard mask vs --dag_mask_deadline_gate on one eval seed."""
import json, os, sys, random
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from presets import PRESETS
from check_critic_consistency import build
from revision_experiment import config_flags, _heft_action, baseline_action
from mask_audit_settingC import _base_and_masked, OUT

def run(gate: bool, seed=10001, slots=200):
    flags = config_flags("flat_with_mask", seed=1, steps=200) + PRESETS["settingC"].split()
    if gate:
        flags = flags + ["--dag_mask_deadline_gate"]
    args, runner = build(flags, run_dir=OUT / f"_sanity_gate{int(gate)}", device="cpu")
    from onpolicy.envs.my.MY_env import MECEnv
    env = MECEnv(args)
    world = env.world
    assert world._use_dag_mask is True
    assert bool(world._dag_mask_deadline_gate) is gate, (world._dag_mask_deadline_gate, gate)
    env.seed(seed); random.seed(seed); np.random.seed(seed)
    obs, _, _ = env.reset()
    n_act = len(world.servers) + len(world.clouds) + 1
    extra_blocks = heft_blocked = decisions = 0
    rng = np.random.RandomState(seed)
    for slot in range(1, slots + 1):
        base_list, masked_list = _base_and_masked(world)
        chosen, onehot = [], []
        for aid, agent in enumerate(world.agents):
            base = np.asarray(base_list[aid]); masked = np.asarray(masked_list[aid])
            agent.avail_action = masked.copy()
            st, wf = world._current_agent_subtasks.get(agent.id, (None, None))
            if st is not None:
                decisions += 1
                extra_blocks += int(((base == 1) & (masked == 0)).sum())
                agent.avail_action = base.copy()
                ha = int(_heft_action(world, agent, base, n_act))
                agent.avail_action = masked.copy()
                if masked[ha] == 0:
                    heft_blocked += 1
            idx = baseline_action("heft", world, aid, obs[aid], masked, rng)
            chosen.append(idx); onehot.append(np.eye(n_act)[idx])
        obs, _, _, _, _, _ = env.step(onehot)
    runner.envs.close()
    return dict(gate=gate, decisions=decisions, extra_blocks=extra_blocks,
                heft_blocked=heft_blocked,
                frac_heft_blocked=heft_blocked / max(decisions, 1),
                extra_per_decision=extra_blocks / max(decisions, 1))

rows = [run(False), run(True)]
print(json.dumps(rows, indent=2))
out = OUT / "sanity_deadline_gate.json"
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
(Path("data/revision_runs_20261024/mask_audit") / "sanity_deadline_gate.json").write_text(
    json.dumps(rows, indent=2), encoding="utf-8")
print("WROTE", out)

"""Diagnostic: I_comp flagged fraction per comp_threshold_mode on setting-A states (random admissible actions)."""
import json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_critic_consistency import build
from onpolicy.envs.my.MY_env import MECEnv
from onpolicy.utils.actor_context import compute_intensive
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
OUT = R / 'fix_comp_threshold'; OUT.mkdir(parents=True, exist_ok=True)
flags = json.loads((R/'settingA_official'/'full_seed1'/'manifest.json').read_text(encoding='utf-8'))['flags']
args, _ = build(flags, run_dir=OUT/'tmp_rate', device='cpu')
POL = sys.argv[1] if len(sys.argv) > 1 else 'random'
res = {}
for ts in (10001, 10002, 10003):
    random.seed(ts); np.random.seed(ts); env = MECEnv(args); w = env.world; env.seed(ts); env.reset()
    rng = np.random.RandomState(ts); fl = {m: [] for m in ('legacy', 'median', 'relative_eft')}; ratios = []; per_slot = []
    for slot in range(200):
        cnt = 0; tot = 0
        for a in w.agents:
            t, wf = w._current_agent_subtasks.get(a.id, (None, None))
            if t is None: continue
            for m in fl:
                setattr(args, 'comp_threshold_mode', m); fl[m].append(compute_intensive(w, a, t, wf, args))
            tl = w._projected_completion_time(a, 0); tc = w._projected_completion_time(a, len(w.servers)+1)
            if np.isfinite(tl) and np.isfinite(tc) and tc > 0: ratios.append(tl/tc)
            tot += 1; cnt += fl['relative_eft'][-1]
        if tot: per_slot.append(cnt/tot)
        acts = []
        for a in w.agents:
            idx = np.flatnonzero(np.asarray(a.avail_action) == 1); acts.append(np.eye(6)[0 if POL == 'local' else (rng.choice(idx) if len(idx) else 0)])
        env.step(acts)
    setattr(args, 'comp_threshold_mode', 'legacy')
    res[ts] = dict({m: float(np.mean(v)) for m, v in fl.items()}, n=len(fl['legacy']),
                   ratio_q=[float(x) for x in np.quantile(ratios, [.1, .25, .5, .75, .9])] if ratios else None,
                   per_slot_rel_std=float(np.std(per_slot)) if per_slot else None)
    print(ts, json.dumps(res[ts]), flush=True)
(OUT/f'comp_flag_rate_{POL}.json').write_text(json.dumps(res, indent=2), encoding='utf-8')


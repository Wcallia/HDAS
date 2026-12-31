"""Diagnostic: why edge-dispatched tasks fail in setting A (failure reasons, tolerance vs elapsed)."""
import sys, json, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_critic_consistency import build
from onpolicy.envs.my.MY_env import MECEnv
R = Path(r'E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024')
EXTRA = sys.argv[2:] ; TAG = sys.argv[1] if len(sys.argv) > 1 else 'legacy'
OUT = R / ('eft_prior/edge_failure' if TAG == 'legacy' and not EXTRA else f'fix_edge_queue/edge_failure_{TAG}'); OUT.mkdir(parents=True, exist_ok=True)
flags = json.loads((R/'settingA_official'/'full_seed1'/'manifest.json').read_text(encoding='utf-8'))['flags'] + EXTRA
args, _ = build(flags, run_dir=OUT/'tmp', device='cpu')
res = {}
for pol in ('nearest_edge', 'random_edge', 'local'):
    qlen = []; qwait = []; agg = collections.Counter(); tol = []; el_add = []; comp = 0; fail = 0
    for ts in (10001, 10002, 10003):
        random.seed(ts); np.random.seed(ts); env = MECEnv(args); w = env.world; env.seed(ts); env.reset(); rng = np.random.RandomState(ts)
        for slot in range(200):
            acts = []
            for a in w.agents:
                if pol == 'local': i = 0
                elif pol == 'random_edge': i = 1 + rng.randint(len(w.servers))
                else:
                    p = np.asarray(a.state.p_pos[:2]); i = 1 + int(np.argmin([np.linalg.norm(np.asarray(s.state.p_pos[:2]) - p) for s in w.servers]))
                acts.append(np.eye(6)[i])
            env.step(acts)
            qlen.extend(sum(len(q) for q in s_.priority_server.priority_queues.values()) for s_ in w.servers); qwait.extend(w._edge_queue_wait_time(s_) for s_ in w.servers)
        for s in w.servers:
            ps = s.priority_server; comp += len(ps.completed_tasks); fail += len(ps.failed_tasks)
            for t in ps.failed_tasks:
                r = str(getattr(t, 'failure_reason', ''))
                key = 'timeout_at_admission' if 'ʱ�ѳ�ʱ' in r or '时已超时' in r else ('timeout_in_queue' if ('超时' in r or 'ʱ' in r) else r[:40])
                agg[key] += 1; tol.append(float(getattr(t, 'max_tolerance_delay', np.nan)))
                el_add.append(float(getattr(t, 'failure_slot', ps.current_slot) - t.creation_slot) if getattr(t, 'failure_slot', None) is not None else np.nan)
    tol = np.array(tol); el = np.array(el_add)
    res[pol] = dict(edge_completed=comp, edge_failed=fail, fail_rate=fail / max(comp + fail, 1), reasons=dict(agg),
                    tolerance_slots_q=[float(x) for x in np.nanquantile(tol, [.1, .5, .9])] if len(tol) else None,
                    elapsed_at_fail_q=[float(x) for x in np.nanquantile(el, [.1, .5, .9])] if np.isfinite(el).any() else None,
                    slot_time=float(w.servers[0].priority_server.slot_time), queue_len_mean=float(np.mean(qlen)) if qlen else 0.0, queue_len_max=float(np.max(qlen)) if qlen else 0.0, est_wait_mean_s=float(np.mean(qwait)) if qwait else 0.0, est_wait_nonzero_frac=float(np.mean(np.asarray(qwait) > 0)) if qwait else 0.0)
    print(pol, json.dumps(res[pol], ensure_ascii=False), flush=True)
(OUT/'edge_failure.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')


"""Audit DAG hard action mask under --preset settingC (step 1: measure, do not redesign).

Runs short HEFT rollouts on eval seeds 10001-10005, comparing base (comm-range)
masks vs DAG-refined masks. Writes JSON + Markdown under data/revision_runs_20261024/mask_audit/.
"""
from __future__ import annotations
import json, os, sys, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from presets import PRESETS
from check_critic_consistency import build
from revision_experiment import config_flags, _heft_action, baseline_action

OUT = (ROOT / ".." / ".." / "data" / "revision_runs_20261024" / "mask_audit").resolve()
OUT.mkdir(parents=True, exist_ok=True)
# Mirror under code/current/data for the path named in the brief
MIRROR = ROOT / "data" / "revision_runs_20261024" / "mask_audit"
MIRROR.mkdir(parents=True, exist_ok=True)

ACTION_NAMES = ["local", "edge1", "edge2", "edge3", "edge4", "cloud"]
SEEDS = [10001, 10002, 10003, 10004, 10005]
SLOTS = 400  # short: arrivals stop conceptually after 200; drain a bit more


def _base_and_masked(world):
    """Return (base_masks, masked_masks) lists of np arrays per agent."""
    prev = world._use_dag_mask
    world._use_dag_mask = False
    world.update_conn_state()
    base = [a.avail_action.copy() for a in world.agents]
    world._use_dag_mask = True
    world.update_conn_state()
    masked = [a.avail_action.copy() for a in world.agents]
    world._use_dag_mask = prev
    world.update_conn_state()
    return base, masked


def _rule_hits(subtask, workflow, server_loads, num_servers, num_clouds, load_threshold=0.8):
    """Which DAG-mask rules would fire for this subtask (independent of base)."""
    hits = {"overload_edge": [], "block_cloud": False, "critical": False}
    if subtask is None or workflow is None:
        return hits
    hits["critical"] = bool(getattr(subtask, "is_critical", False))
    if subtask.is_critical and server_loads is not None:
        for si in range(num_servers):
            if server_loads[si] > load_threshold:
                hits["overload_edge"].append(si + 1)
    if subtask.is_critical and workflow.deadline > 0:
        progress = workflow.get_progress()
        if progress > 0.5:
            remaining = sum(1 for t in workflow.tasks.values() if not t.is_done)
            if remaining <= 2 and subtask.is_critical:
                hits["block_cloud"] = True
    return hits


def _server_loads(world):
    loads = []
    for s in world.servers:
        total_q = sum(len(q) for q in s.priority_server.priority_queues.values())
        loads.append(min(total_q / 20.0, 1.0))
    return loads


def _preds_done(subtask, workflow):
    if subtask is None or workflow is None:
        return True, []
    bad = []
    for pid in subtask.predecessors:
        pred = workflow.tasks.get(pid)
        if pred is None or pred.status != "finished":
            bad.append((pid, None if pred is None else pred.status))
    return len(bad) == 0, bad


def audit_seed(args_flags, seed, slots=SLOTS):
    args, runner = build(args_flags, run_dir=OUT / f"_tmp_build_seed{seed}", device="cpu")
    from onpolicy.envs.my.MY_env import MECEnv
    env = MECEnv(args)
    world = env.world
    assert world._use_dag and world._use_dag_mask
    env.seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    obs, _, available = env.reset()
    n_act = len(world.servers) + len(world.clouds) + 1
    names = ACTION_NAMES[:n_act]

    stats = {
        "seed": seed,
        "decision_steps": 0,  # agent-steps with an assigned DAG subtask
        "mask_applied_steps": 0,  # DAG mask changed at least one bit vs base
        "action_masked_frac": {n: 0 for n in names},  # count of times action==0 under DAG mask
        "action_base_frac": {n: 0 for n in names},
        "dag_extra_block_count": {n: 0 for n in names},  # base=1, dag=0
        "heft_over_base_blocked_by_dag": 0,
        "heft_over_base_total": 0,
        "heft_choice_name": Counter(),
        "heft_blocked_choice_name": Counter(),
        "masked_but_feasible_deadline": 0,  # dag-blocked action with EFT <= deadline
        "masked_infeasible": 0,
        "masked_action_checks": 0,
        "only_one_action_left": 0,
        "only_local_left": 0,
        "n_available_hist": Counter(),
        "critical_steps": 0,
        "overload_rule_steps": 0,
        "block_cloud_rule_steps": 0,
        "stale_pred_not_done": 0,
        "stale_examples": [],
        "index_mismatch": 0,
        "index_examples": [],
        "subtask_status": Counter(),
        "server_load_when_critical": [],
    }
    policy_rng = np.random.RandomState(seed)
    actions_log_sample = []

    for slot in range(1, slots + 1):
        base_list, masked_list = _base_and_masked(world)
        loads = _server_loads(world)
        chosen, onehot = [], []

        for aid, agent in enumerate(world.agents):
            base = np.asarray(base_list[aid])
            masked = np.asarray(masked_list[aid])
            # Keep env's official avail in sync with masked for the step
            agent.avail_action = masked.copy()

            st, wf = world._current_agent_subtasks.get(agent.id, (None, None))
            if st is not None and wf is not None:
                stats["decision_steps"] += 1
                stats["subtask_status"][st.status] += 1
                if (base != masked).any():
                    stats["mask_applied_steps"] += 1

                for i, n in enumerate(names):
                    if masked[i] == 0:
                        stats["action_masked_frac"][n] += 1
                    if base[i] == 0:
                        stats["action_base_frac"][n] += 1
                    if base[i] == 1 and masked[i] == 0:
                        stats["dag_extra_block_count"][n] += 1

                n_avail = int(masked.sum())
                stats["n_available_hist"][n_avail] += 1
                if n_avail == 1:
                    stats["only_one_action_left"] += 1
                    if masked[0] == 1:
                        stats["only_local_left"] += 1

                hits = _rule_hits(st, wf, loads, len(world.servers), len(world.clouds))
                if hits["critical"]:
                    stats["critical_steps"] += 1
                    stats["server_load_when_critical"].append(list(loads))
                if hits["overload_edge"]:
                    stats["overload_rule_steps"] += 1
                if hits["block_cloud"]:
                    stats["block_cloud_rule_steps"] += 1

                preds_ok, bad = _preds_done(st, wf)
                # Ready/running subtasks should have finished preds; 'running' is assigned from ready
                if st.status in ("ready", "running") and not preds_ok:
                    stats["stale_pred_not_done"] += 1
                    if len(stats["stale_examples"]) < 8:
                        stats["stale_examples"].append(
                            {"slot": slot, "aid": aid, "tid": st.task_id, "status": st.status, "bad": bad}
                        )

                # Indexing: every reachable edge id in server_list should map to avail index
                for sid in agent.server_list:
                    if not (1 <= sid <= len(world.servers)):
                        stats["index_mismatch"] += 1
                        if len(stats["index_examples"]) < 5:
                            stats["index_examples"].append({"aid": aid, "sid": sid, "n_servers": len(world.servers)})

                # HEFT over base mask (what HEFT would want without DAG mask)
                agent.avail_action = base.copy()
                heft_a = int(_heft_action(world, agent, base, n_act))
                agent.avail_action = masked.copy()
                stats["heft_over_base_total"] += 1
                stats["heft_choice_name"][names[heft_a]] += 1
                if masked[heft_a] == 0:
                    stats["heft_over_base_blocked_by_dag"] += 1
                    stats["heft_blocked_choice_name"][names[heft_a]] += 1

                # Feasibility of DAG-extra-blocked actions
                deadline = world._action_deadline(agent)
                for i in range(n_act):
                    if base[i] == 1 and masked[i] == 0:
                        stats["masked_action_checks"] += 1
                        eft = world._projected_completion_time(agent, i)
                        if np.isfinite(eft) and eft <= deadline:
                            stats["masked_but_feasible_deadline"] += 1
                        else:
                            stats["masked_infeasible"] += 1

            # Act with HEFT on the *masked* avail (realistic deployment)
            index = baseline_action("heft", world, aid, obs[aid], masked, policy_rng)
            chosen.append(index)
            onehot.append(np.eye(n_act)[index])

        if slot <= 3:
            actions_log_sample.append({"slot": slot, "chosen": chosen})

        obs, _, rewards, dones, infos, available = env.step(onehot)

    runner.envs.close()
    env.close() if hasattr(env, "close") else None

    # Normalize counters
    stats["heft_choice_name"] = dict(stats["heft_choice_name"])
    stats["heft_blocked_choice_name"] = dict(stats["heft_blocked_choice_name"])
    stats["n_available_hist"] = {str(k): v for k, v in stats["n_available_hist"].items()}
    stats["subtask_status"] = dict(stats["subtask_status"])
    ds = max(stats["decision_steps"], 1)
    stats["frac_action_masked"] = {k: v / ds for k, v in stats["action_masked_frac"].items()}
    stats["frac_dag_extra_block"] = {k: v / ds for k, v in stats["dag_extra_block_count"].items()}
    stats["frac_mask_changes_any"] = stats["mask_applied_steps"] / ds
    stats["frac_heft_blocked"] = stats["heft_over_base_blocked_by_dag"] / max(stats["heft_over_base_total"], 1)
    stats["frac_masked_feasible"] = (
        stats["masked_but_feasible_deadline"] / max(stats["masked_action_checks"], 1)
    )
    stats["frac_critical"] = stats["critical_steps"] / ds
    stats["frac_only_one"] = stats["only_one_action_left"] / ds
    stats["mean_load_when_critical"] = (
        float(np.mean(stats["server_load_when_critical"])) if stats["server_load_when_critical"] else None
    )
    stats.pop("server_load_when_critical", None)
    stats["actions_log_sample"] = actions_log_sample
    return stats


def main():
    flags = config_flags("flat_with_mask", seed=1, steps=200) + PRESETS["settingC"].split()
    # Keep episode short for build; env uses args.episode_length only for training runner
    print("FLAGS", flags, flush=True)
    all_stats = []
    for seed in SEEDS:
        print(f"AUDITING seed {seed} ...", flush=True)
        s = audit_seed(flags, seed, slots=SLOTS)
        all_stats.append(s)
        print(
            f"  decisions={s['decision_steps']} mask_change={s['frac_mask_changes_any']:.3f} "
            f"heft_blocked={s['frac_heft_blocked']:.3f} masked_feasible={s['frac_masked_feasible']:.3f} "
            f"only_one={s['frac_only_one']:.3f} critical={s['frac_critical']:.3f}",
            flush=True,
        )

    # Aggregate
    def mean_key(key):
        vals = [s[key] for s in all_stats if s.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def mean_dict(key):
        keys = sorted({k for s in all_stats for k in s[key]})
        return {k: float(np.mean([s[key].get(k, 0) for s in all_stats])) for k in keys}

    agg = {
        "seeds": SEEDS,
        "slots_per_seed": SLOTS,
        "case": "flat_with_mask + settingC",
        "policy": "HEFT (acts on masked avail; HEFT preference measured on base avail)",
        "mean_decision_steps": mean_key("decision_steps"),
        "mean_frac_mask_changes_any": mean_key("frac_mask_changes_any"),
        "mean_frac_heft_blocked": mean_key("frac_heft_blocked"),
        "mean_frac_masked_feasible": mean_key("frac_masked_feasible"),
        "mean_frac_only_one": mean_key("frac_only_one"),
        "mean_frac_critical": mean_key("frac_critical"),
        "mean_frac_dag_extra_block": mean_dict("frac_dag_extra_block"),
        "mean_frac_action_masked": mean_dict("frac_action_masked"),
        "total_overload_rule_steps": sum(s["overload_rule_steps"] for s in all_stats),
        "total_block_cloud_rule_steps": sum(s["block_cloud_rule_steps"] for s in all_stats),
        "total_stale_pred": sum(s["stale_pred_not_done"] for s in all_stats),
        "total_index_mismatch": sum(s["index_mismatch"] for s in all_stats),
        "total_heft_blocked_choice": dict(
            sum((Counter(s["heft_blocked_choice_name"]) for s in all_stats), Counter())
        ),
        "total_heft_choice": dict(sum((Counter(s["heft_choice_name"]) for s in all_stats), Counter())),
        "per_seed": all_stats,
        "code_refs": {
            "compute_dag_mask": "onpolicy/envs/my/dag_mask.py:11-76",
            "apply": "onpolicy/envs/my/core.py:1228-1247 (_apply_dag_mask)",
            "call_site": "onpolicy/envs/my/core.py:1149-1153 (update_conn_state)",
            "rules": [
                "critical + edge load>0.8 (queue_len/20) -> mask that edge",
                "critical + progress>0.5 + remaining<=2 -> mask all clouds",
                "if mask all-zero -> force local",
                "after DAG mask, core always re-enables local (core.py:1152-1153)",
            ],
        },
    }

    (OUT / "mask_audit.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")
    (MIRROR / "mask_audit.json").write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding="utf-8")

    md = []
    md.append("# DAG hard-mask audit (setting C, step 1)")
    md.append("")
    md.append(f"- Case: `{agg['case']}`, policy: {agg['policy']}")
    md.append(f"- Eval seeds: {SEEDS}, slots/seed: {SLOTS}")
    md.append(f"- Mean decision steps (agent-steps with DAG subtask): {agg['mean_decision_steps']:.1f}")
    md.append(f"- Fraction of those where DAG mask changes anything vs base: **{agg['mean_frac_mask_changes_any']:.3f}**")
    md.append(f"- Fraction where HEFT-over-base choice is DAG-blocked: **{agg['mean_frac_heft_blocked']:.3f}**")
    md.append(f"- Among DAG-extra-blocked actions, fraction still feasible (EFT<=deadline): **{agg['mean_frac_masked_feasible']:.3f}**")
    md.append(f"- Fraction with only one action left: **{agg['mean_frac_only_one']:.3f}**")
    md.append(f"- Fraction on critical-path subtasks: **{agg['mean_frac_critical']:.3f}**")
    md.append(f"- Overload-rule steps (sum): {agg['total_overload_rule_steps']}; cloud-block-rule steps (sum): {agg['total_block_cloud_rule_steps']}")
    md.append(f"- Stale pred-not-done: {agg['total_stale_pred']}; index mismatches: {agg['total_index_mismatch']}")
    md.append("")
    md.append("## DAG-extra block rate by action (mean frac of decision steps)")
    md.append("| action | frac base=1 & dag=0 |")
    md.append("|---|---|")
    for k, v in agg["mean_frac_dag_extra_block"].items():
        md.append(f"| {k} | {v:.4f} |")
    md.append("")
    md.append("## HEFT preference (over base) and blocked counts")
    md.append(f"- choices: `{agg['total_heft_choice']}`")
    md.append(f"- blocked: `{agg['total_heft_blocked_choice']}`")
    md.append("")
    md.append("## What the mask does (plain)")
    md.append("1. Starts from communication-range / fault base mask (local always on; reachable edges; cloud if uplink OK).")
    md.append("2. If agent has a DAG subtask that is **critical-path**:")
    md.append("   - zero any edge whose priority-queue length/20 > 0.8;")
    md.append("   - if workflow progress > 0.5 and ≤2 tasks not done: zero **all cloud** actions.")
    md.append("3. Non-critical subtasks: DAG mask is a no-op (base only). Atomic (no subtask): no DAG mask.")
    md.append("4. Locality / predecessor-placement preference is **computed then ignored** (dead code in dag_mask.py).")
    md.append("")
    md.append("See mask_audit.json for per-seed detail.")
    text = "\n".join(md) + "\n"
    (OUT / "RESULTS.md").write_text(text, encoding="utf-8")
    (MIRROR / "RESULTS.md").write_text(text, encoding="utf-8")
    print("WROTE", OUT / "mask_audit.json")
    print("WROTE", OUT / "RESULTS.md")


if __name__ == "__main__":
    main()

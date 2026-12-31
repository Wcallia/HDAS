# -*- coding: utf-8 -*-
"""Independent recompute of P14 20001-20020 WSR and prereg gates.

Does NOT import docs/p14_eft_kl/aggregate_p14_20001.py. Reads per-episode
raw official outputs (evaluation/summary.json episodes, plus success/admitted).
Does not write 21001-21020, does not change beta, checkpoints, or gates.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P14 = DATA / "p14_eft_kl_20261112"
EVAL_ROOT = P14 / "evals_8k_20001"
OUT = EVAL_ROOT / "independent_recompute"
DOCS = ROOT / "docs" / "p14_eft_kl"
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
P14_SEEDS = (1, 2, 3, 4)
FLAT_SEEDS = (1, 2, 3)
MADQN_SEEDS = (1, 2, 3)
TEST_SEEDS = list(range(20001, 20021))
PROTECT_PP = -2.0
PRESERVED_PARTIAL = EVAL_ROOT / "_preserved_pause" / "p14_s1_ratio20_killed_partial_20261112_190536"


def digest_obj(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def wf_digest(path):
    by = {}
    p = Path(path)
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = str(int(rec.get("test_seed") or 0))
        tasks = {
            str(tid): {
                "compute_workload": t.get("compute_workload"),
                "input_size": t.get("input_size"),
                "output_size": t.get("output_size"),
                "predecessors": t.get("predecessors"),
            }
            for tid, t in (rec.get("tasks") or {}).items()
        }
        payload = {
            "workflow_id": rec.get("workflow_id"),
            "create_time": rec.get("create_time"),
            "deadline_relative": rec.get("deadline_relative"),
            "deadline_absolute": rec.get("deadline_absolute"),
            "tasks": tasks,
            "edges": rec.get("edges"),
        }
        by.setdefault(ts, []).append(payload)
    out = {}
    for ts, rows in by.items():
        rows.sort(key=lambda r: (float(r.get("create_time") or 0), str(r.get("workflow_id"))))
        out[ts] = digest_obj(rows)
    return out


def wanted_names():
    names = []
    for sc in SCENARIOS:
        names.append("heft_%s" % sc)
        names.append("cloud_greedy_%s" % sc)
        for s in P14_SEEDS:
            names.append("p14_s%d_%s" % (s, sc))
        for s in FLAT_SEEDS:
            names.append("flat_s%d_%s" % (s, sc))
        for s in MADQN_SEEDS:
            names.append("madqn_s%d_%s" % (s, sc))
    return names


def load_arm(name):
    d = EVAL_ROOT / name
    summ_p = d / "evaluation" / "summary.json"
    rec = {
        "name": name,
        "dir": str(d),
        "has_summary": summ_p.is_file(),
        "n_action_files": 0,
        "episode_seeds_from_files": [],
        "error": None,
        "summary": None,
        "episodes": [],
        "wf": None,
        "exo": {},
        "action_distribution_pct": None,
        "WSR": None,
        "AMS": None,
        "CDC": None,
        "extra_summary_keys": {},
    }
    ev = d / "evaluation"
    if ev.is_dir():
        files = sorted(ev.glob("actions_seed*.jsonl"))
        rec["n_action_files"] = len(files)
        seeds = []
        for p in files:
            try:
                seeds.append(int(p.name.replace("actions_seed", "").replace(".jsonl", "")))
            except ValueError:
                pass
        rec["episode_seeds_from_files"] = seeds
    if not summ_p.is_file():
        rec["error"] = "missing_summary"
        return rec
    s = json.loads(summ_p.read_text(encoding="utf-8"))
    rec["summary"] = s
    rec["episodes"] = list(s.get("episodes") or [])
    rec["exo"] = {
        str(int(e.get("test_seed"))): e.get("exo_trail_sha256")
        for e in rec["episodes"] if e.get("test_seed") is not None
    }
    rec["wf"] = wf_digest(ev / "workflows.jsonl")
    rec["action_distribution_pct"] = s.get("action_distribution_pct")
    rec["WSR"] = s.get("WSR")
    rec["AMS"] = s.get("AMS")
    rec["CDC"] = s.get("CDC")
    keep = {}
    for k in ("cost", "Cost", "total_cost", "cloud_cost", "energy", "makespan",
              "admitted", "successful", "failed", "unfinished", "completed", "arrived"):
        if k in s:
            keep[k] = s[k]
    rec["extra_summary_keys"] = keep
    return rec


def wsr_frac(ep):
    return float(ep["WSR"]) / 100.0


def episode_audit(rec):
    eps = rec["episodes"]
    seeds = [int(e.get("test_seed")) for e in eps if e.get("test_seed") is not None]
    want = set(TEST_SEEDS)
    got = set(seeds)
    return {
        "n_episodes": len(eps),
        "n_unique_test_seeds": len(got),
        "n_duplicate_test_seeds": len(seeds) - len(got),
        "missing_test_seeds": sorted(want - got),
        "extra_test_seeds": sorted(got - want),
        "n_action_files": rec["n_action_files"],
        "action_file_dups": len(rec["episode_seeds_from_files"]) - len(set(rec["episode_seeds_from_files"])),
        "complete_20": (len(eps) == 20 and got == want and (len(seeds) - len(got) == 0)),
    }


def arm_scenario_stats(rec):
    fracs_a = [wsr_frac(e) for e in rec["episodes"]]
    fracs_b = []
    mismatches = []
    for e in rec["episodes"]:
        a = wsr_frac(e)
        adm = e.get("admitted")
        suc = e.get("success")
        if adm is None or suc is None:
            mismatches.append({"test_seed": e.get("test_seed"), "reason": "missing admitted/success"})
            continue
        b = float(suc) / float(adm) if float(adm) > 0 else float("nan")
        fracs_b.append(b)
        if abs(a - b) > 1e-12:
            mismatches.append({"test_seed": e.get("test_seed"), "A": a, "B": b})
    ams = [e.get("AMS") for e in rec["episodes"] if e.get("AMS") is not None]
    cdc = [e.get("CDC") for e in rec["episodes"] if e.get("CDC") is not None]
    cost_keys = []
    for e in rec["episodes"]:
        for k, v in e.items():
            if "cost" in str(k).lower() and k not in cost_keys:
                cost_keys.append(k)
    cost_means = {}
    for k in cost_keys:
        vals = [e.get(k) for e in rec["episodes"] if e.get(k) is not None]
        if vals and all(isinstance(v, (int, float)) for v in vals):
            cost_means[k] = mean(vals)
    return {
        "n": len(fracs_a),
        "mean_ep_wsr_frac": mean(fracs_a),
        "mean_ep_wsr_pp": 100.0 * mean(fracs_a),
        "mean_ep_B_success_over_admitted": mean(fracs_b) if fracs_b else None,
        "A_equals_B": (len(mismatches) == 0 and len(fracs_b) == len(fracs_a)),
        "A_B_mismatches": mismatches[:20],
        "official_summary_WSR_percent": rec["WSR"],
        "AMS_mean": mean(ams) if ams else rec["AMS"],
        "CDC_mean": mean(cdc) if cdc else rec["CDC"],
        "cost_episode_means": cost_means,
        "action_distribution_pct": rec["action_distribution_pct"],
        "summary_counts": rec["extra_summary_keys"],
        "audit": episode_audit(rec),
    }


def wsr_w(stats_by_name, prefix):
    means = []
    per_sc = {}
    for sc in SCENARIOS:
        name = "%s_%s" % (prefix, sc)
        st = stats_by_name[name]
        per_sc[sc] = st
        means.append(st["mean_ep_wsr_frac"])
    return {"WSR_w": 0.25 * sum(means), "per_scenario": per_sc}


def pairing_check(arms, wanted):
    pairing = {}
    pairing_ok = True
    for sc in SCENARIOS:
        sc_arms = [n for n in wanted if n.endswith("_" + sc)]
        seeds = sorted({
            str(int(e.get("test_seed")))
            for n in sc_arms
            for e in arms[n]["episodes"]
            if e.get("test_seed") is not None
        }, key=int)
        wf_same = wf_diff = exo_same = exo_diff = exo_missing = 0
        examples = []
        for ts in seeds:
            wfs = {n: (arms[n]["wf"] or {}).get(ts) for n in sc_arms}
            exs = {n: (arms[n]["exo"] or {}).get(ts) for n in sc_arms}
            wf_vals = set(wfs.values())
            if None in wf_vals or len(wf_vals) != 1:
                wf_diff += 1
                if len(examples) < 8:
                    examples.append({"test_seed": ts, "wf": wfs, "exo": exs})
            else:
                wf_same += 1
            if any(v is None for v in exs.values()):
                exo_missing += 1
            elif len(set(exs.values())) == 1:
                exo_same += 1
            else:
                exo_diff += 1
                if len(examples) < 8:
                    examples.append({"test_seed": ts, "wf": wfs, "exo": exs})
        rec = {
            "scenario": sc, "n_arms": len(sc_arms), "n_episodes": len(seeds),
            "wf_same": wf_same, "wf_diff": wf_diff,
            "exo_same": exo_same, "exo_diff": exo_diff, "exo_missing": exo_missing,
            "examples": examples,
        }
        if wf_diff or exo_diff:
            pairing_ok = False
        pairing[sc] = rec
    return {"ok": pairing_ok, "scenarios": pairing}


def parse_job_logs():
    """Collect skip/ok/fail/exit lines from both original and resume driver logs."""
    paths = [
        P14 / "logs" / "eval8k" / "driver.log",
        P14 / "logs" / "eval_20001" / "driver_stdout.log",
        P14 / "logs" / "eval_20001" / "driver_resume_t149u_stdout.log",
        P14 / "logs" / "eval_20001" / "driver_resume_t149u_stderr.log",
    ]
    events = []
    for p in paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            events.append({"file": p.name, "line": line})
    return events


def t143u_ratios():
    path = ROOT / "docs" / "p12_eft_prior" / "count_action_denominators.py"
    spec = importlib.util.spec_from_file_location("count_action_denominators_p14", path)
    cad = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cad)
    cad.EVAL_ROOT = EVAL_ROOT
    cad.SEEDS = TEST_SEEDS
    cad.OUT_DIR = OUT
    cad.OFFICIAL_JSON = Path("_no_p12_ref_")
    arms = (
        ["heft", "cloud_greedy"]
        + ["p14_s%d" % s for s in P14_SEEDS]
        + ["flat_s%d" % s for s in FLAT_SEEDS]
        + ["madqn_s%d" % s for s in MADQN_SEEDS]
    )
    cad.ARMS = tuple(arms)
    rows = []
    for arm in arms:
        for sc in SCENARIOS:
            row = cad.process_arm(arm, sc)
            rows.append(row)
    slim = []
    for row in rows:
        fs = row.get("first_submissions") or {}
        off = row.get("official_all_agent_slot") or {}
        residual = row.get("residual_agent_slots") or {}
        slim.append({
            "arm": row.get("arm"),
            "scenario": row.get("scenario"),
            "error": row.get("error"),
            "official_all_agent_slot": off,
            "first_submissions": fs,
            "n_never_assigned_wf_tasks": fs.get("n_never_assigned_wf_tasks"),
            "residual_agent_slots": residual,
            "background_task_count": residual.get("background_task_count") if isinstance(residual, dict) else None,
            "notes": row.get("notes") or row.get("identity_notes"),
        })
    return {
        "definition": (
            "t143u first submission: unique (workflow_id, subtask_id) from assignments_*.jsonl; "
            "official all-agent-slot kept separate; never infer task counts from action counts. "
            "Background vs idle residual cannot be split: official logs have no owner.kind / "
            "background occupancy field (same limitation as t143u)."
        ),
        "eval_root": str(EVAL_ROOT),
        "replay": "20001-20020",
        "rows": slim,
        "raw_rows": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = wanted_names()
    arms = {}
    missing = []
    incomplete = []
    audits = {}
    stats = {}
    for name in wanted:
        rec = load_arm(name)
        arms[name] = rec
        if rec["error"]:
            missing.append(name)
            continue
        st = arm_scenario_stats(rec)
        stats[name] = st
        audits[name] = st["audit"]
        if not st["audit"]["complete_20"]:
            incomplete.append(name)

    inventory = {
        "wanted_n": len(wanted),
        "with_summary": [n for n in wanted if arms[n]["has_summary"]],
        "missing_summary": missing,
        "incomplete_episode_sets": incomplete,
        "preserved_killed_partial_p14_s1_ratio20": {
            "path": str(PRESERVED_PARTIAL),
            "exists": PRESERVED_PARTIAL.is_dir(),
            "n_action_files": len(list((PRESERVED_PARTIAL / "evaluation").glob("actions_seed*.jsonl"))) if (PRESERVED_PARTIAL / "evaluation").is_dir() else 0,
            "has_summary": (PRESERVED_PARTIAL / "evaluation" / "summary.json").is_file(),
            "used_as_official": False,
            "reason": (
                "Killed mid-run on 2026-11-12 19:05:36 Asia/Shanghai with 4/20 episodes and no summary.json. "
                "Cannot reliably resume revision_experiment evaluate mid-sequence. Dir preserved as-is; "
                "official p14_s1_ratio20 is the fresh rerun under evals_8k_20001/p14_s1_ratio20."
            ),
        },
        "audits": audits,
        "job_log_events_tail_note": "full event list written alongside",
    }
    (OUT / "job_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    events = parse_job_logs()
    (OUT / "job_log_events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")

    if missing or incomplete:
        print("INCOMPLETE missing=%s incomplete=%s" % (missing, incomplete))
        (OUT / "INCOMPLETE.json").write_text(
            json.dumps({"missing": missing, "incomplete": incomplete}, indent=2),
            encoding="utf-8",
        )
        return 2

    pairing = pairing_check(arms, wanted)
    (OUT / "input_digest_equality.json").write_text(json.dumps(pairing, indent=2), encoding="utf-8")

    rows = []
    for name in wanted:
        for e in arms[name]["episodes"]:
            rows.append({
                "arm": name,
                "test_seed": e.get("test_seed"),
                "admitted": e.get("admitted"),
                "success": e.get("success"),
                "late": e.get("late"),
                "failed": e.get("failed"),
                "unfinished": e.get("unfinished"),
                "WSR_percent": e.get("WSR"),
                "WSR_frac": wsr_frac(e),
                "AMS": e.get("AMS"),
                "CDC": e.get("CDC"),
                "final_slot": e.get("final_slot"),
                "exo_trail_sha256": e.get("exo_trail_sha256"),
                "arrived": e.get("arrived"),
                "completed": e.get("completed"),
            })
    (OUT / "per_episode.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    rule = wsr_w(stats, "heft")
    greedy = wsr_w(stats, "cloud_greedy")
    p14 = {s: wsr_w(stats, "p14_s%d" % s) for s in P14_SEEDS}
    flat = {s: wsr_w(stats, "flat_s%d" % s) for s in FLAT_SEEDS}
    madqn = {s: wsr_w(stats, "madqn_s%d" % s) for s in MADQN_SEEDS}

    flat_max_seed = max(FLAT_SEEDS, key=lambda s: flat[s]["WSR_w"])
    madqn_max_seed = max(MADQN_SEEDS, key=lambda s: madqn[s]["WSR_w"])
    controls = {
        "eft_rule": {"statistic": "deterministic_single", "WSR_w": rule["WSR_w"]},
        "cloud_greedy": {"statistic": "deterministic_single", "WSR_w": greedy["WSR_w"]},
        "flat_mappo": {
            "statistic": "max_over_seeds_1_3",
            "max_seed": flat_max_seed,
            "WSR_w": flat[flat_max_seed]["WSR_w"],
            "per_seed": {str(s): flat[s]["WSR_w"] for s in FLAT_SEEDS},
        },
        "adapted_madqn": {
            "statistic": "max_over_seeds_1_3",
            "max_seed": madqn_max_seed,
            "WSR_w": madqn[madqn_max_seed]["WSR_w"],
            "per_seed": {str(s): madqn[s]["WSR_w"] for s in MADQN_SEEDS},
        },
    }

    seed_rows = {}
    each_seed_beats_all = True
    for s in P14_SEEDS:
        w = p14[s]["WSR_w"]
        vs = {
            "eft_rule": w - controls["eft_rule"]["WSR_w"],
            "cloud_greedy": w - controls["cloud_greedy"]["WSR_w"],
            "flat_mappo": w - controls["flat_mappo"]["WSR_w"],
            "adapted_madqn": w - controls["adapted_madqn"]["WSR_w"],
        }
        beats = {k: (dv > 0.0) for k, dv in vs.items()}
        if not all(beats.values()):
            each_seed_beats_all = False
        per_sc_vs_rule = {
            sc: p14[s]["per_scenario"][sc]["mean_ep_wsr_frac"] - rule["per_scenario"][sc]["mean_ep_wsr_frac"]
            for sc in SCENARIOS
        }
        seed_rows[s] = {
            "P14_WSR_w": w,
            "vs_control_frac": vs,
            "vs_control_pp": {k: 100.0 * v for k, v in vs.items()},
            "beats_each_control": beats,
            "beats_all_controls": all(beats.values()),
            "per_scenario": p14[s]["per_scenario"],
            "per_scenario_minus_rule_frac": per_sc_vs_rule,
            "per_scenario_minus_rule_pp": {sc: 100.0 * per_sc_vs_rule[sc] for sc in SCENARIOS},
        }

    sc_mean_diff_pp = {
        sc: mean(seed_rows[s]["per_scenario_minus_rule_pp"][sc] for s in P14_SEEDS)
        for sc in SCENARIOS
    }
    protection_ok = all(v >= PROTECT_PP for v in sc_mean_diff_pp.values())
    a_equals_b = all(stats[n]["A_equals_B"] for n in wanted)
    gate_pass = bool(each_seed_beats_all and protection_ok)

    ratios = t143u_ratios()
    # drop bulky raw from the slim docs copy later
    (OUT / "action_ratios_t143u.json").write_text(
        json.dumps({k: v for k, v in ratios.items() if k != "raw_rows"}, indent=2),
        encoding="utf-8",
    )
    (OUT / "action_ratios_t143u_raw.json").write_text(json.dumps(ratios["raw_rows"], indent=2), encoding="utf-8")

    verdict = {
        "source": "independent_recompute_p14_20001.py; does not import aggregate_p14_20001.py",
        "metric": "per-episode WSR as fraction (official percent / 100); WSR_w = 0.25 * sum of 4 scenario means",
        "prereg": "f9c9404",
        "frozen_eval_script": "9a64fbc",
        "controls": controls,
        "P14": {str(s): seed_rows[s] for s in P14_SEEDS},
        "rule": rule,
        "cloud_greedy": greedy,
        "flat": {str(s): flat[s] for s in FLAT_SEEDS},
        "madqn": {str(s): madqn[s] for s in MADQN_SEEDS},
        "scenario_protection_pp": sc_mean_diff_pp,
        "scenario_protection_threshold_pp": PROTECT_PP,
        "gate": {
            "each_P14_seed_exceeds_each_control": each_seed_beats_all,
            "scenario_protection_vs_rule": protection_ok,
            "pass": gate_pass,
        },
        "input_digest_ok": pairing["ok"],
        "independent_A_equals_B": a_equals_b,
        "episode_audits_all_complete_20": all(audits[n]["complete_20"] for n in wanted),
        "note": (
            "AMS, CDC, official action_distribution_pct, t143u first-submission ratios, "
            "pairing diffs and cost fields are reported but do not replace the main gate. "
            "Blind range 21001-21020 was not generated or opened. "
            "This recompute does not treat beta recalibration as an erratum."
        ),
    }
    (OUT / "INDEPENDENT_GATE_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    lines = [
        "# P14 independent recompute of the 20001-20020 development gate",
        "",
        "- Source: independent_recompute_p14_20001.py (does not import aggregate_p14_20001.py)",
        "- Metric: official per-episode WSR/100, WSR_w = 0.25 * sum of four scenario means",
        "- Prereg f9c9404; frozen eval/aggregate scripts 9a64fbc; beta left at 0.001",
        "- Controls: EFT rule = %.6f; Cloud-Greedy = %.6f; Flat max (seed %s) = %.6f; MADQN max (seed %s) = %.6f" % (
            controls["eft_rule"]["WSR_w"], controls["cloud_greedy"]["WSR_w"],
            controls["flat_mappo"]["max_seed"], controls["flat_mappo"]["WSR_w"],
            controls["adapted_madqn"]["max_seed"], controls["adapted_madqn"]["WSR_w"],
        ),
        "- Input digest equality: %s" % pairing["ok"],
        "- Independent A (official ep WSR) equals B (success/admitted): %s" % a_equals_b,
        "- Every official arm has 20 unique episodes 20001-20020 and no duplicate test seeds: %s" % (
            all(audits[n]["complete_20"] for n in wanted)
        ),
        "",
        "## Per P14 seed WSR_w and vs controls (pp)",
        "",
    ]
    for s in P14_SEEDS:
        r = seed_rows[s]
        beats = "YES" if r["beats_all_controls"] else "NO"
        lines.append(
            "- seed %d WSR_w=%.6f  vs rule %+.3f pp, greedy %+.3f pp, Flat %+.3f pp, MADQN %+.3f pp  beats_all=%s"
            % (
                s, r["P14_WSR_w"], r["vs_control_pp"]["eft_rule"], r["vs_control_pp"]["cloud_greedy"],
                r["vs_control_pp"]["flat_mappo"], r["vs_control_pp"]["adapted_madqn"], beats,
            )
        )
        for sc in SCENARIOS:
            st = r["per_scenario"][sc]
            lines.append(
                "  - %s WSR=%.4f pp  AMS=%s  CDC=%s  vs rule %+.3f pp"
                % (sc, st["mean_ep_wsr_pp"], st["AMS_mean"], st["CDC_mean"], r["per_scenario_minus_rule_pp"][sc])
            )
    lines += ["", "## Scenario protection (4-seed mean P14-rule, pp; need >= -2)", ""]
    for sc in SCENARIOS:
        lines.append("- %s: %+.3f pp" % (sc, sc_mean_diff_pp[sc]))
    lines += ["", "## Independent gate: %s" % ("PASS" if gate_pass else "FAIL"), ""]
    if not gate_pass:
        lines.append("Negative development result is kept. Blind range 21001-21020 was not generated or opened.")
    else:
        lines.append("Dev gate passed on this independent recompute. Blind range remains sealed.")
    md = "\n".join(lines) + "\n"
    (OUT / "INDEPENDENT_GATE_VERDICT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0 if gate_pass else 5


if __name__ == "__main__":
    sys.exit(main())

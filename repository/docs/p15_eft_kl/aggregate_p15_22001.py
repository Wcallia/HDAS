# -*- coding: utf-8 -*-
"""P15 development-gate aggregation on 22001-22020.

Official metric: per-episode WSR (summary percent / 100),
WSR_w = 0.25 * sum of four scenario means.

Gates (PREREG 371b917 section 5), frozen before any 22001 result:
  1. Each P15 seed's WSR_w strictly exceeds each baseline control value:
       EFT rule: deterministic single WSR_w
       Cloud-Greedy: deterministic single WSR_w
       Flat-MAPPO: max of seeds 1-3 WSR_w
       Adapted MADQN: max of seeds 1-3 WSR_w
  2. Scenario protection vs EFT rule: for every scenario, the 4-seed mean
     of (P15 - rule) is >= -2 percentage points.

Independent recompute from success/admitted is a separate script. Input digest
equality across all arms. Does not open 21001-21020 or 23001-23020. Does not
change gates after seeing results. No seed picking, no 24k.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15 = DATA / "p15_eft_kl_20261113"
EVAL_ROOT = P15 / "evals_8k_22001"
OUT = P15 / "evals_8k_22001" / "aggregate"
DOCS = ROOT / "docs" / "p15_eft_kl"
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
P15_SEEDS = (1, 2, 3, 4)
FLAT_SEEDS = (1, 2, 3)
MADQN_SEEDS = (1, 2, 3)
PROTECT_PP = -2.0


def digest_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def wf_digest(path):
    by = {}
    if not Path(path).is_file():
        return None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = str(int(rec.get("test_seed") or 0))
        tasks = {str(tid): {"compute_workload": t.get("compute_workload"), "input_size": t.get("input_size"),
                            "output_size": t.get("output_size"), "predecessors": t.get("predecessors")}
                 for tid, t in (rec.get("tasks") or {}).items()}
        payload = {"workflow_id": rec.get("workflow_id"), "create_time": rec.get("create_time"),
                   "deadline_relative": rec.get("deadline_relative"), "deadline_absolute": rec.get("deadline_absolute"),
                   "tasks": tasks, "edges": rec.get("edges")}
        by.setdefault(ts, []).append(payload)
    out = {}
    for ts, rows in by.items():
        rows.sort(key=lambda r: (float(r.get("create_time") or 0), str(r.get("workflow_id"))))
        out[ts] = digest_obj(rows)
    return out


def load_arm(name):
    d = EVAL_ROOT / name
    summ_p = d / "evaluation" / "summary.json"
    if not summ_p.is_file():
        return None
    s = json.loads(summ_p.read_text(encoding="utf-8"))
    eps = list(s.get("episodes") or [])
    exo = {str(int(e.get("test_seed"))): e.get("exo_trail_sha256") for e in eps if e.get("test_seed") is not None}
    wfs = wf_digest(d / "evaluation" / "workflows.jsonl")
    return {"name": name, "summary": s, "episodes": eps, "wf": wfs, "exo": exo,
            "action_distribution_pct": s.get("action_distribution_pct"),
            "WSR": s.get("WSR"), "AMS": s.get("AMS"), "CDC": s.get("CDC")}


def wsr_frac(ep):
    return float(ep["WSR"]) / 100.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def wanted_names():
    names = []
    for sc in SCENARIOS:
        names.append("heft_%s" % sc)
        names.append("cloud_greedy_%s" % sc)
        for s in P15_SEEDS:
            names.append("p15_s%d_%s" % (s, sc))
        for s in FLAT_SEEDS:
            names.append("flat_s%d_%s" % (s, sc))
        for s in MADQN_SEEDS:
            names.append("madqn_s%d_%s" % (s, sc))
    return names


def arm_scenario_stats(arms, name):
    rec = arms[name]
    fracs = [wsr_frac(e) for e in rec["episodes"]]
    ams = [e.get("AMS") for e in rec["episodes"] if e.get("AMS") is not None]
    cdc = [e.get("CDC") for e in rec["episodes"] if e.get("CDC") is not None]
    return {
        "n": len(fracs),
        "mean_ep_wsr_frac": mean(fracs),
        "mean_ep_wsr_pp": 100.0 * mean(fracs),
        "official_summary_WSR_percent": rec["WSR"],
        "AMS_mean": mean(ams) if ams else rec["AMS"],
        "CDC_mean": mean(cdc) if cdc else rec["CDC"],
        "action_distribution_pct": rec["action_distribution_pct"],
        "admitted": rec["summary"].get("admitted"),
        "successful": rec["summary"].get("successful"),
        "failed": rec["summary"].get("failed"),
        "unfinished": rec["summary"].get("unfinished"),
        "completed": rec["summary"].get("completed"),
    }


def wsr_w(arms, prefix):
    means = []
    per_sc = {}
    for sc in SCENARIOS:
        name = "%s_%s" % (prefix, sc)
        st = arm_scenario_stats(arms, name)
        per_sc[sc] = st
        means.append(st["mean_ep_wsr_frac"])
    return {"WSR_w": 0.25 * sum(means), "per_scenario": per_sc}


def pairing_check(arms, wanted):
    pairing = {}
    pairing_ok = True
    for sc in SCENARIOS:
        sc_arms = [n for n in wanted if n.endswith("_" + sc)]
        seeds = sorted({str(int(e.get("test_seed"))) for n in sc_arms for e in arms[n]["episodes"]}, key=int)
        wf_same = wf_diff = exo_same = exo_diff = exo_missing = 0
        examples = []
        for ts in seeds:
            wfs = {n: (arms[n]["wf"] or {}).get(ts) for n in sc_arms}
            exs = {n: (arms[n]["exo"] or {}).get(ts) for n in sc_arms}
            wf_vals = set(wfs.values())
            if None in wf_vals or len(wf_vals) != 1:
                wf_diff += 1
                if len(examples) < 5:
                    examples.append({"test_seed": ts, "wf": wfs, "exo": exs})
            else:
                wf_same += 1
            if any(v is None for v in exs.values()):
                exo_missing += 1
            elif len(set(exs.values())) == 1:
                exo_same += 1
            else:
                exo_diff += 1
                if len(examples) < 5:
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


def independent_recompute(arms, wanted):
    rec = {"pass_A_official_ep_WSR": {}, "pass_B_success_over_admitted": {}, "A_equals_B_all_episodes": True, "mismatches": []}
    for name in wanted:
        fracs_a, fracs_b = [], []
        for e in arms[name]["episodes"]:
            a = wsr_frac(e)
            adm = e.get("admitted")
            suc = e.get("success")
            if adm is None or suc is None:
                rec["A_equals_B_all_episodes"] = False
                rec["mismatches"].append({"arm": name, "test_seed": e.get("test_seed"), "reason": "missing admitted/success"})
                fracs_a.append(a)
                continue
            b = float(suc) / float(adm) if float(adm) > 0 else float("nan")
            fracs_a.append(a)
            fracs_b.append(b)
            if abs(a - b) > 1e-12:
                rec["A_equals_B_all_episodes"] = False
                if len(rec["mismatches"]) < 20:
                    rec["mismatches"].append({"arm": name, "test_seed": e.get("test_seed"), "A": a, "B": b})
        rec["pass_A_official_ep_WSR"][name] = mean(fracs_a)
        rec["pass_B_success_over_admitted"][name] = mean(fracs_b) if fracs_b else None
    rec["mismatches_n"] = len(rec["mismatches"])
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = wanted_names()
    arms = {}
    missing = []
    for name in wanted:
        rec = load_arm(name)
        if rec is None:
            missing.append(name)
        else:
            arms[name] = rec
    if missing:
        print("MISSING", len(missing), missing)
        (OUT / "MISSING.json").write_text(json.dumps(missing, indent=2), encoding="utf-8")
        return 2

    rows = []
    for name, rec in arms.items():
        for e in rec["episodes"]:
            rows.append({
                "arm": name, "test_seed": e.get("test_seed"),
                "admitted": e.get("admitted"), "success": e.get("success"),
                "late": e.get("late"), "failed": e.get("failed"),
                "unfinished": e.get("unfinished"),
                "WSR_percent": e.get("WSR"), "WSR_frac": wsr_frac(e),
                "AMS": e.get("AMS"), "CDC": e.get("CDC"),
                "final_slot": e.get("final_slot"),
                "exo_trail_sha256": e.get("exo_trail_sha256"),
                "arrived": e.get("arrived"), "completed": e.get("completed"),
            })
    (OUT / "per_episode.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    pairing = pairing_check(arms, wanted)
    (OUT / "input_digest_equality.json").write_text(json.dumps(pairing, indent=2), encoding="utf-8")

    rule = wsr_w(arms, "heft")
    greedy = wsr_w(arms, "cloud_greedy")
    p15 = {s: wsr_w(arms, "p15_s%d" % s) for s in P15_SEEDS}
    flat = {s: wsr_w(arms, "flat_s%d" % s) for s in FLAT_SEEDS}
    madqn = {s: wsr_w(arms, "madqn_s%d" % s) for s in MADQN_SEEDS}

    flat_max_seed = max(FLAT_SEEDS, key=lambda s: flat[s]["WSR_w"])
    madqn_max_seed = max(MADQN_SEEDS, key=lambda s: madqn[s]["WSR_w"])
    controls = {
        "eft_rule": {"statistic": "deterministic_single", "WSR_w": rule["WSR_w"]},
        "cloud_greedy": {"statistic": "deterministic_single", "WSR_w": greedy["WSR_w"]},
        "flat_mappo": {"statistic": "max_over_seeds_1_3", "max_seed": flat_max_seed,
                       "WSR_w": flat[flat_max_seed]["WSR_w"],
                       "per_seed": {str(s): flat[s]["WSR_w"] for s in FLAT_SEEDS}},
        "adapted_madqn": {"statistic": "max_over_seeds_1_3", "max_seed": madqn_max_seed,
                          "WSR_w": madqn[madqn_max_seed]["WSR_w"],
                          "per_seed": {str(s): madqn[s]["WSR_w"] for s in MADQN_SEEDS}},
    }

    seed_rows = {}
    each_seed_beats_all = True
    for s in P15_SEEDS:
        w = p15[s]["WSR_w"]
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
            sc: p15[s]["per_scenario"][sc]["mean_ep_wsr_frac"] - rule["per_scenario"][sc]["mean_ep_wsr_frac"]
            for sc in SCENARIOS
        }
        seed_rows[s] = {
            "P15_WSR_w": w,
            "vs_control_frac": vs,
            "vs_control_pp": {k: 100.0 * v for k, v in vs.items()},
            "beats_each_control": beats,
            "beats_all_controls": all(beats.values()),
            "per_scenario": p15[s]["per_scenario"],
            "per_scenario_minus_rule_frac": per_sc_vs_rule,
            "per_scenario_minus_rule_pp": {sc: 100.0 * per_sc_vs_rule[sc] for sc in SCENARIOS},
        }

    sc_mean_diff_pp = {
        sc: mean(seed_rows[s]["per_scenario_minus_rule_pp"][sc] for s in P15_SEEDS)
        for sc in SCENARIOS
    }
    protection_ok = all(v >= PROTECT_PP for v in sc_mean_diff_pp.values())
    gate_pass = bool(each_seed_beats_all and protection_ok)

    recompute = independent_recompute(arms, wanted)
    # second fold of official WSR_w
    p15_b = {}
    for s in P15_SEEDS:
        means = []
        for sc in SCENARIOS:
            name = "p15_s%d_%s" % (s, sc)
            means.append(recompute["pass_A_official_ep_WSR"][name])
        p15_b[s] = 0.25 * sum(means)
    recompute["P15_WSR_w_repeat"] = p15_b
    recompute["P15_WSR_w_repeat_matches"] = all(abs(p15_b[s] - seed_rows[s]["P15_WSR_w"]) < 1e-15 for s in P15_SEEDS)

    verdict = {
        "metric": "per-episode WSR as fraction (official percent / 100); WSR_w = 0.25 * sum of 4 scenario means",
        "prereg": "371b917",
        "controls": controls,
        "P15": {str(s): seed_rows[s] for s in P15_SEEDS},
        "rule": rule,
        "cloud_greedy": greedy,
        "flat": {str(s): flat[s] for s in FLAT_SEEDS},
        "madqn": {str(s): madqn[s] for s in MADQN_SEEDS},
        "scenario_protection_pp": sc_mean_diff_pp,
        "scenario_protection_threshold_pp": PROTECT_PP,
        "gate": {
            "each_P15_seed_exceeds_each_control": each_seed_beats_all,
            "scenario_protection_vs_rule": protection_ok,
            "pass": gate_pass,
        },
        "input_digest_ok": pairing["ok"],
        "independent_recompute_A_equals_B": recompute["A_equals_B_all_episodes"],
        "note": "AMS, CDC, action ratios and pairing diffs are reported but do not replace the main gate. Blind ranges 21001-21020 and 23001-23020 were not opened.",
    }
    (OUT / "GATE_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    (OUT / "independent_recompute.json").write_text(json.dumps(recompute, indent=2), encoding="utf-8")

    # markdown summary
    lines = [
        "# P15 development gate on 22001-22020",
        "",
        "- Metric: official per-episode WSR/100, WSR_w = 0.25 * sum of four scenario means",
        "- Controls: EFT rule = %.6f; Cloud-Greedy = %.6f; Flat max (seed %s) = %.6f; MADQN max (seed %s) = %.6f" % (
            controls["eft_rule"]["WSR_w"], controls["cloud_greedy"]["WSR_w"],
            controls["flat_mappo"]["max_seed"], controls["flat_mappo"]["WSR_w"],
            controls["adapted_madqn"]["max_seed"], controls["adapted_madqn"]["WSR_w"],
        ),
        "- Input digest equality: %s" % pairing["ok"],
        "- Independent recompute A=B: %s" % recompute["A_equals_B_all_episodes"],
        "",
        "## Per P15 seed WSR_w and vs controls (pp)",
        "",
    ]
    for s in P15_SEEDS:
        r = seed_rows[s]
        beats = "YES" if r["beats_all_controls"] else "NO"
        lines.append("- seed %d WSR_w=%.6f  vs rule %+.3f pp, greedy %+.3f pp, Flat %+.3f pp, MADQN %+.3f pp  beats_all=%s" % (
            s, r["P15_WSR_w"], r["vs_control_pp"]["eft_rule"], r["vs_control_pp"]["cloud_greedy"],
            r["vs_control_pp"]["flat_mappo"], r["vs_control_pp"]["adapted_madqn"], beats))
    lines += ["", "## Scenario protection (4-seed mean P15-rule, pp; need >= -2)", ""]
    for sc in SCENARIOS:
        lines.append("- %s: %+.3f pp" % (sc, sc_mean_diff_pp[sc]))
    lines += ["", "## Gate: %s" % ("PASS" if gate_pass else "FAIL"), ""]
    if not gate_pass:
        lines.append("Negative development result is kept. Blind ranges 21001-21020 and 23001-23020 remain sealed and were not generated or opened.")
    else:
        lines.append("Dev gate passed. Blind ranges 21001-21020 and 23001-23020 remain sealed; freeze candidates in a commit and stop for independent unsealing.")
    md = "\n".join(lines) + "\n"
    (OUT / "GATE_VERDICT.md").write_text(md, encoding="utf-8")
    (DOCS / "GATE_VERDICT.md").write_text(md, encoding="utf-8")
    (DOCS / "GATE_VERDICT.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    print(md)
    return 0 if gate_pass else 5


if __name__ == "__main__":
    sys.exit(main())

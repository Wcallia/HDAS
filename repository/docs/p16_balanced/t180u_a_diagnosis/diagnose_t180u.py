# -*- coding: utf-8 -*-
"""t180u phase-1 official-index diagnosis. Read-only. Does not train, evaluate, or rewrite OUT."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "t164u_a_n200"))

import t180u_lib as L  # noqa: E402
import stats as S  # noqa: E402

OFFICIAL_SHA = "a1c5891a909967f95ed521406b6469ef8d530906"
PROTOCOL_SHA = "430df62004d8b2e1cf1e064113461b9aef02bb89"
TRACE_LIST_SHA = "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab"
ORIG = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
EVID178 = HERE.parent / "t164u_a_n200" / "evidence" / "t178u_attempt2"
OUT_D = Path(r"D:\hdas_t164u\t180u_diagnosis")
OUT_DOC = HERE / "evidence"
A_MODELS = list(S.A_MODELS)
SCENES = list(S.SCENARIOS)
BASELINES = list(S.BASELINES)
ALL_ARMS = A_MODELS + BASELINES
REF_FREQ = 10_000_000_000.0
SEEDS = list(range(26001, 26201))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")


def official_jobs():
    index = load_json(EVID178 / "RESULT_INDEX.json")
    jobs = {}
    for name, entry in index["jobs"].items():
        jobs[name] = {
            "name": name,
            "source": entry["source"],
            "path": Path(entry["official_path"]),
            "eval_dir": Path(entry["official_path"]) / "evaluation",
            "arm": entry["arm"],
            "checkpoint_seed": entry["checkpoint_seed"],
            "scenario": entry["scenario"],
        }
    return index, jobs


def arm_key(entry) -> str:
    ck = entry["checkpoint_seed"]
    return f"{entry['arm']}_s{ck}" if ck else entry["arm"]


def load_workflows(eval_dir: Path):
    by_seed = defaultdict(list)
    for rec in L.iter_jsonl(eval_dir / "workflows.jsonl"):
        by_seed[int(rec["test_seed"])].append(rec)
    return by_seed


def load_trace(scene: str, seed: int) -> dict:
    return load_json(ORIG / "traces" / scene / "settingC_26001-26200" / f"test_seed_{seed}.json")


def load_seed_jsonl(eval_dir: Path, kind: str, seed: int):
    p = eval_dir / f"{kind}_seed{seed}.jsonl"
    if not p.is_file():
        return None, p
    return list(L.iter_jsonl(p)), p


def mean_frac_list(xs):
    return L.equal_mean(xs) if xs else None


MISSING_FIELDS = {
    "present_in_decisions_jsonl": [
        "slot", "agent_id", "workflow_id", "subtask_id", "proposed", "post_repair",
        "repaired", "exec_device", "cloud_phys_ok", "cloud_dag_excluded",
        "cloud_selectable", "n_servers", "n_clouds", "has_pending_subtask",
    ],
    "present_in_actions_jsonl": ["slot", "actions", "alpha_cloud", "action_selection"],
    "present_in_assignments_jsonl": [
        "slot", "workflow_id", "subtask_id", "assigned_agent_id", "preferred_agent_id",
    ],
    "present_in_workflows_jsonl": [
        "workflow_id", "test_seed", "create_time", "deadline_relative", "deadline_absolute",
        "completed", "success", "status", "makespan", "cdc_kb", "cdc_dep_kb",
        "observation_end", "preferred_agent_id", "edges", "tasks",
    ],
    "absent_from_official_eval_logs": [
        "queue_state_or_queue_lengths",
        "cpu_remaining_or_server_busy_time",
        "backhaul_occupancy_or_link_free_t",
        "legal_action_mask",
        "EFT_logits_or_EFT_scores_or_EFT_projection",
        "jobkind_or_background_vs_dag_flag",
        "decision_time_remaining_deadline",
        "ready_time_or_HEFT_upward_rank",
        "DAG_critical_path_remaining_at_decision",
        "submit_events_or_execution_lifecycle_events",
        "whether_unbound_action_actually_submitted_background_task",
        "resource_state_snapshot_at_decision",
        "per_action_binding_of_action_vector_index_to_jobkind",
    ],
    "logs_dir": "evaluation/logs is empty in inspected official jobs",
    "note": "t146 established code semantics that unbound actions are not idle, on a different input range with limited frozen replay. This round does not open a new replay and does not treat that as confirmation that background occupancy occurred on 26001-26200.",
}


def main() -> int:
    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"T180U_DIAG_START {started}", flush=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    OUT_DOC.mkdir(parents=True, exist_ok=True)
    index, jobs = official_jobs()
    needed = [f"{arm}_{sc}" for arm in ALL_ARMS for sc in SCENES]
    for name in needed:
        if name not in jobs:
            raise SystemExit(f"missing official job {name}")
        ev = jobs[name]["eval_dir"]
        if not (ev / "workflows.jsonl").is_file() or not (ev / "summary.json").is_file():
            raise SystemExit(f"incomplete official job {name}")

    hashes = {
        "official_recompute_commit": OFFICIAL_SHA,
        "protocol_commit": PROTOCOL_SHA,
        "expected_trace_list_sha256": TRACE_LIST_SHA,
        "source_range": {
            "test_seeds": "26001-26200",
            "official_index": "430df62 unique citation: original 4 complete A_s1 + t178u attempt2 28",
            "arms_scored": ALL_ARMS,
            "diagnosis_focus": "A_s1-A_s4 vs heft (EFT placement rule, HEFT-style)",
        },
        "excluded": {
            "first_attempt_328_and_partial_A_s2": "original OUT failed/partial A_s2 sites remain audit-only and are not in the official index; not used in main metrics",
            "sealed_21001_21020": "not generated, not opened",
            "sealed_23001_23020": "not generated, not opened",
            "t163u_25001_25020": "prior independent validation only; not a development set; not opened for training or new model confirmation",
            "stash_tex_other_projects": "not touched",
        },
        "files": {},
        "job_workflows_and_summaries": {},
        "trace_content_sha256": {},
    }
    for rel in [
        EVID178 / "INDEPENDENT_RECOMPUTE.json",
        EVID178 / "INTEGRITY_AUDIT.json",
        EVID178 / "MODEL_HASH_CHECKS.json",
        EVID178 / "RESULT_INDEX.json",
        EVID178 / "per_episode_recompute.json",
        EVID178 / "per_seed_scene_tables.json",
        HERE.parent / "t164u_a_n200" / "stats.py",
        HERE.parent / "t164u_a_n200" / "T178U_FINAL_REPORT.md",
        HERE / "t180u_lib.py",
        HERE / "diagnose_t180u.py",
        HERE / "test_t180u_diagnosis_synthetic.py",
        ORIG / "traces" / "trace_hashes.json",
    ]:
        if rel.is_file():
            hashes["files"][str(rel)] = {"sha256": L.sha256_file(rel), "bytes": rel.stat().st_size}

    print("LOAD_WORKFLOWS", flush=True)
    wf_store = {}
    for name in needed:
        ev = jobs[name]["eval_dir"]
        wf_store[name] = load_workflows(ev)
        hashes["job_workflows_and_summaries"][name] = {
            "workflows.jsonl": L.sha256_file(ev / "workflows.jsonl"),
            "summary.json": L.sha256_file(ev / "summary.json"),
            "source": jobs[name]["source"],
            "path": str(jobs[name]["path"]),
        }

    print("LOAD_TRACES", flush=True)
    traces = {}
    scene_meta = {}
    for sc in SCENES:
        rec0 = load_trace(sc, 26001)
        scene_meta[sc] = {
            "deadline_slack_top_level": rec0["deadline_slack"],
            "dag_num_tasks": rec0["dag_num_tasks"],
            "dag_ratio": rec0["dag_ratio"],
            "episode_length": rec0["episode_length"],
            "arrival_horizon": rec0["arrival_horizon"],
            "reference_frequency": rec0["reference_frequency"],
            "slot_time": rec0["slot_time"],
            "preset": rec0["preset"],
            "env_flags": rec0["env_flags"],
            "note": "trace env_flags still contain base preset --deadline_slack 10; actual generated deadlines follow top-level deadline_slack (3.0 on slack3/stress). Diagnosis uses workflow deadline values and the top-level field, not the un-overlaid flag string.",
        }
        for seed in SEEDS:
            rec = load_trace(sc, seed) if seed != 26001 else rec0
            traces[(sc, seed)] = rec
            hashes["trace_content_sha256"].setdefault(sc, {})[str(seed)] = rec["content_sha256"]
        man = ORIG / "traces" / sc / "settingC_26001-26200" / "manifest.json"
        hashes["files"][str(man)] = {"sha256": L.sha256_file(man), "bytes": man.stat().st_size}

    if str(ORIG / "traces" / "trace_hashes.json") in hashes["files"]:
        got = hashes["files"][str(ORIG / "traces" / "trace_hashes.json")]["sha256"]
        hashes["trace_list_sha_match_expected"] = got == TRACE_LIST_SHA
    else:
        hashes["trace_list_sha_match_expected"] = None

    print("CLASSIFY_AND_MATCH", flush=True)
    classified = {}
    identity_issues = []
    admission_gaps = []
    episode_rows = []
    class_overlap = []
    n_identity_id_disagree = 0
    n_eval_not_in_trace = 0

    for name in needed:
        sc = jobs[name]["scenario"]
        ak = arm_key(jobs[name])
        for seed in SEEDS:
            recs = wf_store[name].get(seed, [])
            tr = traces[(sc, seed)]
            tr_wfs = tr["workflows"]
            tr_hashes = {}
            for w in tr_wfs:
                h = L.exo_identity_hash(w)
                if h in tr_hashes:
                    identity_issues.append({"kind": "trace_hash_collision", "scene": sc, "test_seed": seed, "workflow_id": w.get("workflow_id")})
                tr_hashes[h] = w
            ev_hashes = []
            eval_by_hash = {}
            counts = Counter()
            ams_sum = cdc_sum = 0.0
            n_completed = 0
            id_agree = id_disagree = overlap_fail = 0
            for r in recs:
                h = L.exo_identity_hash(r)
                ev_hashes.append(h)
                cl = L.classify_workflow(r)
                if not cl["exclusive_ok"]:
                    overlap_fail += 1
                    class_overlap.append({"job": name, "test_seed": seed, "workflow_id": r.get("workflow_id"), "classes": cl["classes"]})
                counts[cl["class"] or "overlap"] += 1
                if cl["completed"]:
                    n_completed += 1
                    if r.get("makespan") is not None:
                        ams_sum += float(r["makespan"])
                    if r.get("cdc_kb") is not None:
                        cdc_sum += float(r["cdc_kb"])
                cov = L.workflow_covariates(r, float(tr.get("reference_frequency") or REF_FREQ))
                tw = tr_hashes.get(h)
                if tw is not None:
                    cov["arrival_slot"] = tw.get("arrival_slot")
                    if cov.get("create_time") is None:
                        cov["create_time"] = tw.get("create_time")
                    if r.get("workflow_id") == tw.get("workflow_id"):
                        id_agree += 1
                    else:
                        id_disagree += 1
                        n_identity_id_disagree += 1
                        if n_identity_id_disagree <= 20:
                            identity_issues.append({
                                "kind": "workflow_id_disagrees_with_hash",
                                "job": name, "test_seed": seed,
                                "eval_id": r.get("workflow_id"), "trace_id": tw.get("workflow_id"), "hash": h,
                            })
                else:
                    n_eval_not_in_trace += 1
                    if n_eval_not_in_trace <= 20:
                        identity_issues.append({"kind": "eval_workflow_not_in_trace", "job": name, "test_seed": seed, "workflow_id": r.get("workflow_id"), "hash": h})
                eval_by_hash[h] = {"class": cl, "cov": cov, "hash": h, "workflow_id": r.get("workflow_id"), "success": cl["success"]}
            if len(ev_hashes) != len(set(ev_hashes)):
                identity_issues.append({"kind": "eval_hash_collision", "job": name, "test_seed": seed, "n": len(ev_hashes), "unique": len(set(ev_hashes))})
            admitted = len(recs)
            if admitted == 0:
                raise RuntimeError(f"zero admitted {name} {seed}")
            success = counts["success"]
            wsr = L.as_fraction(success, admitted)
            tr_only = [w["workflow_id"] for w in tr_wfs if L.exo_identity_hash(w) not in eval_by_hash]
            if tr_only:
                admission_gaps.append({"job": name, "test_seed": seed, "scene": sc, "n_trace": len(tr_wfs), "n_eval": admitted, "trace_only_ids": tr_only})
            classified[(ak, sc, seed)] = eval_by_hash
            episode_rows.append({
                "job": name, "arm": ak, "scenario": sc, "test_seed": seed,
                "admitted": admitted, "success": success, "late": counts["late"], "failed": counts["failed"],
                "unfinished": counts["unfinished"], "completed": n_completed,
                "WSR": f"{wsr.numerator}/{wsr.denominator}", "WSR_float": float(wsr),
                "AMS_mean_completed": (ams_sum / n_completed) if n_completed else None,
                "CDC_mean_completed": (cdc_sum / n_completed) if n_completed else None,
                "n_hash_agree_workflow_id": id_agree, "n_hash_id_disagree": id_disagree,
                "n_class_overlap": overlap_fail, "n_trace": len(tr_wfs), "n_trace_only": len(tr_only),
            })

    wsr_map = {(r["arm"], r["scenario"], r["test_seed"]): Fraction(r["WSR"]) for r in episode_rows}
    count_map = {(r["arm"], r["scenario"], r["test_seed"]): r for r in episode_rows}

    print("VERIFY_T178", flush=True)
    official = load_json(EVID178 / "INDEPENDENT_RECOMPUTE.json")
    per_ep_official = load_json(EVID178 / "per_episode_recompute.json")
    official_ep = {}
    for job in per_ep_official:
        ak = f"{job['arm']}_s{job['seed']}" if job["seed"] else job["arm"]
        for ep in job["episodes"]:
            official_ep[(ak, job["scenario"], ep["test_seed"])] = Fraction(ep["WSR"])
    wsr_mismatches = []
    for key, w in wsr_map.items():
        if key in official_ep and official_ep[key] != w:
            wsr_mismatches.append({"key": [key[0], key[1], key[2]], "ours": str(w), "t178": str(official_ep[key])})

    episode_wsr = {arm: {sc: {s: wsr_map[(arm, sc, s)] for s in SEEDS} for sc in SCENES} for arm in ALL_ARMS}
    diffs = S.block_differences(episode_wsr, SEEDS)
    heft_test = S.one_sample_ttest_greater(diffs["heft"])
    # primary verdict needs all four tests
    tests = {b: S.one_sample_ttest_greater(diffs[b]) for b in BASELINES}
    verdict = S.primary_verdict(
        S.a_arm_composite(episode_wsr, SEEDS),
        {b: S.model_composite(episode_wsr[b], SEEDS) for b in BASELINES},
        tests,
        True,
        (),
    )

    def scene_macro(arm, sc):
        return L.equal_mean([wsr_map[(arm, sc, s)] for s in SEEDS])

    def scene_pooled(arm, sc):
        return L.pooled_wsr([(count_map[(arm, sc, s)]["success"], count_map[(arm, sc, s)]["admitted"]) for s in SEEDS])

    composites = {}
    for arm in ALL_ARMS:
        composites[arm] = {
            "macro_composite": L.frac_json(S.model_composite(episode_wsr[arm], SEEDS)),
            "by_scene_macro": {sc: L.frac_json(scene_macro(arm, sc)) for sc in SCENES},
            "by_scene_pooled": {sc: L.frac_json(scene_pooled(arm, sc)) for sc in SCENES},
        }
    A_comp = S.a_arm_composite(episode_wsr, SEEDS)
    scene_contrib = {sc: L.frac_json(L.equal_mean([
        L.equal_mean([wsr_map[(a, sc, s)] for a in A_MODELS]) - wsr_map[("heft", sc, s)] for s in SEEDS
    ])) for sc in SCENES}
    a_seed_scene_mean = {a: {sc: L.frac_json(L.equal_mean([
        wsr_map[(a, sc, s)] - wsr_map[("heft", sc, s)] for s in SEEDS
    ])) for sc in SCENES} for a in A_MODELS}

    # sign counts of official d_j and per scene per A
    def sign_counts(xs):
        pos = sum(1 for x in xs if x > 0)
        zer = sum(1 for x in xs if x == 0)
        neg = sum(1 for x in xs if x < 0)
        return {"n_positive": pos, "n_zero": zer, "n_negative": neg, "n": len(xs)}

    block_signs = {b: sign_counts(diffs[b]) for b in BASELINES}
    scene_signs = {sc: sign_counts([
        L.equal_mean([wsr_map[(a, sc, s)] for a in A_MODELS]) - wsr_map[("heft", sc, s)] for s in SEEDS
    ]) for sc in SCENES}
    a_scene_signs = {a: {sc: sign_counts([
        wsr_map[(a, sc, s)] - wsr_map[("heft", sc, s)] for s in SEEDS
    ]) for sc in SCENES} for a in A_MODELS}

    print("FOURCELL", flush=True)
    fourcell_episode = []
    fourcell_scene_arm = {}
    outcome_xtab_scene_arm = {}
    admission_xtab = {}
    cross_seed_rows = []
    # covariates collect per scene for quantile edges (from traces, once)
    scene_cov_values = {sc: defaultdict(list) for sc in SCENES}
    # matched workflow details for stratification: list of dicts
    matched = []  # may be large; written to D:

    for sc in SCENES:
        for seed in SEEDS:
            heft_map = classified[("heft", sc, seed)]
            tr = traces[(sc, seed)]
            tr_hashes = {L.exo_identity_hash(w): w for w in tr["workflows"]}
            first_arrival = min((w.get("arrival_slot") for w in tr["workflows"] if w.get("arrival_slot") is not None), default=None)
            # record covariates from traces once
            for w in tr["workflows"]:
                cov = L.workflow_covariates(w, float(tr.get("reference_frequency") or REF_FREQ))
                for k in ("deadline", "total_compute", "total_input_size", "deadline_over_seq_proxy", "create_time"):
                    if cov.get(k) is not None:
                        scene_cov_values[sc][k].append(float(cov[k]))
            for a in A_MODELS:
                a_map = classified[(a, sc, seed)]
                common = set(a_map) & set(heft_map)
                only_a = set(a_map) - set(heft_map)
                only_e = set(heft_map) - set(a_map)
                neither_adm = set(tr_hashes) - set(a_map) - set(heft_map)
                cells = L.empty_fourcell()
                xtab = Counter()
                for h in common:
                    cell = L.fourcell(a_map[h]["success"], heft_map[h]["success"])
                    L.add_fourcell(cells, cell)
                    xtab[(a_map[h]["class"]["class"], heft_map[h]["class"]["class"])] += 1
                    cov = a_map[h]["cov"]
                    matched.append({
                        "arm": a, "scenario": sc, "test_seed": seed, "hash": h,
                        "workflow_id": a_map[h]["workflow_id"],
                        "cell": cell,
                        "a_class": a_map[h]["class"]["class"],
                        "eft_class": heft_map[h]["class"]["class"],
                        **{k: cov.get(k) for k in (
                            "n_tasks", "n_edges", "total_compute", "total_input_size", "total_output_size",
                            "deadline", "create_time", "arrival_slot", "preferred_agent_id",
                            "seq_time_proxy_s", "deadline_over_seq_proxy",
                        )},
                    })
                ep_d = wsr_map[(a, sc, seed)] - wsr_map[("heft", sc, seed)]
                fourcell_episode.append({
                    "arm": a, "scenario": sc, "test_seed": seed,
                    **cells,
                    "n_common_admitted": len(common),
                    "n_admitted_Aonly": len(only_a),
                    "n_admitted_EFTonly": len(only_e),
                    "n_admitted_neither_but_in_trace": len(neither_adm),
                    "episode_WSR_diff_fraction": f"{ep_d.numerator}/{ep_d.denominator}",
                    "episode_WSR_diff_float": float(ep_d),
                    "first_arrival_slot": first_arrival,
                })
                key = (a, sc)
                if key not in fourcell_scene_arm:
                    fourcell_scene_arm[key] = L.empty_fourcell()
                    fourcell_scene_arm[key].update({"n_common_admitted": 0, "n_admitted_Aonly": 0, "n_admitted_EFTonly": 0, "n_admitted_neither_but_in_trace": 0})
                    outcome_xtab_scene_arm[key] = Counter()
                    admission_xtab[key] = Counter()
                for ck, cv in cells.items():
                    fourcell_scene_arm[key][ck] += cv
                fourcell_scene_arm[key]["n_common_admitted"] += len(common)
                fourcell_scene_arm[key]["n_admitted_Aonly"] += len(only_a)
                fourcell_scene_arm[key]["n_admitted_EFTonly"] += len(only_e)
                fourcell_scene_arm[key]["n_admitted_neither_but_in_trace"] += len(neither_adm)
                outcome_xtab_scene_arm[key].update(xtab)
                admission_xtab[key]["both"] += len(common)
                admission_xtab[key]["Aonly"] += len(only_a)
                admission_xtab[key]["EFTonly"] += len(only_e)
                admission_xtab[key]["neither_in_trace"] += len(neither_adm)

            # cross-seed on union of hashes that at least one A or heft admitted; typically all = trace set
            all_h = set(heft_map)
            for a in A_MODELS:
                all_h |= set(classified[(a, sc, seed)])
            for h in sorted(all_h):
                eft_cl = heft_map[h]["class"]["class"] if h in heft_map else None
                eft_ok = bool(heft_map[h]["success"]) if h in heft_map else None
                a_cls = {}
                a_ok = {}
                for a in A_MODELS:
                    if h in classified[(a, sc, seed)]:
                        a_cls[a] = classified[(a, sc, seed)][h]["class"]["class"]
                        a_ok[a] = bool(classified[(a, sc, seed)][h]["success"])
                    else:
                        a_cls[a] = None
                        a_ok[a] = None
                admitted_A = [a for a in A_MODELS if a_ok[a] is not None]
                n_A_success = sum(1 for a in admitted_A if a_ok[a])
                n_A_fail_ontime = sum(1 for a in admitted_A if a_ok[a] is False)
                row = {
                    "scenario": sc, "test_seed": seed, "hash": h,
                    "workflow_id": (heft_map[h]["workflow_id"] if h in heft_map else next(
                        (classified[(a, sc, seed)][h]["workflow_id"] for a in A_MODELS if h in classified[(a, sc, seed)]), None)),
                    "eft_admitted": h in heft_map,
                    "eft_class": eft_cl,
                    "eft_success": eft_ok,
                    "n_A_admitted": len(admitted_A),
                    "n_A_success": n_A_success,
                    "n_A_not_success": n_A_fail_ontime,
                    "all4_admitted": len(admitted_A) == 4 and h in heft_map,
                    "all4_success_eft_fail": len(admitted_A) == 4 and n_A_success == 4 and eft_ok is False,
                    "all4_fail_eft_success": len(admitted_A) == 4 and n_A_success == 0 and eft_ok is True,
                    "majority_A_fail_eft_success": len(admitted_A) == 4 and n_A_success <= 1 and eft_ok is True,
                    "split_A": len(admitted_A) == 4 and 0 < n_A_success < 4,
                }
                for a in A_MODELS:
                    row[f"{a}_class"] = a_cls[a]
                    row[f"{a}_success"] = a_ok[a]
                # attach a few covariates from heft or first A
                src = heft_map.get(h) or next((classified[(a, sc, seed)][h] for a in A_MODELS if h in classified[(a, sc, seed)]), None)
                if src:
                    for k in ("deadline", "total_compute", "total_input_size", "deadline_over_seq_proxy", "create_time", "arrival_slot", "preferred_agent_id", "n_tasks"):
                        row[k] = src["cov"].get(k)
                cross_seed_rows.append(row)

    # aggregate fourcell
    fourcell_agg = {}
    for (a, sc), d in fourcell_scene_arm.items():
        fourcell_agg.setdefault(a, {})[sc] = dict(d)
        fourcell_agg[a][sc]["net_Aonly_minus_EFTonly"] = d["Aonly"] - d["EFTonly"]
        fourcell_agg[a][sc]["note"] = "net workflow-count difference is not the official macro WSR difference"
    fourcell_Abar_scene = {}
    for sc in SCENES:
        acc = L.empty_fourcell()
        extra = Counter()
        for a in A_MODELS:
            d = fourcell_scene_arm[(a, sc)]
            for k in L.FOURCELLS:
                acc[k] += d[k]
            for k in ("n_common_admitted", "n_admitted_Aonly", "n_admitted_EFTonly", "n_admitted_neither_but_in_trace"):
                extra[k] += d[k]
        fourcell_Abar_scene[sc] = {**acc, **extra, "net_Aonly_minus_EFTonly": acc["Aonly"] - acc["EFTonly"],
                                   "note": "summed over A_s1-4; this pools training seeds as counts, not the official equal-weight macro"}

    xtab_out = {}
    for (a, sc), ctr in outcome_xtab_scene_arm.items():
        xtab_out.setdefault(a, {})[sc] = {f"{x}|{y}": n for (x, y), n in sorted(ctr.items())}

    # cross-seed aggregates by scene
    cross_agg = {}
    for sc in SCENES:
        rows = [r for r in cross_seed_rows if r["scenario"] == sc and r["all4_admitted"]]
        cross_agg[sc] = {
            "n_all4_common_workflows": len(rows),
            "all4_fail_eft_success": sum(1 for r in rows if r["all4_fail_eft_success"]),
            "all4_success_eft_fail": sum(1 for r in rows if r["all4_success_eft_fail"]),
            "majority_A_fail_eft_success_nA_le_1": sum(1 for r in rows if r["majority_A_fail_eft_success"]),
            "split_A": sum(1 for r in rows if r["split_A"]),
            "n_A_success_hist": dict(Counter(r["n_A_success"] for r in rows)),
            "both_all4_and_eft_success": sum(1 for r in rows if r["n_A_success"] == 4 and r["eft_success"]),
            "neither_all4_nor_eft_success": sum(1 for r in rows if r["n_A_success"] == 0 and r["eft_success"] is False),
        }

    print("STRATIFY", flush=True)
    # exploratory bins within scene, all bins reported
    edges = {}
    qs = (0.25, 0.5, 0.75)
    cov_keys = ("deadline", "total_compute", "total_input_size", "deadline_over_seq_proxy", "create_time")
    for sc in SCENES:
        edges[sc] = {k: L.quantile_edges(scene_cov_values[sc][k], qs) for k in cov_keys}

    def strat_report(rows, keys_fn):
        # rows are matched rows (one A vs EFT)
        buckets = defaultdict(lambda: L.empty_fourcell() | {"n": 0})
        for r in rows:
            b = keys_fn(r)
            buckets[b]["n"] += 1
            L.add_fourcell(buckets[b], r["cell"])
        out = {}
        for b, d in sorted(buckets.items(), key=lambda kv: str(kv[0])):
            out[b] = {**d, "net_Aonly_minus_EFTonly": d["Aonly"] - d["EFTonly"]}
        return out

    stratification = {}
    for a in A_MODELS:
        stratification[a] = {}
        for sc in SCENES:
            rows = [r for r in matched if r["arm"] == a and r["scenario"] == sc]
            sc_edges = edges[sc]
            stratification[a][sc] = {
                "quantile_edges": sc_edges,
                "by_deadline_quartile": strat_report(rows, lambda r, e=sc_edges: L.bucket(r.get("deadline"), e["deadline"])),
                "by_total_compute_quartile": strat_report(rows, lambda r, e=sc_edges: L.bucket(r.get("total_compute"), e["total_compute"])),
                "by_total_input_size_quartile": strat_report(rows, lambda r, e=sc_edges: L.bucket(r.get("total_input_size"), e["total_input_size"])),
                "by_deadline_over_seq_proxy_quartile": strat_report(rows, lambda r, e=sc_edges: L.bucket(r.get("deadline_over_seq_proxy"), e["deadline_over_seq_proxy"])),
                "by_create_time_quartile": strat_report(rows, lambda r, e=sc_edges: L.bucket(r.get("create_time"), e["create_time"])),
                "by_preferred_agent_id": strat_report(rows, lambda r: str(r.get("preferred_agent_id"))),
                "by_n_tasks": strat_report(rows, lambda r: str(r.get("n_tasks"))),
            }
    # cross-seed stratification: all4_fail_eft_success rates in each bin (exploratory)
    cross_strat = {}
    for sc in SCENES:
        rows = [r for r in cross_seed_rows if r["scenario"] == sc and r["all4_admitted"]]
        sc_edges = edges[sc]
        def rate_by(fn, rs=rows):
            bags = defaultdict(lambda: {"n": 0, "all4_fail_eft_success": 0, "all4_success_eft_fail": 0, "eft_success": 0, "all4_success": 0})
            for r in rs:
                b = fn(r)
                bags[b]["n"] += 1
                bags[b]["all4_fail_eft_success"] += int(r["all4_fail_eft_success"])
                bags[b]["all4_success_eft_fail"] += int(r["all4_success_eft_fail"])
                bags[b]["eft_success"] += int(bool(r["eft_success"]))
                bags[b]["all4_success"] += int(r["n_A_success"] == 4)
            return dict(sorted(bags.items(), key=lambda kv: str(kv[0])))
        cross_strat[sc] = {
            "quantile_edges": sc_edges,
            "by_deadline_quartile": rate_by(lambda r: L.bucket(r.get("deadline"), sc_edges["deadline"])),
            "by_total_compute_quartile": rate_by(lambda r: L.bucket(r.get("total_compute"), sc_edges["total_compute"])),
            "by_deadline_over_seq_proxy_quartile": rate_by(lambda r: L.bucket(r.get("deadline_over_seq_proxy"), sc_edges["deadline_over_seq_proxy"])),
            "by_create_time_quartile": rate_by(lambda r: L.bucket(r.get("create_time"), sc_edges["create_time"])),
            "by_preferred_agent_id": rate_by(lambda r: str(r.get("preferred_agent_id"))),
        }

    print("DIVERGENCE", flush=True)
    divergence_rows = []
    div_cov = Counter()
    div_missing_files = []
    for a in A_MODELS:
        for sc in SCENES:
            ev_a = jobs[f"{a}_{sc}"]["eval_dir"]
            ev_e = jobs[f"heft_{sc}"]["eval_dir"]
            for seed in SEEDS:
                acts_a, pa = load_seed_jsonl(ev_a, "actions", seed)
                acts_e, pe = load_seed_jsonl(ev_e, "actions", seed)
                dec_a, _ = load_seed_jsonl(ev_a, "decisions", seed)
                dec_e, _ = load_seed_jsonl(ev_e, "decisions", seed)
                asg_a, _ = load_seed_jsonl(ev_a, "assignments", seed)
                asg_e, _ = load_seed_jsonl(ev_e, "assignments", seed)
                exo_a = ev_a / f"exo_hashes_seed{seed}.json"
                exo_e = ev_e / f"exo_hashes_seed{seed}.json"
                if acts_a is None or acts_e is None:
                    div_missing_files.append({"arm": a, "scenario": sc, "test_seed": seed, "missing_actions": [str(pa) if acts_a is None else None, str(pe) if acts_e is None else None]})
                    continue
                fork = L.first_action_vector_fork(acts_a, acts_e)
                tr = traces[(sc, seed)]
                first_arrival = min((w.get("arrival_slot") for w in tr["workflows"] if w.get("arrival_slot") is not None), default=None)
                ann = L.annotate_fork_binding(fork, dec_a or [], dec_e or [], asg_a or [], asg_e or [], first_arrival)
                exo_match = None
                if exo_a.is_file() and exo_e.is_file():
                    ha = load_json(exo_a)
                    he = load_json(exo_e)
                    exo_match = (ha.get("trail_sha256") == he.get("trail_sha256"))
                ep_d = wsr_map[(a, sc, seed)] - wsr_map[("heft", sc, seed)]
                row = {
                    "arm": a, "scenario": sc, "test_seed": seed,
                    "first_action_fork_slot": ann.get("first_action_fork_slot"),
                    "identical_actions": ann.get("identical_on_common_slots"),
                    "n_common_slots": ann.get("n_common_slots"),
                    "n_slots_a": ann.get("n_slots_a"),
                    "n_slots_e": ann.get("n_slots_e"),
                    "differing_agents": ann.get("differing_agents"),
                    "n_differing_bound": ann.get("n_differing_bound"),
                    "n_differing_unbound": ann.get("n_differing_unbound"),
                    "fork_before_first_arrival": ann.get("fork_before_first_arrival"),
                    "first_arrival_slot": first_arrival,
                    "first_decision_record_fork_slot": ann.get("first_decision_record_fork_slot"),
                    "first_assignment_record_fork_slot": ann.get("first_assignment_record_fork_slot"),
                    "decision_fork_after_action_fork": ann.get("decision_fork_after_action_fork"),
                    "binding_note": ann.get("binding_note"),
                    "resource_state_observed": False,
                    "exo_trail_match": exo_match,
                    "episode_WSR_diff_float": float(ep_d),
                    "A_WSR": float(wsr_map[(a, sc, seed)]),
                    "EFT_WSR": float(wsr_map[("heft", sc, seed)]),
                }
                divergence_rows.append(row)
                if ann.get("identical_on_common_slots"):
                    div_cov["identical_action_vectors"] += 1
                else:
                    div_cov["action_vector_fork"] += 1
                    if ann.get("fork_before_first_arrival"):
                        div_cov["fork_before_first_arrival"] += 1
                    elif ann.get("fork_before_first_arrival") is False:
                        div_cov["fork_at_or_after_first_arrival"] += 1
                    if (ann.get("n_differing_unbound") or 0) > 0 and (ann.get("n_differing_bound") or 0) == 0:
                        div_cov["first_fork_all_differing_agents_unbound"] += 1
                    if (ann.get("n_differing_bound") or 0) > 0:
                        div_cov["first_fork_has_bound_differing_agent"] += 1
                    if ann.get("decision_fork_after_action_fork"):
                        div_cov["later_decision_record_fork"] += 1
                if exo_match is True:
                    div_cov["exo_trail_match"] += 1
                elif exo_match is False:
                    div_cov["exo_trail_mismatch"] += 1
            print(f"  DIVERGENCE_DONE {a} {sc}", flush=True)

    div_by = {}
    for a in A_MODELS:
        for sc in SCENES:
            rs = [r for r in divergence_rows if r["arm"] == a and r["scenario"] == sc]
            def sub(pred):
                xs = [r for r in rs if pred(r)]
                if not xs:
                    return {"n": 0, "mean_episode_WSR_diff": None}
                return {"n": len(xs), "mean_episode_WSR_diff": sum(r["episode_WSR_diff_float"] for r in xs) / len(xs)}
            slots = [r["first_action_fork_slot"] for r in rs if r["first_action_fork_slot"] is not None]
            div_by.setdefault(a, {})[sc] = {
                "n_episodes_compared": len(rs),
                "n_identical_actions": sum(1 for r in rs if r["identical_actions"]),
                "n_action_fork": sum(1 for r in rs if not r["identical_actions"]),
                "n_fork_before_first_arrival": sum(1 for r in rs if r["fork_before_first_arrival"] is True),
                "n_fork_at_or_after_first_arrival": sum(1 for r in rs if r["fork_before_first_arrival"] is False),
                "n_first_fork_all_unbound": sum(1 for r in rs if (r.get("n_differing_unbound") or 0) > 0 and (r.get("n_differing_bound") or 0) == 0),
                "n_first_fork_has_bound": sum(1 for r in rs if (r.get("n_differing_bound") or 0) > 0),
                "n_decision_fork_after_action_fork": sum(1 for r in rs if r.get("decision_fork_after_action_fork") is True),
                "n_exo_trail_match": sum(1 for r in rs if r.get("exo_trail_match") is True),
                "n_exo_trail_mismatch": sum(1 for r in rs if r.get("exo_trail_match") is False),
                "fork_slot_min": min(slots) if slots else None,
                "fork_slot_median": (sorted(slots)[len(slots)//2] if slots else None),
                "fork_slot_max": max(slots) if slots else None,
                "mean_WSR_diff_if_fork_before_arrival": sub(lambda r: r["fork_before_first_arrival"] is True),
                "mean_WSR_diff_if_fork_at_or_after_arrival": sub(lambda r: r["fork_before_first_arrival"] is False),
                "mean_WSR_diff_if_identical_actions": sub(lambda r: r["identical_actions"]),
                "note": "After the first action-vector fork the two arms are not in the same state; later placement or outcome correlations are not contemporaneous counterfactuals. Resource/queue state is not in the official logs.",
            }

    # same-state comparable bound forks: first action fork has a bound differing agent (prefix identical until that slot)
    comparable_bound = [r for r in divergence_rows if (r.get("n_differing_bound") or 0) > 0]
    print(f"COMPARABLE_BOUND_FIRST_FORK n={len(comparable_bound)} / {len(divergence_rows)}", flush=True)

    print("WRITE", flush=True)
    integrity = {
        "started_asia_shanghai": started,
        "wsr_mismatches_vs_t178_per_episode": len(wsr_mismatches),
        "wsr_mismatch_examples": wsr_mismatches[:10],
        "n_class_overlap": len(class_overlap),
        "n_identity_issues": len(identity_issues),
        "n_identity_workflow_id_disagree": n_identity_id_disagree,
        "n_eval_not_in_trace": n_eval_not_in_trace,
        "n_admission_gaps_episodes": len(admission_gaps),
        "n_episode_rows": len(episode_rows),
        "A_composite_ours": L.frac_json(A_comp),
        "A_composite_t178": official.get("A_composite"),
        "heft_composite_ours": L.frac_json(S.model_composite(episode_wsr["heft"], SEEDS)),
        "mean_d_heft_ours": L.frac_json(L.equal_mean(diffs["heft"])),
        "t178_heft_mean": official.get("tests", {}).get("heft", {}).get("mean"),
        "t178_verdict": official.get("verdict"),
        "ours_verdict_object": {
            "verdict": getattr(verdict, "verdict", None) or (verdict.get("verdict") if isinstance(verdict, dict) else str(verdict)),
            "raw": str(verdict),
        },
        "heft_ttest": {
            "t": heft_test.t_statistic if hasattr(heft_test, "t_statistic") else None,
            "p_one_sided": getattr(heft_test, "p_one_sided", None),
            "p_one_sided_sci": getattr(heft_test, "p_one_sided_sci", None),
            "mean": str(getattr(heft_test, "mean", "")),
            "df": getattr(heft_test, "df", None),
            "ci95_low": getattr(heft_test, "ci_low", None),
            "ci95_high": getattr(heft_test, "ci_high", None),
        },
        "scene_meta": scene_meta,
    }
    # primary_verdict structure - inspect if needed
    if hasattr(verdict, "__dict__"):
        integrity["ours_verdict_object"] = {k: (v if not isinstance(v, Fraction) else f"{v.numerator}/{v.denominator}") for k, v in vars(verdict).items()}
    elif isinstance(verdict, dict):
        integrity["ours_verdict_object"] = verdict

    counts_by_arm_scene = {}
    for arm in ALL_ARMS:
        counts_by_arm_scene[arm] = {}
        for sc in SCENES:
            rows = [count_map[(arm, sc, s)] for s in SEEDS]
            counts_by_arm_scene[arm][sc] = {
                "admitted": sum(r["admitted"] for r in rows),
                "success": sum(r["success"] for r in rows),
                "late": sum(r["late"] for r in rows),
                "failed": sum(r["failed"] for r in rows),
                "unfinished": sum(r["unfinished"] for r in rows),
                "macro_WSR": L.frac_json(scene_macro(arm, sc)),
                "pooled_WSR": L.frac_json(scene_pooled(arm, sc)),
            }

    summary = {
        "started_asia_shanghai": started,
        "finished_asia_shanghai": None,
        "official_head": OFFICIAL_SHA,
        "protocol": PROTOCOL_SHA,
        "verification": {
            "episode_WSR_mismatches_vs_t178": len(wsr_mismatches),
            "class_overlap_records": len(class_overlap),
            "identity_workflow_id_disagree": n_identity_id_disagree,
            "eval_not_in_trace": n_eval_not_in_trace,
            "admission_gap_episodes": len(admission_gaps),
            "A_composite": L.frac_json(A_comp),
            "heft_composite": L.frac_json(S.model_composite(episode_wsr["heft"], SEEDS)),
            "A_minus_heft_composite": L.frac_json(A_comp - S.model_composite(episode_wsr["heft"], SEEDS)),
            "mean_official_d_vs_heft": L.frac_json(L.equal_mean(diffs["heft"])),
            "heft_p_one_sided": getattr(heft_test, "p_one_sided", None),
            "t178_verdict": official.get("verdict"),
        },
        "composites": composites,
        "scene_contributions_to_official_mean_d_vs_heft": scene_contrib,
        "per_A_seed_scene_mean_episode_WSR_minus_heft": a_seed_scene_mean,
        "official_d_sign_counts_vs_each_baseline": block_signs,
        "scene_sign_counts_Abar_minus_heft": scene_signs,
        "per_A_scene_sign_counts": a_scene_signs,
        "counts_macro_vs_pooled": counts_by_arm_scene,
        "fourcell_by_A_and_scene": fourcell_agg,
        "fourcell_summed_over_A_by_scene": fourcell_Abar_scene,
        "outcome_xtab_A_class_vs_EFT_class": xtab_out,
        "cross_seed_agreement": cross_agg,
        "divergence_coverage_totals": dict(div_cov),
        "divergence_by_A_and_scene": div_by,
        "n_first_action_fork_with_bound_differing_agent": len(comparable_bound),
        "n_divergence_episodes": len(divergence_rows),
        "n_missing_action_logs": len(div_missing_files),
        "missing_fields": MISSING_FIELDS,
        "scene_meta": scene_meta,
        "identity_issue_kinds": dict(Counter(i["kind"] for i in identity_issues)),
    }

    # write large tables to D, compact to repo evidence
    dump(OUT_D / "INPUT_HASHES.json", hashes)
    dump(OUT_D / "INTEGRITY_RECOMPUTE.json", integrity)
    dump(OUT_D / "episode_wsr_table.json", episode_rows)
    dump(OUT_D / "fourcell_by_episode.json", fourcell_episode)
    dump(OUT_D / "fourcell_aggregate.json", {"by_A_scene": fourcell_agg, "summed_A_by_scene": fourcell_Abar_scene, "outcome_xtab": xtab_out, "admission_xtab": {f"{a}|{sc}": dict(c) for (a, sc), c in admission_xtab.items()}})
    dump(OUT_D / "stratification_full.json", {"per_A": stratification, "cross_seed": cross_strat, "note": "exploratory post-hoc bins; not confirmatory p-values"})
    dump(OUT_D / "cross_seed_agreement.json", {"rows_note": "full rows on D; aggregate in summary", "aggregate": cross_agg})
    # write cross_seed and matched as jsonl to keep size reasonable
    def write_jsonl(path, rows):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    write_jsonl(OUT_D / "matched_workflows.jsonl", matched)
    write_jsonl(OUT_D / "cross_seed_workflows.jsonl", cross_seed_rows)
    write_jsonl(OUT_D / "divergence_by_episode.jsonl", divergence_rows)
    dump(OUT_D / "divergence_coverage.json", {"totals": dict(div_cov), "by_A_scene": div_by, "missing_files": div_missing_files, "missing_fields": MISSING_FIELDS})
    dump(OUT_D / "identity_and_admission.json", {"issues_capped": identity_issues, "counts": dict(Counter(i["kind"] for i in identity_issues)), "n_workflow_id_disagree": n_identity_id_disagree, "n_eval_not_in_trace": n_eval_not_in_trace, "admission_gaps": admission_gaps, "class_overlap": class_overlap})
    dump(OUT_D / "SUMMARY.json", summary)

    # compact copies for the repo (no huge jsonl)
    dump(OUT_DOC / "INPUT_HASHES.json", hashes)
    dump(OUT_DOC / "SUMMARY.json", summary)
    dump(OUT_DOC / "INTEGRITY_RECOMPUTE.json", integrity)
    dump(OUT_DOC / "fourcell_aggregate.json", {"by_A_scene": fourcell_agg, "summed_A_by_scene": fourcell_Abar_scene, "outcome_xtab": xtab_out})
    dump(OUT_DOC / "stratification_full.json", {"per_A": stratification, "cross_seed": cross_strat, "note": "exploratory post-hoc bins; not confirmatory p-values"})
    dump(OUT_DOC / "divergence_coverage.json", {"totals": dict(div_cov), "by_A_scene": div_by, "n_missing_action_logs": len(div_missing_files), "missing_fields": MISSING_FIELDS})
    dump(OUT_DOC / "identity_and_admission.json", {"counts": dict(Counter(i["kind"] for i in identity_issues)), "n_workflow_id_disagree": n_identity_id_disagree, "n_eval_not_in_trace": n_eval_not_in_trace, "n_admission_gap_episodes": len(admission_gaps), "n_class_overlap": len(class_overlap), "class_overlap": class_overlap, "admission_gaps": admission_gaps})
    dump(OUT_DOC / "episode_wsr_table.json", episode_rows)
    dump(OUT_DOC / "DATA_POINTER.json", {
        "raw_full_tables": str(OUT_D),
        "matched_workflows_jsonl": str(OUT_D / "matched_workflows.jsonl"),
        "cross_seed_workflows_jsonl": str(OUT_D / "cross_seed_workflows.jsonl"),
        "divergence_by_episode_jsonl": str(OUT_D / "divergence_by_episode.jsonl"),
        "official_original_out": str(ORIG),
        "official_attempt2": r"D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2",
        "note": "Large raw eval artifacts remain on D:; this folder holds compact audit tables and hashes, not a second copy of all actions/exo logs.",
    })

    finished = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["finished_asia_shanghai"] = finished
    dump(OUT_D / "SUMMARY.json", summary)
    dump(OUT_DOC / "SUMMARY.json", summary)
    print(f"T180U_DIAG_DONE {finished} elapsed_s={time.time()-t0:.1f}", flush=True)
    print("A_COMPOSITE", L.frac_json(A_comp), "HEFT", L.frac_json(S.model_composite(episode_wsr['heft'], SEEDS)), "mismatches", len(wsr_mismatches), "id_disagree", n_identity_id_disagree, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

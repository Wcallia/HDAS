"""Calibrate a formal configuration on independent development trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from math import ceil
from multiprocessing import get_context
from pathlib import Path
import traceback

import numpy as np
import torch

from .archive import Archive, write_json, write_trace
from .environment import Objective
from .experiment import _fit, _git_commit, _load, _now, _validate_config
from .learning import Learning
from .runner import run_trajectory
from .scenario import REGIMES, STRUCTURES, Scenario, make_trace, trace_seed
from .versions import Control


PLAN = {
    "anchor_requests": 112,
    "anchor_profiles": 12,
    "deadline_candidates": [1.5, 2.0, 2.5, 3.5, 5.0, 7.0],
    "deadline_target_stable_on_time": 0.50,
    "arrival_step_candidates": [1.25, 4 / 3, 1.5],
    "target_arrival_rate_ratio": 1.2 / 0.9,
    "link_step_candidates": [0.4, 0.5, 0.6, 0.7, 0.8],
    "horizon_probe_requests": 144,
    "horizon_candidates": [144, 168, 192, 216, 240],
    "horizon_quantile": 0.10,
    "horizon_target_dispatches_after_change": 512 + 64,
    "residence_penalty_target": 0.05,
    "transfer_penalty_target": 0.02,
    "miss_penalty_target": 0.10,
    "offline_profiles": [
        {"updates": 8, "events": 512, "lr": 3e-4, "knowledge": 0.02},
        {"updates": 16, "events": 512, "lr": 3e-4, "knowledge": 0.02},
        {"updates": 16, "events": 512, "lr": 1e-4, "knowledge": 0.02},
    ],
    "estimator_candidates": [0.1, 0.2, 0.4],
    "quality_windows": [24, 32, 48],
    "quality_min_expected_successes": 3,
    "quality_alert_target": 0.20,
    "quality_strike_candidates": [2, 3, 4],
    "budget_margin": 1.5,
    "online_batch": 64,
    "online_epochs": 2,
    "publication_events": 64,
    "runtime_probe_settings": [
        {"events": 128, "lr": 1e-5}, {"events": 256, "lr": 1e-4}, {"events": 512, "lr": 3e-4},
    ],
}


def _profile(i, regime, **kwargs):
    return Scenario((8, 14, 20)[i % 3], (4, 8)[i % 2], STRUCTURES[(i // 3 + i) % 3],
                    (0.6, 0.9, 1.2)[(i // 2 + i // 3) % 3], regime, **kwargs)


def _scenarios(per_regime, **kwargs):
    return [_profile(index * per_regime + i, regime, **kwargs)
            for index, regime in enumerate(REGIMES) for i in range(per_regime)]


def _observe_log(path, trace):
    transfer = np.zeros(len(trace.requests))
    predictions = {}
    execution_error, wire_durations, edge_compute = [], [], []
    dispatches_after_change = 0
    with gzip.open(path / "decisions.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["type"] == "dispatch":
                request, task, node = record["action"]
                dispatches_after_change += record["decision_time_s"] >= trace.change_time
                predictions[request, task, node, record["decision_time_s"]] = (
                    record["pair_features"][record["action_index"]][0] * trace.requests[request].reference_seconds
                )
            for job in record["feedback"]["execution"]:
                index = job["request"]
                wire = job["wire_seconds"]
                compute = job["compute_end"] - job["compute_start"]
                transfer[index] += job["wire_kb"] / trace.requests[index].payload_kb
                if wire > 0:
                    wire_durations.append(wire)
                if trace.nodes[job["node"]].kind == "edge":
                    edge_compute.append(compute)
                estimate = predictions[index, job["task"], job["node"], job["start"]]
                execution_error.append(abs(estimate / compute - 1))
    return {"transfer": transfer.tolist(), "dispatches_after_change": dispatches_after_change,
            "median_wire_s": float(np.median(wire_durations)) if wire_durations else None,
            "median_edge_compute_s": float(np.median(edge_compute)) if edge_compute else None,
            "mean_absolute_relative_compute_error": float(np.mean(execution_error))}


def _trial(task):
    index, scenario, seed, directory, method, checkpoint, config = task
    torch.set_num_threads(1)
    trace = make_trace(scenario, seed, "development")
    model = _load(checkpoint) if checkpoint is not None else None
    archive = Archive(directory / f"world_{index:03d}")
    try:
        write_trace(archive.directory / "trace.jsonl.gz", trace)
        run = run_trajectory(
            trace, method, model, Objective(**config["objective"]), archive=archive,
            control=Control(**config["control"]) if "control" in config else None,
            learning=Learning(**config["online_learning"]) if "online_learning" in config else None,
            estimator_alpha=config.get("estimator_alpha", 0.2),
        )
        archive.complete(run)
    finally:
        archive.close()
    row = {"index": index, "seed": seed, "scenario": asdict(scenario),
           "on_time_rate": sum(r.status == "on_time" for r in run.results) / len(trace.requests),
           "outcomes": [r.status == "on_time" for r in sorted(run.results, key=lambda r: (r.terminal, r.request))],
           "residence": [r.residence / trace.requests[r.request].reference_seconds for r in run.results],
           "miss_residence": [r.residence / trace.requests[r.request].reference_seconds
                              for r in run.results if r.status != "on_time"],
           "decision_max_ms": max(run.decision_ms),
           "versions": run.versions, "hard_violations": run.hard_violations,
           **_observe_log(archive.directory, trace)}
    write_json(archive.directory / "calibration_metrics.json", row)
    return row


def _rounds(pool, root, label, scenarios, master, stage, config, method="Fixed EFT", checkpoint=None):
    directory = root / label
    directory.mkdir()
    jobs = [(i, scenario, trace_seed(master, "development", stage, i), directory, method,
             checkpoint, config) for i, scenario in enumerate(scenarios)]
    results = list(pool.map(_trial, jobs))
    print(f"{label}: {len(results)} development trajectories", flush=True)
    return results


def _reward(rows):
    residence = float(np.median([value for row in rows for value in row["residence"]]))
    transfer = float(np.median([value for row in rows for value in row["transfer"]]))
    missed_time = [value for row in rows for value in row["miss_residence"]]
    missed = float(np.median(missed_time)) if missed_time else residence
    residence_weight = PLAN["residence_penalty_target"] / max(residence, 1e-6)
    transfer_weight = PLAN["transfer_penalty_target"] / max(transfer, 1e-3)
    miss_weight = max(0.01, PLAN["miss_penalty_target"] - missed * residence_weight)
    return {"residence": round(residence_weight, 6), "transfer": round(transfer_weight, 6),
            "failure": round(miss_weight, 6)}, {
                "median_normalized_residence": residence, "median_normalized_transfer": transfer,
                "median_normalized_residence_for_misses": missed,
            }


def _quality(rows):
    median_rate = float(np.median([row["on_time_rate"] for row in rows]))
    window = next((width for width in PLAN["quality_windows"]
                   if width * median_rate >= PLAN["quality_min_expected_successes"]), PLAN["quality_windows"][-1])
    rates = [
        [float(np.mean(outcomes[i:i + window])) for i in range(0, len(outcomes) - window + 1, window)]
        for outcomes in [row["outcomes"] for row in rows]
    ]
    floor = max(1 / window, float(np.quantile([value for row in rates for value in row], 0.10)))
    runs = []
    for row in rates:
        longest = count = 0
        for value in row:
            count = count + 1 if value < floor else 0
            longest = max(longest, count)
        runs.append(longest)
    alert = {strikes: float(np.mean([length >= strikes for length in runs]))
             for strikes in PLAN["quality_strike_candidates"]}
    strikes = next((key for key, rate in alert.items() if rate <= PLAN["quality_alert_target"]),
                   PLAN["quality_strike_candidates"][-1])
    return window, floor, strikes, {"state_update_median_on_time": median_rate, "alert_fraction": alert}


def _fit_task(task):
    config, path = task
    torch.set_num_threads(1)
    return _fit(config, "full", path)


def _ceil_to(number, unit):
    return ceil(number / unit) * unit


def calibrate(root, master, workers):
    commit = _git_commit()
    root.mkdir(parents=True)
    plan = dict(PLAN, seed=master, workers=workers, git_commit=commit, start_utc=_now(),
                official_primary="Online H-DAS minus State Update, mean trajectory on-time rate",
                official_n_per_regime=20, official_bootstrap_draws=5000, official_trace_role="test")
    write_json(root / "plan.json", plan)
    indicators = {"start_utc": _now(), "git_commit": commit, "status": "running"}
    write_json(root / "manifest.json", indicators)
    zero = {"objective": asdict(Objective(0.0, 0.0, 0.0))}
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            anchors = [_profile(i, "stable", requests=PLAN["anchor_requests"], deadline_multiple=1)
                       for i in range(PLAN["anchor_profiles"])]
            deadline_results = {}
            for multiple in PLAN["deadline_candidates"]:
                band = [replace(scenario, deadline_multiple=multiple) for scenario in anchors]
                deadline_results[multiple] = _rounds(pool, root, f"deadline_{multiple:g}", band, master, 10, zero)
            deadline_rates = {key: float(np.mean([row["on_time_rate"] for row in rows]))
                              for key, rows in deadline_results.items()}
            deadline = min(deadline_rates,
                           key=lambda key: (abs(deadline_rates[key] - PLAN["deadline_target_stable_on_time"]), key))
            base_rows = deadline_results[deadline]

            arrival_results = {}
            for rate in PLAN["arrival_step_candidates"]:
                ratios = []
                for index, example in enumerate(anchors):
                    seed = trace_seed(master, "development", 11, index)
                    base = make_trace(example, seed, "development")
                    changed = make_trace(replace(example, regime="load_step", arrival_step=rate), seed, "development")
                    start = PLAN["anchor_requests"] // 3 - 1
                    span = lambda trace: trace.requests[-1].arrival - trace.requests[start].arrival
                    ratios.append(span(base) / span(changed))
                arrival_results[rate] = float(np.median(ratios))
            arrival_step = min(arrival_results,
                               key=lambda key: abs(arrival_results[key] - PLAN["target_arrival_rate_ratio"]))
            wire_mid = float(np.median([row["median_wire_s"] for row in base_rows if row["median_wire_s"] is not None]))
            edge_mid = float(np.median([row["median_edge_compute_s"] for row in base_rows]))
            comparable_penalty = edge_mid * (1 / 0.7 - 1)
            link_step = min(PLAN["link_step_candidates"],
                            key=lambda rate: abs(wire_mid * (1 / rate - 1) - comparable_penalty))

            horizon = _scenarios(3, requests=PLAN["horizon_probe_requests"], deadline_multiple=deadline,
                                 arrival_step=arrival_step, link_step=link_step)
            horizon_log = _rounds(pool, root, "horizon_calibration", horizon, master, 12, zero)
            low_count = float(np.quantile([row["dispatches_after_change"] for row in horizon_log],
                                         PLAN["horizon_quantile"]))
            delivered = PLAN["horizon_target_dispatches_after_change"]
            requests = next((size for size in PLAN["horizon_candidates"]
                             if low_count * size / PLAN["horizon_probe_requests"] >= delivered),
                            PLAN["horizon_candidates"][-1])
            objective, scales = _reward(horizon_log)
            config = {"mode": "test", "seed": master, "design": "balanced", "trajectories_per_regime": 20,
                      "bootstrap_draws": plan["official_bootstrap_draws"], "objective": objective,
                      "scenario": {"requests": requests, "deadline_multiple": deadline,
                                   "arrival_step": arrival_step, "link_step": link_step}}
            indicators["environment"] = {
                "deadline_fixed_eft_means": deadline_rates, "arrival_realized_ratios": arrival_results,
                "median_wire_s": wire_mid, "median_edge_compute_s": edge_mid,
                "target_wire_increase_s": comparable_penalty, "dispatch_count_lower_decile": low_count,
                **scales, **config["scenario"], "objective": objective,
            }
            write_json(root / "calibration_progress.json", indicators)

            profiles = []
            offline_root = root / "offline_candidates"
            offline_root.mkdir()
            for index, option in enumerate(PLAN["offline_profiles"]):
                settings = dict(config, offline_updates=option["updates"], offline_events=option["events"],
                                offline_learning={"lr": option["lr"], "epochs": 2, "batch_size": 64,
                                                  "knowledge_weight": option["knowledge"]})
                profiles.append((settings, offline_root / f"profile_{index}"))
            checkpoints = list(pool.map(_fit_task, profiles))
            rankings = []
            comparisons = _scenarios(2, **config["scenario"])
            for index, (path, digest) in enumerate(checkpoints):
                logs = _rounds(pool, root, f"offline_profile_{index}", comparisons, master, 13, config,
                               "State Update", path)
                rankings.append({"index": index, "mean_on_time_rate": float(np.mean([r["on_time_rate"] for r in logs])),
                                 "parameter_sha256": digest, "profile": PLAN["offline_profiles"][index]})
            chosen = max(rankings, key=lambda row: (row["mean_on_time_rate"], -row["index"]))
            index = chosen["index"]
            config = profiles[index][0]
            model = checkpoints[index][0]
            indicators["offline"] = {"rankings": rankings, "selected": index}

            estimator_trials = {}
            indicators["estimator"] = {}
            for alpha in PLAN["estimator_candidates"]:
                trial = dict(config, estimator_alpha=alpha)
                logs = _rounds(pool, root, f"estimator_{alpha:g}", comparisons, master, 14, trial,
                               "State Update", model)
                estimator_trials[alpha] = logs
                indicators["estimator"][alpha] = float(np.mean([r["mean_absolute_relative_compute_error"] for r in logs]))
            alpha = min(indicators["estimator"], key=indicators["estimator"].get)
            config["estimator_alpha"] = alpha
            quality_window, quality_floor, quality_strikes, quality = _quality(estimator_trials[alpha])
            indicators["quality"] = quality
            control = Control(2500, 120000, quality_floor, quality_window, quality_strikes,
                              ceil((1 / 0.01) / 2), PLAN["publication_events"])
            learning = Learning(1e-4, PLAN["online_epochs"], PLAN["online_batch"],
                                config["offline_learning"]["knowledge_weight"])
            config.update(control=asdict(control), online_learning=asdict(learning))
            write_json(root / "calibration_progress.json", indicators)

            profiles = _scenarios(3, **config["scenario"])
            settings = PLAN["runtime_probe_settings"]
            tasks = []
            runtime_root = root / "runtime_calibration"
            runtime_root.mkdir()
            for i, scenario in enumerate(profiles):
                option = settings[i % len(settings)]
                temporary = dict(config, control=asdict(replace(control, update_events=option["events"])),
                                 online_learning=asdict(replace(learning, lr=option["lr"])))
                tasks.append((i, scenario, trace_seed(master, "development", 15, i), runtime_root,
                              "Online H-DAS", model, temporary))
            runtime = list(pool.map(_trial, tasks))
            attempts = [record for row in runtime for record in row["versions"]
                        if record["action"] in ("activated", "rejected")]
            if not attempts or sum(row["hard_violations"] for row in runtime):
                raise RuntimeError("Runtime calibration needs candidate measurements and zero hard violations")
            max_decision = max(max(row["decision_max_ms"] for row in runtime),
                               max((record.get("decision_max_ms", 0) for record in attempts), default=0))
            max_update = max(record["update_ms"] for record in attempts)
            margin = PLAN["budget_margin"]
            control = replace(control, decision_ms=max(20, _ceil_to(margin * max_decision, 5)),
                              update_ms=max(1000, _ceil_to(margin * max_update, 500)))
            config["control"] = asdict(control)
            indicators["runtime"] = {
                "trajectories": len(runtime), "candidate_attempts": len(attempts),
                "activated": sum(record["action"] == "activated" for record in attempts),
                "max_decision_ms": max_decision, "max_update_ms": max_update, "control": asdict(control),
                "online_learning": asdict(learning),
            }
            print(f"runtime_calibration: {len(runtime)} development trajectories, {len(attempts)} candidates",
                  flush=True)
        _validate_config(config)
        frozen = root / "formal_frozen.json"
        write_json(frozen, config)
        indicators["formal_config_sha256"] = hashlib.sha256(frozen.read_bytes()).hexdigest()
        indicators["status"] = "complete"
        print(f"Frozen configuration: {indicators['formal_config_sha256']}", flush=True)
    except BaseException:
        indicators["status"] = "failed"
        (root / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        indicators["end_utc"] = _now()
        write_json(root / "manifest.json", indicators)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7010201)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    calibrate(args.output.resolve(), args.seed, args.workers)


if __name__ == "__main__":
    main()

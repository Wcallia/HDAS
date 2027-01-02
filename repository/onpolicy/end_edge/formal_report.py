"""Validate a frozen formal cohort and export compact report data and figures."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


MAIN = ("Fixed EFT", "Frozen H-DAS", "State Update", "Online H-DAS")
REGIMES = ("stable", "load_step", "capacity_drop", "link_shift", "joint")
REGIME_LABELS = ("Stable", "Load step", "Capacity drop", "Link cost shift", "Joint change")
WINDOWS = ("before", "early", "after")
COLORS = ("#59667A", "#668740", "#267A9A", "#A44736")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _interval(records, variant, reference, metric="on_time_rate", window="full"):
    return next(row for row in records if (row["variant"], row["reference"], row["metric"], row["window"])
                == (variant, reference, metric, window))


def _runtime_stats(versions):
    outcomes = Counter()
    reasons = Counter()
    worlds_activated = 0
    for logs in versions:
        local = Counter(event["action"] for event in logs)
        outcomes.update(local)
        worlds_activated += local["activated"] > 0
        for event in logs:
            if event["action"] == "rejected":
                reasons.update(event["reasons"])
    assert outcomes["submitted"] == outcomes["activated"] + outcomes["rejected"]
    return {"outcomes": dict(outcomes), "reasons": dict(reasons), "worlds_activated": worlds_activated}


def export(run, calibration, destination):
    manifest = _read(run / "manifest.json")
    dev = _read(calibration / "manifest.json")
    plan = _read(calibration / "plan.json")
    config = _read(run / "config.json")
    summary = _read(run / "summary.json")
    worlds = _read(run / "paired_trajectories.json")
    digest = hashlib.sha256((run / "config.json").read_bytes()).hexdigest()
    assert digest == dev["formal_config_sha256"], "Run configuration differs from the frozen configuration"
    assert manifest["status"] == "complete" and manifest["mode"] == "test"
    assert dev["status"] == "complete" and manifest["seed"] == plan["seed"]
    assert manifest["git_commit"] == dev["git_commit"]
    selected = dev["offline"]["rankings"][dev["offline"]["selected"]]
    assert manifest["initial_checkpoints"]["full"]["parameter_sha256"] == selected["parameter_sha256"]
    assert len(worlds) == manifest["planned_worlds"] == manifest["completed_worlds"]
    assert dev["end_utc"] <= manifest["start_utc"], "Test began before calibration was complete"
    counts = Counter(world["regime"] for world in worlds)
    assert counts == dict.fromkeys(REGIMES, config["trajectories_per_regime"])
    seeds = [tuple(world["seed"]) for world in worlds]
    stages = ("deadline_*", "horizon_calibration", "offline_profile_*", "estimator_*", "runtime_calibration")
    dev_seeds = set()
    for stage in stages:
        for path in calibration.glob(f"{stage}/world_*/calibration_metrics.json"):
            dev_seeds.add(tuple(_read(path)["seed"]))
    assert len(set(seeds)) == len(seeds)
    assert all(seed[1] == 4 for seed in seeds) and all(seed[1] == 2 for seed in dev_seeds)
    assert not set(seeds) & dev_seeds

    variants = tuple(worlds[0]["methods"])
    total = {name: {"requests": 0, "on_time": 0, "timeouts": 0, "failed": 0,
                    "decisions": 0, "budget_breaches": 0, "hard_violations": 0} for name in variants}
    windows = {name: [0, 0] for name in WINDOWS}
    ledgers = {name: [] for name in variants}
    difference_worlds = 0
    comparisons = []
    profiles = {field: Counter() for field in ("tasks", "nodes", "structure", "load")}
    strata = {regime: {name: [0, 0] for name in variants} for regime in REGIMES}
    for world in worlds:
        index = world["index"]
        case = run / "worlds" / f"world_{index:04d}"
        for field, counts_by_value in profiles.items():
            counts_by_value[world["scenario"][field]] += 1
        with gzip.open(case / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
            trace = json.load(stream)
        assert trace["role"] == "test" and trace["seed"] == world["seed"]
        identity = [(request["id"], request["arrive_s"], request["deadline_s"]) for request in trace["requests"]]
        reference = None
        for name in variants:
            path = case / name.lower().replace(" ", "_")
            requests = _read(path / "requests.json")
            assert [(r["request"], r["arrival"], r["deadline"]) for r in requests] == identity, (index, name)
            outcomes = [r["status"] for r in requests]
            on_time = outcomes.count("on_time")
            misses = outcomes.count("timeout")
            failures = outcomes.count("failed")
            assert on_time + misses + failures == len(requests)
            assert all(r["arrival"] <= r["terminal"] <= r["deadline"] for r in requests)
            recorded = world["methods"][name]["full"]
            assert len(identity) == recorded["requests"] and on_time / len(identity) == recorded["on_time_rate"]
            sums = total[name]
            sums["requests"] += len(requests)
            sums["on_time"] += on_time
            sums["timeouts"] += misses
            sums["failed"] += failures
            sums["decisions"] += recorded["decision_events"]
            sums["budget_breaches"] += recorded["decision_budget_breaches"]
            sums["hard_violations"] += recorded["hard_violations"]
            stratum = strata[world["regime"]][name]
            stratum[0] += on_time
            stratum[1] += len(requests)
            ledgers[name].append(_read(path / "versions.json"))
            if name == "State Update":
                reference = outcomes
            if name == "Online H-DAS":
                difference_worlds += outcomes != reference
                for window in WINDOWS:
                    metrics = world["methods"][name][window]
                    windows[window][0] += round(metrics["on_time_rate"] * metrics["requests"])
                    windows[window][1] += metrics["requests"]
        comparisons.append({"world": index, "seed": world["seed"], "regime": world["regime"],
                            "scenario": world["scenario"],
                            "online_minus_state_on_time": world["methods"]["Online H-DAS"]["full"]["on_time_rate"]
                            - world["methods"]["State Update"]["full"]["on_time_rate"]})
    result = {
        "manifest": manifest, "calibration": dev, "plan": plan, "config": config,
        "cohort": dict(counts), "profiles": profiles, "request_counts": total, "stratum_counts": strata,
        "windows": windows, "runtime": {key: _runtime_stats(value) for key, value in ledgers.items()},
        "outcome_difference_worlds": difference_worlds, "development_trace_seeds_checked": len(dev_seeds),
        "mean_metrics": summary["all"]["means"],
        "primary_effect_by_regime": {
            label: _interval(summary[label]["paired"], "Online H-DAS", "State Update")
            for label in ("all", *REGIMES)
        },
        "main_and_variant_effects": [entry for entry in summary["all"]["paired"]
                                    if entry["window"] == "full" or entry["metric"] == "on_time_rate"],
        "trajectory_effects": comparisons,
    }
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "formal_key_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _effect_plot(labels, intervals, path, xlabel):
    color = "#267A9A"
    positions = np.arange(len(labels))
    means = [100 * item["delta"] for item in intervals]
    lows, highs = ([100 * item["ci95"][side] for item in intervals] for side in (0, 1))
    fig, ax = plt.subplots(figsize=(6.0, 0.48 * len(labels) + 0.95), layout="constrained")
    for i, (low, high, mean) in enumerate(zip(lows, highs, means)):
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter(mean, i, color="#A44736" if i == 0 else color, zorder=3)
    ax.axvline(0, color="#657180", linestyle="--", linewidth=1)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune="both"))
    ax.grid(axis="x", alpha=0.15)
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def figures(result, destination):
    path = destination / "figures"
    path.mkdir()
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    rates = result["mean_metrics"]
    fig, ax = plt.subplots(figsize=(6.0, 3.25), layout="constrained")
    positions = np.arange(3)
    for index, method in enumerate(MAIN):
        values = [rates[method][window]["on_time_rate"]["mean"] for window in WINDOWS]
        ax.bar(positions + (index - 1.5) * 0.19, values, label=method, color=COLORS[index], width=0.18)
    ax.set_xticks(positions, ["Before", "Early change", "After"])
    ax.set_ylabel("On-time deliveries")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.26), ncols=2, frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(path / "formal_windows.png", dpi=220)
    plt.close(fig)
    regime_effects = result["primary_effect_by_regime"]
    groups = ("all", *REGIMES)
    titles = ("All worlds", *REGIME_LABELS)
    labels = [f"{title} ({regime_effects[key]['n_pairs']})" for title, key in zip(titles, groups)]
    _effect_plot(labels, [regime_effects[key] for key in groups], path / "formal_primary_effect.png",
                 "Online H-DAS minus State Update (pp)")
    variants = [name for name in rates if name not in MAIN]
    variant_effects = [_interval(result["main_and_variant_effects"], name, "Online H-DAS") for name in variants]
    _effect_plot(variants, variant_effects, path / "formal_variants.png", "Variant minus Online H-DAS (pp)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = export(args.run, args.calibration, args.output)
    figures(results, args.output)
    print(f"Verified {sum(results['cohort'].values())} paired trajectories and "
          f"{sum(record['requests'] for record in results['request_counts'].values())} request settlements.")

"""Request-window metrics and trajectory-level paired bootstrap."""

import numpy as np


WINDOWS = ("full", "before", "early", "after")


def _percentile(values, level):
    return float(np.percentile(values, level)) if len(values) else None


def trajectory_metrics(trace, run):
    windows = {}
    for window in WINDOWS:
        results = [result for result in run.results
                   if window == "full" or trace.window(result.arrival) == window]
        on_time = [result for result in results if result.status == "on_time"]
        latencies = [result.residence for result in results]
        count = len(results)
        windows[window] = {
            "requests": count,
            "on_time_rate": len(on_time) / count if count else None,
            "failure_rate": 1 - len(on_time) / count if count else None,
            "execution_failure_rate": sum(r.status == "failed" for r in results) / count if count else None,
            "delivery_p95_s": _percentile([r.residence for r in on_time], 95),
            "residence_mean_s": float(np.mean(latencies)) if count else None,
            "residence_total_s": float(sum(latencies)),
        }
    counts = {kind: sum(event["action"] == kind for event in run.versions)
              for kind in ("submitted", "activated", "rejected", "rollback", "fallback_to_eft")}
    updates = [evt for evt in run.versions if evt["action"] in ("activated", "rejected")]
    slots = sum(node.slots for node in trace.nodes)
    windows["full"].update({
        "utilization": sum(run.busy_seconds) / (run.seconds * slots) if run.seconds else None,
        "decision_p95_ms": _percentile(run.decision_ms, 95),
        "decision_max_ms": max(run.decision_ms, default=None),
        "update_p95_ms": _percentile([evt["ppo_ms"] for evt in updates if "ppo_ms" in evt], 95),
        "candidate_total_p95_ms": _percentile([evt["update_ms"] for evt in updates], 95),
        "candidate_reject_rate": counts["rejected"] / len(updates) if updates else None,
        "candidates": counts["submitted"], "switches": counts["activated"],
        "rollbacks": counts["rollback"], "eft_fallbacks": counts["fallback_to_eft"],
        "hard_violations": run.hard_violations, "decision_budget_breaches": run.budget_breaches,
        "decision_events": len(run.decision_ms), "wait_events": run.wait_events,
        "total_reward": run.total_reward,
    })
    return windows


def pair_interval(paired, *, seed, draws):
    """Input rows are (regime, candidate metric, reference metric)."""
    observed = [(stratum, a - b) for stratum, a, b in paired if a is not None and b is not None]
    if not observed:
        return {"n_pairs": 0, "delta": None, "ci95": None}
    differences = np.asarray([value for _, value in observed])
    mean = float(differences.mean())
    if len(observed) < 2:
        return {"n_pairs": len(observed), "delta": mean, "ci95": None}
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros(draws)
    for stratum in sorted({key for key, _ in observed}):
        values = np.asarray([value for key, value in observed if key == stratum])
        samples = rng.integers(0, len(values), size=(draws, len(values)))
        bootstrap += values[samples].sum(axis=1)
    bootstrap /= len(differences)
    return {"n_pairs": len(observed), "delta": mean,
            "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist()}


def summarize(worlds, comparisons, *, seed, draws):
    cases = [("all", worlds)]
    cases += [(regime, [world for world in worlds if world["regime"] == regime])
              for regime in sorted({world["regime"] for world in worlds})]
    summary = {}
    for case, subset in cases:
        names = tuple(subset[0]["methods"])
        means = {}
        for name in names:
            means[name] = {}
            for window in WINDOWS:
                rows = [world["methods"][name][window] for world in subset]
                means[name][window] = {
                    metric: {
                        "mean": float(np.mean(values)) if values else None,
                        "n_trajectories": len(values),
                    }
                    for metric in rows[0]
                    for values in [[row[metric] for row in rows if row[metric] is not None]]
                }
        pairs = []
        for variant, reference in comparisons:
            for window in WINDOWS:
                for metric in means[reference][window]:
                    if metric == "requests":
                        continue
                    paired = [(world["regime"], world["methods"][variant][window][metric],
                               world["methods"][reference][window][metric]) for world in subset]
                    pairs.append({"variant": variant, "reference": reference, "window": window,
                                  "metric": metric, **pair_interval(paired, seed=seed, draws=draws)})
        summary[case] = {"trajectories": len(subset), "means": means, "paired": pairs}
    return summary

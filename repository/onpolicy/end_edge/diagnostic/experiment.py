"""Run the preplanned five-arm H-DAS diagnostic, with no training or updates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import traceback

import networkx as nx
import numpy as np
import torch

from ..archive import write_json, write_trace
from ..experiment import _git_commit, _load, _now
from ..policy import parameter_hash
from ..scenario import REGIMES, STRUCTURES, Scenario, make_trace, trace_seed
from ..statistics import WINDOWS, pair_interval
from .rollout import CANDIDATE_BINS, GROUPS, parity, run_group, zero_residual_copy


MASTER_SEED = 7010202
SEED_STAGE = 20
PER_REGIME = 4
CONTRASTS = (
    ("sample_eft", "A2", "A1"),
    ("residual_when_sampling", "A4", "A2"),
    ("sample_trained", "A4", "A5"),
    ("residual_when_greedy", "A5", "A3"),
    ("trained_vs_fixed", "A4", "A1"),
    ("actor_equivalence", "A3", "A1"),
)


def _load_frozen(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["mode"] != "test":
        raise ValueError("Provide the original completed formal run")
    config_path = source / "config.json"
    config_bytes = config_path.read_bytes()
    frozen_file = Path(__file__).resolve().parents[1] / "formal" / "hdas_20270101_r01.json"
    if config_bytes != frozen_file.read_bytes():
        raise ValueError("Formal-run config is different from the versioned frozen config")
    entry = manifest["initial_checkpoints"]["full"]
    checkpoint = (source / entry["file"]).resolve()
    checkpoint.relative_to(source.resolve())
    return json.loads(config_bytes), checkpoint, {
        "run_id": manifest["run_id"], "git_commit": manifest["git_commit"], "checkpoint": entry["file"],
        "parameter_sha256": entry["parameter_sha256"],
        "checkpoint_file_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "frozen_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }


def _design(config):
    for regime_index, regime in enumerate(REGIMES):
        for repeat in range(PER_REGIME):
            index = regime_index * PER_REGIME + repeat
            scenario = Scenario(
                (8, 14, 20)[(repeat + regime_index) % 3],
                (4, 8)[(repeat + regime_index) % 2],
                STRUCTURES[(repeat + 2 * regime_index) % 3],
                (0.6, 0.9, 1.2)[(2 * repeat + regime_index) % 3],
                regime, **config["scenario"],
            )
            yield index, scenario, trace_seed(MASTER_SEED, "development", SEED_STAGE, index)


def _world(task):
    index, scenario, seed, checkpoint, expected, root = task
    torch.set_num_threads(1)
    model = _load(checkpoint)
    if parameter_hash(model) != expected or not model.use_prior:
        raise ValueError("The original full EFT-guided checkpoint is required")
    zero = zero_residual_copy(model)
    trace = make_trace(scenario, seed, "development")
    directory = root / f"world_{index:03d}"
    directory.mkdir()
    write_trace(directory / "trace.jsonl.gz", trace)
    methods = {}
    reference = None
    controls = None
    for name, group in GROUPS.items():
        path = directory / name
        path.mkdir()
        actor = (model if group.trained_residual else zero) if group.actor else None
        with gzip.open(path / "decisions.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as archive:
            rollout = run_group(trace, name, actor, eft_scale=model.eft_scale, archive=archive)
        methods[name] = rollout.metrics
        write_json(path / "requests.json", [asdict(row) for row in rollout.results])
        write_json(path / "metrics.json", rollout.metrics)
        if name == "A1":
            reference = rollout
        if name == "A3":
            controls = parity(reference, rollout)
    if parameter_hash(model) != expected:
        raise AssertionError("The trained policy was mutated during diagnosis")
    world = {"index": index, "seed": seed, "regime": scenario.regime, "scenario": asdict(scenario),
             "a1_a3": controls, "methods": methods}
    write_json(directory / "metrics.json", world)
    return world


def _mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _mean_metrics(rows):
    return {
        metric: _mean([row[metric] for row in rows]) for metric in rows[0]
    }


def _group_summary(rows):
    windows = {
        name: _mean_metrics([row["windows"][name] for row in rows]) for name in WINDOWS
    }
    decision = _mean_metrics([row["decision"] for row in rows])
    totals = {
        key: sum(row["windows"]["full"][key] for row in rows)
        for key in ("requests", "on_time", "timeouts", "execution_failures")
    }
    selection_bins = {}
    for band in CANDIDATE_BINS:
        entries = [row["by_candidate_count"][band] for row in rows]
        seen = sum(entry["decisions"] for entry in entries)
        selection_bins[band] = {
            "decisions": seen,
            "fastest_global": sum(entry["global_best"] for entry in entries) / seen if seen else None,
            "eft_softmax_mass": sum(entry["eft_softmax_mass_sum"] for entry in entries) / seen if seen else None,
        }
    return {
        "totals": {**totals, "dispatches": sum(row["decision"]["dispatches"] for row in rows),
                   "candidate_scores": sum(row["candidate_scores"] for row in rows)},
        "windows": windows, "decision": decision, "by_candidate_count": selection_bins,
        "task_dispatch_to_finish_mean_s": _mean([row["task_dispatch_to_finish_mean_s"] for row in rows]),
        "task_compute_mean_s": _mean([row["task_compute_mean_s"] for row in rows]),
        "task_dispatch_to_finish_s": _mean_metrics([row["task_dispatch_to_finish_s"] for row in rows]),
        "task_compute_s": _mean_metrics([row["task_compute_s"] for row in rows]),
        "score_distributions": {key: _mean_metrics([r["score_distributions"][key] for r in rows])
                                for key in rows[0]["score_distributions"]},
        "selected_probability_distribution": _mean_metrics([r["selected_probability_distribution"] for r in rows]),
    }


def _contrast(worlds, name, candidate, reference, draws):
    def paired(metric):
        return pair_interval([(world["regime"], metric(world["methods"][candidate]),
                               metric(world["methods"][reference])) for world in worlds],
                             seed=MASTER_SEED, draws=draws)
    return {
        "name": name, "candidate": candidate, "reference": reference,
        "on_time_by_window": {window: paired(lambda row: row["windows"][window]["on_time_rate"])
                              for window in WINDOWS},
        "delivery_p95_s": paired(lambda row: row["windows"]["full"]["delivery_p95_s"]),
        "request_residence_mean_s": paired(lambda row: row["windows"]["full"]["residence_mean_s"]),
        "task_dispatch_to_finish_mean_s": paired(lambda row: row["task_dispatch_to_finish_mean_s"]),
        "fastest_node": paired(lambda row: row["decision"]["fastest_node"]),
        "fastest_global": paired(lambda row: row["decision"]["fastest_global"]),
    }


def _summary(worlds, draws):
    counts = Counter(world["regime"] for world in worlds)
    assert counts == dict.fromkeys(REGIMES, PER_REGIME)
    seeds = [world["seed"] for world in worlds]
    assert len(set(seeds)) == len(seeds) and all(seed[:3] == (MASTER_SEED, 2, SEED_STAGE) for seed in seeds)
    groups = {name: _group_summary([world["methods"][name] for world in worlds]) for name in GROUPS}
    contrasts = {_name: _contrast(worlds, _name, a, b, draws) for _name, a, b in CONTRASTS}
    index = []
    interaction = []
    for world in worlds:
        rates = {key: row["windows"]["full"]["on_time_rate"] for key, row in world["methods"].items()}
        interaction.append((world["regime"], rates["A4"] - rates["A5"], rates["A2"] - rates["A1"]))
        index.append({"world": world["index"], "seed": world["seed"], "scenario": world["scenario"],
                      "on_time": {key: row["windows"]["full"]["on_time"] for key, row in world["methods"].items()},
                      "a1_a3": world["a1_a3"]})
    effect = {key: row["on_time_by_window"]["full"]["delta"] for key, row in contrasts.items()}
    if not np.isclose(effect["trained_vs_fixed"], effect["sample_eft"] + effect["residual_when_sampling"]):
        raise AssertionError("Paired deployment effects did not add up")
    return {
        "worlds": len(worlds), "regimes": dict(counts), "groups": groups, "contrasts": contrasts,
        "sampling_residual_interaction": pair_interval(interaction, seed=MASTER_SEED, draws=draws),
        "parity": {
            "identical_worlds": sum(row["a1_a3"]["identical"] for row in worlds),
            "identical_candidate_sequences": sum(row["a1_a3"]["identical_candidate_sequences"] for row in worlds),
            "a1_dispatches": groups["A1"]["totals"]["dispatches"],
            "a3_dispatches": groups["A3"]["totals"]["dispatches"],
        },
        "trajectories": index,
    }


def run(source, output, workers):
    torch.set_num_threads(1)
    frozen, checkpoint, provenance = _load_frozen(source)
    if frozen["seed"] == MASTER_SEED:
        raise ValueError("Diagnostic master seed must be independent of the formal run")
    commit = _git_commit()
    output.mkdir(parents=True)
    config = {
        "role": "development", "seed": MASTER_SEED, "stage": SEED_STAGE,
        "trajectories_per_regime": PER_REGIME, "bootstrap_draws": frozen["bootstrap_draws"],
        "environment": frozen["scenario"], "frozen_objective": frozen["objective"],
        "state_estimate_updates": False, "online_parameter_updates": False,
        "groups": {key: asdict(value) for key, value in GROUPS.items()},
        "contrasts": CONTRASTS,
    }
    manifest = {
        "run_id": output.name, "start_utc": _now(), "git_commit": commit,
        "status": "running", "planned_worlds": len(REGIMES) * PER_REGIME,
        "input_formal_run": provenance, "workers": workers,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": torch.__version__, "numpy": np.__version__, "networkx": nx.__version__},
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "config.json", config)
    try:
        worlds_path = output / "worlds"
        worlds_path.mkdir()
        tasks = [(index, scenario, seed, checkpoint, provenance["parameter_sha256"], worlds_path)
                 for index, scenario, seed in _design(frozen)]
        worlds = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(_world, task) for task in tasks]
            for future in as_completed(futures):
                worlds.append(future.result())
                print(f"Paired worlds {len(worlds)}/{len(tasks)}", flush=True)
        worlds.sort(key=lambda world: world["index"])
        summary = _summary(worlds, config["bootstrap_draws"])
        _, _, after = _load_frozen(source)
        if provenance != after:
            raise AssertionError("Formal source files changed during the diagnostic")
        manifest.update(status="complete", completed_worlds=len(worlds), end_utc=_now())
        write_json(output / "paired_trajectories.json", worlds)
        write_json(output / "diagnostic_key_results.json", {"manifest": manifest, "config": config, **summary})
    except BaseException:
        manifest.update(status="failed", end_utc=_now())
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.formal_run.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()

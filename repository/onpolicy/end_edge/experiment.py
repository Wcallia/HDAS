"""Train, run paired worlds and archive a fresh experiment directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import product
from multiprocessing import get_context
import json
from pathlib import Path
import platform
import subprocess
import traceback

import networkx as nx
import numpy as np
import torch

from .archive import Archive, write_checkpoint, write_json, write_trace
from .environment import Objective
from .learning import Learning, optimize
from .policy import Policy, parameter_hash
from .runner import METHODS, run_trajectory
from .scenario import REGIMES, STRUCTURES, Scenario, make_trace, trace_seed
from .statistics import summarize, trajectory_metrics
from .versions import Control


ABLATIONS = ("No EFT prior", "No DAG features", "No candidate screen",
             "Update every 128", "Update every 512", "LR 1e-5", "LR 3e-4")


def _slug(name):
    return name.lower().replace(" ", "_")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _scenario(config, tasks, nodes, structure, load, regime):
    return Scenario(tasks, nodes, structure, load, regime, **config["scenario"])


def _case_design(config):
    mode = config["mode"]
    if mode == "smoke":
        return [(0, _scenario(config, 14, 4, "general", 0.9, "joint"))]
    repetitions = int(config["trajectories_per_regime"])
    if mode == "test" and repetitions < 20:
        raise ValueError("The final test requires at least 20 independent trajectories per regime")
    if repetitions < 1:
        raise ValueError("The trajectory count must be positive")
    designs = []
    levels = ((8, 14, 20), (4, 8), STRUCTURES, (0.6, 0.9, 1.2))
    for regime in REGIMES:
        if config["design"] == "factorial":
            profiles = (point for _ in range(repetitions) for point in product(*levels))
        elif config["design"] == "balanced":
            # Stratify by regime and cycle through all prescribed levels.
            # This is a level-coverage design, not a factorial interaction study.
            profiles = (
                (levels[0][i % 3], levels[1][i % 2], STRUCTURES[(i // 3 + i) % 3],
                 levels[3][(i // 2 + i // 3) % 3]) for i in range(repetitions)
            )
        else:
            raise ValueError("design must be 'balanced' or 'factorial'")
        for point in profiles:
            designs.append((len(designs), _scenario(config, *point, regime)))
    return designs


def _unset_fields(mapping, parent=""):
    for key, value in mapping.items():
        name = f"{parent}.{key}" if parent else key
        if isinstance(value, dict):
            yield from _unset_fields(value, name)
        elif value is None:
            yield name


def _validate_config(config):
    unset = list(_unset_fields(config))
    if unset:
        raise ValueError(f"Set the run configuration values for {', '.join(unset)}")
    mode = config["mode"]
    if mode not in ("smoke", "development", "test"):
        raise ValueError("Expected smoke, development or test mode")
    torch.set_num_threads(1)
    Objective(**config["objective"])
    Control(**config["control"])
    if not 0 < config.get("estimator_alpha", 0.2) <= 1:
        raise ValueError("estimator_alpha must be between zero and one")
    Learning(**config["offline_learning"])
    Learning(**config["online_learning"])
    for setting in ("offline_updates", "offline_events", "bootstrap_draws"):
        if int(config[setting]) < 1:
            raise ValueError(f"{setting} must be positive")


def _git_commit():
    scope = "onpolicy/end_edge"
    args = dict(check=True, capture_output=True, text=True)
    commit = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], **args).stdout.strip()
    changes = subprocess.run(["git", "status", "--porcelain", "--", scope], **args).stdout
    if changes:
        raise ValueError("Commit the experiment sources and configuration before launch")
    return commit


def _fit(config, variant, path):
    path.mkdir()
    seed = config["seed"]
    torch.manual_seed(seed)
    policy = Policy(use_prior=variant != "No EFT prior", use_dag=variant != "No DAG features")
    objective = Objective(**config["objective"])
    learning = Learning(**config["offline_learning"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning.lr)
    episode = 0
    log = []
    for update in range(config["offline_updates"]):
        remaining = config["offline_events"]
        rollouts = []
        input_indices = []
        while remaining:
            scenario = _scenario(config, (8, 14, 20)[episode % 3], (4, 8)[episode % 2],
                                 STRUCTURES[(episode // 2) % 3], (0.6, 0.9, 1.2)[episode % 3],
                                 REGIMES[episode % len(REGIMES)])
            trace = make_trace(scenario, trace_seed(seed, "offline", episode), "offline")
            name = f"episode_{episode:04d}"
            archive = Archive(path / name)
            write_trace(archive.directory / "trace.jsonl.gz", trace)
            try:
                run = run_trajectory(trace, "Frozen H-DAS", policy, objective,
                                     archive=archive, collect=True, max_events=remaining,
                                     behavior_version=update)
                archive.complete(run)
            finally:
                archive.close()
            if not run.rollout.samples:
                raise RuntimeError("Offline environment produced no policy decisions")
            rollouts.append(run.rollout)
            remaining -= len(run.rollout.samples)
            input_indices.append(episode)
            episode += 1
        rng = np.random.default_rng(np.random.SeedSequence((seed, 95, update)))
        outcome = optimize(policy, rollouts, learning, rng, online=False, optimizer=optimizer)
        log.append({"update": update, "episodes": input_indices,
                    "parameter_sha256": parameter_hash(policy), **outcome})
        write_json(path / "training_log.json", log)
    checkpoint = path / "initial.pt"
    digest = parameter_hash(policy)
    write_checkpoint(checkpoint, policy, digest)
    return str(checkpoint), digest


def _load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Policy(**payload["policy"])
    model.load_state_dict(payload["parameters"], strict=True)
    model.eval()
    if payload["parameter_sha256"] != parameter_hash(model):
        raise ValueError(f"Checkpoint failed its parameter digest: {path}")
    return model


def _world(job):
    config, index, scenario, checkpoints, root = job
    torch.set_num_threads(1)
    mode = config["mode"]
    trace = make_trace(scenario, trace_seed(config["seed"], mode, index), mode)
    path = Path(root) / f"world_{index:04d}"
    path.mkdir()
    write_trace(path / "trace.jsonl.gz", trace)
    models = {name: _load(checkpoint) for name, (checkpoint, _) in checkpoints.items()}
    objective = Objective(**config["objective"])
    control = Control(**config["control"])
    learning = Learning(**config["online_learning"])
    results = {}
    for variant in METHODS + ABLATIONS:
        method = variant if variant in METHODS else "Online H-DAS"
        model = models.get(variant, models["full"]) if variant != "Fixed EFT" else None
        run_control = control
        run_learning = learning
        if variant == "No candidate screen":
            run_control = replace(control, screen=False)
        if variant in ("Update every 128", "Update every 512"):
            run_control = replace(control, update_events=int(variant.rsplit(" ", 1)[1]))
        if variant in ("LR 1e-5", "LR 3e-4"):
            run_learning = replace(learning, lr=float(variant.rsplit(" ", 1)[1]))
        archive = Archive(path / _slug(variant))
        write_json(archive.directory / "settings.json", {
            "method": method, "variant": variant, "objective": asdict(objective),
            "estimator_alpha": config.get("estimator_alpha", 0.2) if method in METHODS[2:] else None,
            "online_control": asdict(run_control) if method == "Online H-DAS" else None,
            "online_learning": asdict(run_learning) if method == "Online H-DAS" else None,
            "initial_sha256": parameter_hash(model) if model is not None else None,
        })
        try:
            run = run_trajectory(trace, method, model, objective, archive=archive,
                                 control=run_control, learning=run_learning,
                                 estimator_alpha=config.get("estimator_alpha", 0.2))
            archive.complete(run)
        finally:
            archive.close()
        if len(run.results) != len(trace.requests):
            raise AssertionError("The request ledger did not close")
        results[variant] = trajectory_metrics(trace, run)
    world = {"index": index, "seed": trace.seed, "regime": scenario.regime,
             "scenario": asdict(scenario), "methods": results}
    write_json(path / "metrics.json", world)
    return world


def run_experiment(config, output, workers):
    _validate_config(config)
    commit = _git_commit()
    design = _case_design(config)
    output.mkdir(parents=True)
    manifest = {
        "run_id": output.name, "mode": config["mode"], "status": "running", "start_utc": _now(),
        "git_commit": commit, "seed": config["seed"], "planned_worlds": len(design), "workers": workers,
        "environment": {"host": platform.node(), "platform": platform.platform(),
                        "processor": platform.processor(), "python": platform.python_version(),
                        "torch": torch.__version__, "numpy": np.__version__, "networkx": nx.__version__,
                        "torch_threads_per_worker": 1},
        "source_entry": "python -m onpolicy.end_edge.experiment",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "config.json", config)
    try:
        offline = output / "offline"
        offline.mkdir()
        checkpoints = {name: _fit(config, name, offline / _slug(name))
                       for name in ("full", "No EFT prior", "No DAG features")}
        manifest["initial_checkpoints"] = {
            key: {"file": str(Path(path).relative_to(output)), "parameter_sha256": digest}
            for key, (path, digest) in checkpoints.items()
        }
        write_json(output / "manifest.json", manifest)
        roots = output / "worlds"
        roots.mkdir()
        jobs = [(config, index, scenario, checkpoints, roots) for index, scenario in design]
        worlds = []
        if workers == 1:
            for job in jobs:
                worlds.append(_world(job))
                print(f"Paired worlds {len(worlds)}/{len(jobs)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                for world in pool.map(_world, jobs):
                    worlds.append(world)
                    print(f"Paired worlds {len(worlds)}/{len(jobs)}", flush=True)
        comparisons = [(METHODS[-1], method) for method in METHODS[:-1]]
        comparisons += [(variant, METHODS[-1]) for variant in ABLATIONS]
        summary = summarize(worlds, comparisons, seed=config["seed"], draws=config["bootstrap_draws"])
        write_json(output / "summary.json", summary)
        write_json(output / "paired_trajectories.json", worlds)
        manifest["completed_worlds"] = len(worlds)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "failed"
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        manifest["end_utc"] = _now()
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_experiment(config, args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()

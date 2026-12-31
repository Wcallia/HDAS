#!/usr/bin/env python
"""Generate frozen exogenous workflow traces (setting C / named presets).

Traces are independent of training seed and of any policy: arrivals use
Random(test_seed+900000); DAG content uses DAGGenerator(seed=test_seed).

Usage (from code/current):
  python tools/generate_workflow_traces.py --preset settingC --seed_start 10021 --seed_end 10040
  python tools/generate_workflow_traces.py --preset settingC --seed_start 10041 --seed_end 10060
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from presets import expand, PRESETS
from onpolicy.envs.my.dag_generator import DAGGenerator
from onpolicy.envs.my.workflow_trace import (
    ARRIVAL_STREAM_OFFSET,
    ASSIGN_STREAM_OFFSET,
    DAG_STREAM_OFFSET,
    TASK_TYPE_STREAM_OFFSET,
    TRACE_FORMAT_VERSION,
    save_trace,
)


def generate_one(test_seed: int, *, episode_length: int, dag_ratio: float, dag_type: str,
                 dag_num_tasks: int, deadline_slack: float, slot_time: float,
                 reference_frequency: float, num_agents: int) -> dict:
    arrival_rng = random.Random(int(test_seed) + ARRIVAL_STREAM_OFFSET)
    # Dedicated stream for preferred_agent_id metadata (audit only; not forced on replay).
    prefer_rng = random.Random(int(test_seed) + ASSIGN_STREAM_OFFSET)
    type_rng = np.random.RandomState(int(test_seed) + TASK_TYPE_STREAM_OFFSET)
    gen = DAGGenerator(
        seed=int(test_seed) + DAG_STREAM_OFFSET,
        deadline_slack=float(deadline_slack),
        reference_frequency=float(reference_frequency),
    )
    p_arrive = float(dag_ratio) / max(int(episode_length), 1)
    workflows = []
    wf_counter = 0
    for slot in range(1, int(episode_length) + 1):
        if arrival_rng.random() >= p_arrive:
            continue
        wf_id = f"wf-{wf_counter}"
        wf_counter += 1
        wf = gen.generate_workflow(dag_type=dag_type, num_tasks=int(dag_num_tasks), workflow_id=wf_id)
        edges = sorted((str(u), str(v)) for u, v in wf.dag.edges())
        tasks = {}
        for tid, t in wf.tasks.items():
            tasks[str(tid)] = {
                "compute_workload": float(t.compute_workload),
                "input_size": float(t.input_size),
                "output_size": float(t.output_size),
                "predecessors": list(t.predecessors),
                "task_type": int(type_rng.randint(0, 2)),
            }
        # Round-robin-ish preferred agent for documentation (does not bind replay).
        preferred = int(prefer_rng.randrange(0, max(int(num_agents), 1)))
        workflows.append({
            "workflow_id": wf_id,
            "arrival_slot": int(slot),
            "create_time": float(slot) * float(slot_time),
            "deadline": float(wf.deadline),
            "priority": int(wf.priority),
            "dag_type": str(dag_type),
            "edges": [list(e) for e in edges],
            "tasks": tasks,
            "preferred_agent_id": preferred,
        })
    return {
        "format_version": TRACE_FORMAT_VERSION,
        "test_seed": int(test_seed),
        "episode_length": int(episode_length),
        "arrival_horizon": int(episode_length),
        "dag_ratio": float(dag_ratio),
        "dag_type": str(dag_type),
        "dag_num_tasks": int(dag_num_tasks),
        "deadline_slack": float(deadline_slack),
        "reference_frequency": float(reference_frequency),
        "slot_time": float(slot_time),
        "num_agents": int(num_agents),
        "streams": {
            "arrival": f"random.Random(test_seed+{ARRIVAL_STREAM_OFFSET})",
            "dag": f"DAGGenerator(seed=test_seed+{DAG_STREAM_OFFSET})",
            "assign_meta": f"random.Random(test_seed+{ASSIGN_STREAM_OFFSET})",
            "task_type": f"np.random.RandomState(test_seed+{TASK_TYPE_STREAM_OFFSET})",
        },
        "workflows": workflows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="settingC", choices=list(PRESETS.keys()))
    ap.add_argument("--seed_start", type=int, required=True)
    ap.add_argument("--seed_end", type=int, required=True, help="inclusive")
    ap.add_argument("--episode_length", type=int, default=200)
    ap.add_argument("--dag_ratio", type=float, default=10.0)
    ap.add_argument("--dag_type", default="general")
    ap.add_argument("--dag_num_tasks", type=int, default=8)
    ap.add_argument("--deadline_slack", type=float, default=None,
                    help="override; default 10 for settingC else 5")
    ap.add_argument("--reference_frequency", type=float, default=10.0e9)
    ap.add_argument("--slot_time", type=float, default=0.05)
    ap.add_argument("--num_agents", type=int, default=10)
    ap.add_argument("--out_root", type=Path,
                    default=Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\frozen_traces"))
    args = ap.parse_args()

    # Parse deadline_slack from preset expansion if not overridden
    flags = expand(args.preset, "").split()
    slack = args.deadline_slack
    if slack is None:
        slack = 5.0
        for i, tok in enumerate(flags):
            if tok == "--deadline_slack" and i + 1 < len(flags):
                slack = float(flags[i + 1])
    seed_start, seed_end = int(args.seed_start), int(args.seed_end)
    if seed_end < seed_start:
        raise SystemExit("seed_end must be >= seed_start")
    tag = f"{args.preset}_{seed_start}-{seed_end}"
    out_dir = args.out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    manifests = []
    t0 = time.time()
    for ts in range(seed_start, seed_end + 1):
        trace = generate_one(
            ts,
            episode_length=args.episode_length,
            dag_ratio=args.dag_ratio,
            dag_type=args.dag_type,
            dag_num_tasks=args.dag_num_tasks,
            deadline_slack=slack,
            slot_time=args.slot_time,
            reference_frequency=args.reference_frequency,
            num_agents=args.num_agents,
        )
        trace["preset"] = args.preset
        trace["env_flags"] = expand(args.preset, "")
        trace["generation"] = {
            "tool": "tools/generate_workflow_traces.py",
            "created_unix": time.time(),
            "training_seed_independent": True,
            "policy_independent": True,
        }
        path = out_dir / f"test_seed_{ts}.json"
        digest = save_trace(path, trace)
        manifests.append({
            "test_seed": ts,
            "path": str(path.name),
            "n_workflows": len(trace["workflows"]),
            "content_sha256": digest,
        })
        print(f"WROTE {path} n={len(trace['workflows'])} sha256={digest}", flush=True)

    meta = {
        "preset": args.preset,
        "seed_start": seed_start,
        "seed_end": seed_end,
        "out_dir": str(out_dir),
        "deadline_slack": slack,
        "episode_length": args.episode_length,
        "dag_ratio": args.dag_ratio,
        "dag_type": args.dag_type,
        "dag_num_tasks": args.dag_num_tasks,
        "reference_frequency": args.reference_frequency,
        "seconds": time.time() - t0,
        "traces": manifests,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("MANIFEST", out_dir / "manifest.json", flush=True)


if __name__ == "__main__":
    main()

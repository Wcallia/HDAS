# -*- coding: utf-8 -*-
"""Short paired C0 acceptance: run 5 methods on test seeds 10041-10043 with frozen traces,
compare exogenous fingerprints, write comparison tables under c0_acceptance/.

Does NOT overwrite prior evaluation dirs; uses fresh evaluation_dirname.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
TRACE = DATA / "frozen_traces" / "settingC_10041-10060"
OUT = DATA / "fairness_protocol" / "c0_acceptance"
PY = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe")

SEEDS = [10041, 10042, 10043]
N_EP = len(SEEDS)
EVAL_DIRNAME = "evaluation_c0_accept_10041_43"

METHODS = {
    "heft": {
        "cmd": [
            str(PY), "tools/revision_experiment.py", "evaluate",
            "--baseline", "heft", "--preset", "settingC", "--seed", "1",
            "--eval_episodes", str(N_EP), "--eval_seed_base", "10041",
            "--workflow_trace_dir", str(TRACE),
            "--output", str(OUT / "runs" / "heft"),
            "--evaluation_dirname", EVAL_DIRNAME,
            "--device", "cpu",
        ],
        "workflows": OUT / "runs" / "heft" / EVAL_DIRNAME / "workflows.jsonl",
    },
    "cloud_greedy": {
        "cmd": [
            str(PY), "tools/revision_experiment.py", "evaluate",
            "--baseline", "cloud_greedy", "--preset", "settingC", "--seed", "1",
            "--eval_episodes", str(N_EP), "--eval_seed_base", "10041",
            "--workflow_trace_dir", str(TRACE),
            "--output", str(OUT / "runs" / "cloud_greedy"),
            "--evaluation_dirname", EVAL_DIRNAME,
            "--device", "cpu",
        ],
        "workflows": OUT / "runs" / "cloud_greedy" / EVAL_DIRNAME / "workflows.jsonl",
    },
    "hdas": {
        "cmd": [
            str(PY), "tools/revision_experiment.py", "evaluate",
            "--preset", "settingC", "--seed", "1",
            "--eval_episodes", str(N_EP), "--eval_seed_base", "10041",
            "--workflow_trace_dir", str(TRACE),
            "--output", str(DATA / "recalib" / "hdas_seed1"),
            "--evaluation_dirname", EVAL_DIRNAME,
            "--device", "cuda",
        ],
        "workflows": DATA / "recalib" / "hdas_seed1" / EVAL_DIRNAME / "workflows.jsonl",
    },
    "flat_hist": {
        "cmd": [
            str(PY), "tools/revision_experiment.py", "evaluate",
            "--preset", "settingC", "--seed", "1",
            "--eval_episodes", str(N_EP), "--eval_seed_base", "10041",
            "--workflow_trace_dir", str(TRACE),
            "--output", str(DATA / "recalib" / "flat_hist_seed1"),
            "--evaluation_dirname", EVAL_DIRNAME,
            "--device", "cuda",
        ],
        "workflows": DATA / "recalib" / "flat_hist_seed1" / EVAL_DIRNAME / "workflows.jsonl",
    },
    "madqn": {
        "cmd": [
            str(PY), "onpolicy/scripts/train/train_adapted_madqn_settingA.py", "evaluate",
            "--output", str(DATA / "recalib" / "madqn_seed1"),
            "--preset", "settingC",
            "--eval_episodes", str(N_EP),
            "--eval_seed_base", "10041",
            "--workflow_trace_dir", str(TRACE),
            "--evaluation_dirname", EVAL_DIRNAME,
            "--device", "cuda",
        ],
        "workflows": DATA / "recalib" / "madqn_seed1" / EVAL_DIRNAME / "workflows.jsonl",
        # MADQN eval dir for exo dumps
        "eval_root": DATA / "recalib" / "madqn_seed1" / EVAL_DIRNAME,
    },
}


def exo_fp_fields(rec: dict) -> dict:
    """Exogenous workflow content only (not outcomes)."""
    tasks = rec.get("tasks") or rec.get("task_records") or []
    # workflows.jsonl from revision uses flattened fields — adapt
    return {
        "workflow_id": rec.get("workflow_id") or rec.get("id"),
        "arrival_slot": rec.get("arrival_slot") or rec.get("create_slot"),
        "create_time": rec.get("create_time"),
        "deadline": rec.get("deadline"),
        "n_tasks": rec.get("n_tasks") or rec.get("num_tasks"),
        "edges": rec.get("edges"),
        "workloads": rec.get("workloads") or rec.get("compute_workloads"),
        "input_sizes": rec.get("input_sizes"),
        "preferred_agent_id": rec.get("preferred_agent_id"),
    }


def hash_obj(o) -> str:
    blob = json.dumps(o, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def load_workflows(path: Path):
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def run_one(name, spec):
    log = OUT / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # Ensure output parent exists for baselines
    if name in ("heft", "cloud_greedy"):
        (OUT / "runs" / name).mkdir(parents=True, exist_ok=True)
    print("RUN", name, flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run(spec["cmd"], cwd=str(ROOT), env=env, capture_output=True, text=True)
    log.write_text(p.stdout + "\n---STDERR---\n" + p.stderr, encoding="utf-8")
    return p.returncode, log


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Export C0 config first
    subprocess.run([
        str(PY), str(ROOT / "tools" / "export_c0_config.py"),
        "--preset", "settingC",
        "--out", str(OUT / "C0_effective_config.json"),
    ], cwd=str(ROOT), check=False)

    results = {}
    for name, spec in METHODS.items():
        # Skip if eval dirname already exists (do not overwrite)
        wf = spec["workflows"]
        eval_dir = wf.parent
        if eval_dir.exists():
            print("SKIP existing", eval_dir)
            results[name] = {"exit": None, "skipped": True, "log": None}
            continue
        code, log = run_one(name, spec)
        results[name] = {"exit": code, "skipped": False, "log": str(log)}
        if code != 0:
            print("FAIL", name, code)
            # keep going to collect what we can

    # Compare workflows for seed 10041 across methods that succeeded
    compare = {"by_seed": {}, "exo_trails": {}, "assignment_note": (
        "assigned_agent_id is internal admission (policy-dependent idle set); "
        "preferred_agent_id is audit-only metadata and is NOT forced."
    )}
    for seed in SEEDS:
        rows_by_method = {}
        for name, spec in METHODS.items():
            wfs = [r for r in load_workflows(spec["workflows"]) if int(r.get("test_seed", seed)) == seed]
            # Build content fingerprint from available fields
            fps = []
            for r in wfs:
                tasks = r.get("tasks") or {}
                exo_tasks = {
                    tid: {
                        "compute_workload": tv.get("compute_workload"),
                        "input_size": tv.get("input_size"),
                        "output_size": tv.get("output_size"),
                        "predecessors": tv.get("predecessors"),
                    }
                    for tid, tv in sorted(tasks.items())
                }
                key = {
                    "workflow_id": r.get("workflow_id"),
                    "create_time": r.get("create_time"),
                    "deadline_relative": r.get("deadline_relative"),
                    "edges": r.get("edges"),
                    "preferred_agent_id": r.get("preferred_agent_id"),
                    "tasks_exo": exo_tasks,
                }
                fps.append(key)
            rows_by_method[name] = {"n": len(wfs), "content_hash": hash_obj(fps), "ids": [r.get("workflow_id") for r in wfs]}
        hashes = {m: v["content_hash"] for m, v in rows_by_method.items() if v["n"] > 0}
        compare["by_seed"][str(seed)] = {
            "methods": rows_by_method,
            "all_identical": len(set(hashes.values())) <= 1 and len(hashes) == len(METHODS),
            "unique_hashes": sorted(set(hashes.values())),
            "present_methods": sorted(hashes.keys()),
        }

        # exo trail compare
        trails = {}
        for name, spec in METHODS.items():
            eval_dir = spec["workflows"].parent
            hp = eval_dir / f"exo_hashes_seed{seed}.json"
            if hp.is_file():
                trails[name] = json.loads(hp.read_text(encoding="utf-8")).get("trail_sha256")
        compare["exo_trails"][str(seed)] = {
            "trails": trails,
            "all_identical": len(set(trails.values())) <= 1 and len(trails) == len(METHODS),
            "n_methods_with_trail": len(trails),
        }

    report = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip(),
        "trace_dir": str(TRACE),
        "seeds": SEEDS,
        "run_results": results,
        "compare": compare,
    }
    (OUT / "paired_compare.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: results[k]["exit"] for k in results}, indent=2))
    print("wrote", OUT / "paired_compare.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Prepare and run the frozen grid evaluation on validation traces 28001-28040.

For every training seed x cell:
  * copy the final checkpoint into an isolated eval directory,
  * write an eval manifest whose flags are the training flags minus the grid mix,
    with num_servers set to the cell and max_servers=8 (padded interface),
  * call the official tools/revision_experiment.py evaluate entry on the frozen
    trace directory (never the training generator).

Baselines (heft, cloud_greedy) are rule-based: they run through the same official
entry with native flags (no padding) on the same frozen traces.

Usage:
  python docs/grid_20261121/grid_eval.py prepare
  python docs/grid_20261121/grid_eval.py run [--workers 4] [--device cpu]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PYTHON = sys.executable

CELLS = {
    "n8_M4": (8, 4),
    "n20_M4": (20, 4),
    "n8_M8": (8, 8),
    "n20_M8": (20, 8),
}
TRACE = {
    8: HERE / "traces/n8/settingC_28001-28040",
    20: HERE / "traces/n20/settingC_28001-28040",
}
EVAL_SEED_BASE = 28001
EVAL_N = 40


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def eval_flags(train_flags: list[str], n: int, m: int) -> list[str]:
    out: list[str] = []
    i = 0
    drop = {"--train_grid_mix", "--train_grid_balanced", "--train_scenario_mix"}
    while i < len(train_flags):
        tok = train_flags[i]
        if tok in drop:
            i += 1
            continue
        if tok in ("--num_servers", "--max_servers", "--dag_num_tasks",
                   "--deadline_slack", "--dag_ratio"):
            i += 2
            continue
        out.append(tok)
        if i + 1 < len(train_flags) and not train_flags[i + 1].startswith("--"):
            out.append(train_flags[i + 1])
            i += 2
        else:
            i += 1
    out += ["--num_servers", str(m), "--max_servers", "8",
            "--dag_num_tasks", str(n), "--deadline_slack", "10", "--dag_ratio", "10"]
    return out


def prepare() -> None:
    for seed in (1, 2, 3, 4):
        src = HERE / f"runs/U_s{seed}"
        manifest_path = src / "manifest.json"
        if not manifest_path.is_file():
            print("SKIP (no manifest yet)", src)
            continue
        src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = src / "models"
        for cell, (n, m) in CELLS.items():
            dst = HERE / f"eval/U_s{seed}_{cell}"
            if (dst / "evaluation/summary.json").is_file():
                print("SKIP (done)", dst.name)
                continue
            if dst.exists():
                shutil.rmtree(dst)
            (dst / "models").mkdir(parents=True)
            for p in models.glob("*.pt"):
                shutil.copy2(p, dst / "models" / p.name)
            flags = eval_flags(list(src_manifest["flags"]), n, m)
            dump(dst / "manifest.json", {
                "case": "full",
                "seed": seed,
                "steps": src_manifest["steps"],
                "flags": flags,
                "config": src_manifest.get("config", {}),
                "device": "cpu",
                "command": ["grid_eval.prepare", "U_s%d" % seed, cell],
                "git_commit": src_manifest.get("git_commit"),
                "git_dirty": src_manifest.get("git_dirty"),
                "evaluation_protocol": "revision_fixed_cohort_v1",
                "grid": {"cell": cell, "dag_num_tasks": n, "num_servers": m,
                         "max_servers": 8, "training_seed": seed,
                         "trace_dir": str(TRACE[n].relative_to(ROOT))},
            })
            dump(dst / "complete.json", {
                "steps": src_manifest["steps"],
                "checkpoint_sha256": {p.name: sha(p) for p in (dst / "models").glob("*.pt")},
            })
            print("PREPARED", dst.name, "flags", len(flags))


def baseline_flags(n: int, m: int) -> str:
    return " ".join([
        "--num_servers", str(m), "--num_clouds", "1", "--dag_type", "general",
        "--dag_num_tasks", str(n), "--deadline_slack", "10", "--dag_ratio", "10",
        "--cloud_freq", "20", "--cloud_max_concurrency", "2",
        "--cloud_backhaul_mbps", "50", "--assign_before_decision",
        "--cdc_count_cloud_transfer", "--cloud_requires_edge_uplink",
        "--fix_cloud_load_obs", "--fix_edge_queue", "--c0_r1_protocol",
        "--c0_r1_arrival_horizon", "200",
    ])


def jobs() -> list[dict]:
    out = []
    for seed in (1, 2, 3, 4):
        for cell, (n, m) in CELLS.items():
            dst = HERE / f"eval/U_s{seed}_{cell}"
            out.append({
                "name": f"U_s{seed}_{cell}", "kind": "hdas", "output": dst,
                "cmd": [PYTHON, str(ROOT / "tools/revision_experiment.py"), "evaluate",
                        "--output", str(dst), "--device", "cpu",
                        "--eval_episodes", str(EVAL_N),
                        "--eval_seed_base", str(EVAL_SEED_BASE),
                        "--workflow_trace_dir", str(TRACE[n]),
                        "--evaluation_dirname", "evaluation"],
            })
    for base in ("heft", "cloud_greedy"):
        for cell, (n, m) in CELLS.items():
            dst = HERE / f"eval/{base}_{cell}"
            out.append({
                "name": f"{base}_{cell}", "kind": "baseline", "output": dst,
                "cmd": [PYTHON, str(ROOT / "tools/revision_experiment.py"), "evaluate",
                        "--output", str(dst), "--baseline", base, "--device", "cpu",
                        "--eval_episodes", str(EVAL_N),
                        "--eval_seed_base", str(EVAL_SEED_BASE),
                        "--workflow_trace_dir", str(TRACE[n]),
                        "--evaluation_dirname", "evaluation",
                        "--env_flags", baseline_flags(n, m)],
            })
    return out


def run(workers: int, device: str = "cpu", kinds: str = "both") -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tools"),
                                         str(ROOT.parents[1] / ".venv_hdas" / "Lib" / "site-packages")])
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["P1_SKIP_ROLLOUT_DUMP"] = "1"
    env["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    pending = [j for j in jobs() if not (j["output"] / "evaluation/summary.json").is_file()]
    if kinds != "both":
        want = "baseline" if kinds == "baseline" else "hdas"
        pending = [j for j in pending if j["kind"] == want]
    # A run that is not trained yet has no prepared manifest: skip, do not fail.
    pending = [j for j in pending
               if j["kind"] == "baseline" or (j["output"] / "manifest.json").is_file()]
    skipped = [j["name"] for j in jobs()
               if j["kind"] != "baseline" and not (j["output"] / "manifest.json").is_file()]
    for job in pending:
        if "--device" in job["cmd"]:
            job["cmd"][job["cmd"].index("--device") + 1] = device
    print("JOBS_PENDING", len(pending), "DEVICE", device, "SKIPPED_UNTRAINED", len(skipped), flush=True)
    running: list[tuple[dict, subprocess.Popen, object, object, float]] = []
    failed = []
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            out = open(logs / f"eval_{job['name']}.out.log", "w", encoding="utf-8")
            err = open(logs / f"eval_{job['name']}.err.log", "w", encoding="utf-8")
            proc = subprocess.Popen(job["cmd"], cwd=ROOT, env=env, stdout=out, stderr=err)
            running.append((job, proc, out, err, time.time()))
            print("START", job["name"], flush=True)
        time.sleep(2)
        for item in list(running):
            job, proc, out, err, t0 = item
            if proc.poll() is None:
                continue
            out.close(); err.close()
            running.remove(item)
            ok = proc.returncode == 0 and (job["output"] / "evaluation/summary.json").is_file()
            print(("DONE " if ok else "FAIL ") + job["name"],
                  "rc=%s" % proc.returncode, "%.0fs" % (time.time() - t0), flush=True)
            if not ok:
                failed.append(job["name"])
    dump(HERE / "evidence/eval_run_status.json", {
        "pending_at_start": len(pending), "failed": failed,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    print("EVAL_ALL_DONE" if not failed else "EVAL_FAILED " + ",".join(failed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "run"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--kinds", default="both", choices=["both", "hdas", "baseline"])
    args = ap.parse_args()
    prepare() if args.mode == "prepare" else run(args.workers, args.device, args.kinds)


if __name__ == "__main__":
    main()

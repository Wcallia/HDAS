# -*- coding: utf-8 -*-
"""Evaluate frozen Full H-DAS (U_s1..U_s4) and ablation arms on isolated 34001-34100 traces."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def source_run(arm: str, seed: int) -> Path:
    if arm == "full":
        return common.GRID_DIR / "runs" / f"U_s{seed}"
    return common.OUT / "training" / f"{arm}_s{seed}"


def prepare_job_dir(arm: str, seed: int, cell_id: str, out: Path) -> None:
    src = source_run(arm, seed)
    manifest = common.load_json(src / "manifest.json")
    complete = common.load_json(src / "complete.json")
    expected_ck = complete["checkpoint_sha256"]

    if out.exists():
        if (out / "EVAL_COMPLETE.json").is_file():
            return
        shutil.rmtree(out)

    (out / "models").mkdir(parents=True, exist_ok=True)
    for p in sorted((src / "models").glob("*.pt")):
        shutil.copy2(p, out / "models" / p.name)
    copied_ck = {p.name: common.sha256_file(p) for p in sorted((out / "models").glob("*.pt"))}
    assert copied_ck == expected_ck, f"checkpoint sha mismatch for {arm}_s{seed}"

    eval_flags = common.eval_flags_from_train([str(x) for x in manifest["flags"]], cell_id)
    new_manifest = dict(manifest)
    new_manifest.update({
        "ablation_arm": arm,
        "cell": cell_id,
        "flags": eval_flags,
        "source_run": str(src),
        "source_manifest_sha256": common.sha256_file(src / "manifest.json"),
    })
    common.dump_json(out / "manifest.json", new_manifest)
    common.dump_json(out / "complete.json", {
        "steps": manifest["steps"],
        "checkpoint_sha256": copied_ck,
    })


def eval_worker(arm: str, seed: int, cell_id: str) -> None:
    common.setup_sys_path()
    import torch
    torch.set_num_threads(1)
    import revision_experiment as rev

    out = common.OUT / "eval" / f"{arm}_s{seed}_{cell_id}"
    n_tasks, _ = common.CELLS[cell_id]
    trace_dir = common.OUT / "traces" / f"n{n_tasks}" / f"settingC_{common.TEST_START}-{common.TEST_START + common.TEST_N - 1}"
    manifest = common.load_json(out / "manifest.json")
    before = {p.name: common.sha256_file(p) for p in sorted((out / "models").glob("*.pt"))}

    rev.evaluate(SimpleNamespace(
        output=out,
        baseline=None,
        seed=manifest["seed"],
        steps=manifest["steps"],
        env_flags=" ".join(manifest["flags"]),
        device="cpu",
        eval_episodes=common.TEST_N,
        eval_seed_base=common.TEST_START,
        workflow_trace_dir=str(trace_dir),
        evaluation_dirname="evaluation",
    ))

    after = {p.name: common.sha256_file(p) for p in sorted((out / "models").glob("*.pt"))}
    assert before == after, "weights modified during evaluation"
    summ = common.load_json(out / "evaluation/summary.json")
    eps = summ.get("episodes") or []
    assert len(eps) == common.TEST_N
    assert [int(e["test_seed"]) for e in eps] == list(range(common.TEST_START, common.TEST_START + common.TEST_N))

    common.dump_json(out / "EVAL_COMPLETE.json", {
        "arm": arm,
        "seed": seed,
        "cell_id": cell_id,
        "episodes": common.TEST_N,
        "seed_start": common.TEST_START,
        "checkpoint_sha256": before,
        "summary_sha256": common.sha256_file(out / "evaluation/summary.json"),
        "workflows_sha256": common.sha256_file(out / "evaluation/workflows.jsonl"),
        "optimizer_updates": 0,
    })
    print(f"DONE_EVAL {arm}_s{seed}_{cell_id} WSR={summ.get('WSR')}", flush=True)


def run_all(workers: int, arms: list[str], cells: list[str], seeds: list[int]) -> int:
    # Ensure traces exist
    trace_info_path = HERE / "evidence/TRACE_HASHES.json"
    if not trace_info_path.is_file():
        subprocess.check_call([sys.executable, "-X", "utf8", "-B", str(HERE / "prepare_traces.py")])

    jobs = []
    for cell_id in cells:
        for arm in arms:
            for s in seeds:
                out = common.OUT / "eval" / f"{arm}_s{s}_{cell_id}"
                if (out / "EVAL_COMPLETE.json").is_file():
                    continue
                prepare_job_dir(arm, s, cell_id, out)
                jobs.append((arm, s, cell_id))

    print(f"ABLATION_EVAL_LAUNCH pending={len(jobs)} workers={workers}", flush=True)
    log_dir = HERE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    active = []
    failed = []
    t_start = time.monotonic()

    while jobs or active:
        while jobs and len(active) < workers and not failed:
            arm, s, cell_id = jobs.pop(0)
            lp = log_dir / f"eval_{arm}_s{s}_{cell_id}.log"
            fh = lp.open("w", encoding="utf-8")
            cmd = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()),
                   "worker", "--arm", arm, "--seed", str(s), "--cell", cell_id]
            proc = subprocess.Popen(cmd, cwd=common.ROOT, env=common.child_env(),
                                    stdout=fh, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            active.append((arm, s, cell_id, proc, fh, time.monotonic()))
            print(f"START eval {arm}_s{s}_{cell_id} pid={proc.pid}", flush=True)

        time.sleep(3)
        for item in list(active):
            arm, s, cell_id, proc, fh, t0 = item
            if proc.poll() is None:
                continue
            fh.close()
            active.remove(item)
            ok = proc.returncode == 0 and (common.OUT / "eval" / f"{arm}_s{s}_{cell_id}" / "EVAL_COMPLETE.json").is_file()
            dt = time.monotonic() - t0
            print(f"{'DONE' if ok else 'FAIL'} eval {arm}_s{s}_{cell_id} rc={proc.returncode} {dt:.1f}s", flush=True)
            if not ok:
                failed.append(f"{arm}_s{s}_{cell_id}")

    print(f"ABLATION_EVAL_FINISHED failed={failed} total_elapsed={time.monotonic() - t_start:.1f}s", flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    pw = sub.add_parser("worker")
    pw.add_argument("--arm", required=True, choices=common.ALL_ARMS)
    pw.add_argument("--seed", type=int, required=True)
    pw.add_argument("--cell", required=True, choices=list(common.CELLS))

    pr = sub.add_parser("run")
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--arms", default="full,no_gnn,no_temporal,no_grc")
    pr.add_argument("--cells", default="n20_M4,n20_M8")
    pr.add_argument("--seeds", default="1,2,3,4")

    args = ap.parse_args()
    if args.mode == "worker":
        eval_worker(args.arm, args.seed, args.cell)
        return 0
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    cells = [x.strip() for x in args.cells.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    return run_all(args.workers, arms, cells, seeds)


if __name__ == "__main__":
    raise SystemExit(main())

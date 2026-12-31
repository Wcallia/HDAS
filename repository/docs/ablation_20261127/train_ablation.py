# -*- coding: utf-8 -*-
"""Run single-seed or multi-worker parallel ablation training for ablation_20261127."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def train_single(arm: str, seed: int, steps: int, device: str) -> None:
    common.setup_sys_path()
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    import revision_experiment as rev

    out = common.OUT / "training" / f"{arm}_s{seed}"
    if (out / "complete.json").is_file() and (out / "models/actor_agent0.pt").is_file():
        print(f"SKIP already complete: {out}", flush=True)
        return
    if out.exists():
        # Preserve incomplete dir under failed backup instead of overwriting
        fail_dir = common.OUT / "training_failed" / f"{arm}_s{seed}_{int(time.time())}"
        fail_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(fail_dir))

    flags = common.training_flags(arm, seed, steps)
    os.environ["HDAS_TRAIN_GRID_LOG"] = str(out / "grid_mix.jsonl")
    os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"

    observed = {}
    original_build = rev.build

    def checked_build(argv, run_dir, device):
        args, runner = original_build(argv, run_dir=run_dir, device=device)
        pol = runner.policy[0]
        observed.update({
            "arm": arm,
            "seed": seed,
            "steps": int(args.num_env_steps),
            "use_gnn_fusion": bool(pol.actor._use_gnn_fusion),
            "use_recurrent_policy": bool(pol.actor._use_recurrent_policy),
            "use_hierarchical_critic": bool(getattr(args, "use_hierarchical_critic", True)),
            "critic_class": type(pol.critic).__name__,
            "actor_params": int(sum(p.numel() for p in pol.actor.parameters())),
            "critic_params": int(sum(p.numel() for p in pol.critic.parameters())),
            "num_servers": int(args.num_servers),
            "max_servers": int(args.max_servers),
            "train_grid_mix": bool(args.train_grid_mix),
            "train_grid_balanced": bool(args.train_grid_balanced),
        })
        if arm == "no_gnn":
            assert not observed["use_gnn_fusion"] and observed["use_recurrent_policy"] and observed["use_hierarchical_critic"]
        elif arm == "no_temporal":
            assert observed["use_gnn_fusion"] and not observed["use_recurrent_policy"] and observed["use_hierarchical_critic"]
        elif arm == "no_grc":
            assert observed["use_gnn_fusion"] and observed["use_recurrent_policy"] and not observed["use_hierarchical_critic"]
            assert observed["critic_class"] == "R_Critic"
        return args, runner

    rev.build = checked_build
    cli = SimpleNamespace(output=out, case="full", seed=seed, steps=steps,
                          env_flags=" ".join(flags), device=device)
    rev.train(cli)

    # Record structural verification alongside complete.json
    comp = common.load_json(out / "complete.json")
    comp["ablation_arm"] = arm
    comp["verified_structure"] = observed
    common.dump_json(out / "complete.json", comp)
    print(f"DONE_TRAIN {arm}_s{seed} seconds={comp.get('seconds', 0):.1f}", flush=True)


def run_all(workers: int, device: str, arms: list[str], seeds: list[int], steps: int) -> int:
    jobs = []
    for arm in arms:
        for s in seeds:
            out = common.OUT / "training" / f"{arm}_s{s}"
            if (out / "complete.json").is_file() and (out / "models/actor_agent0.pt").is_file():
                continue
            jobs.append((arm, s))

    print(f"ABLATION_TRAIN_LAUNCH pending={len(jobs)} workers={workers} device={device}", flush=True)
    log_dir = HERE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    active = []
    failed = []
    t_start = time.monotonic()

    while jobs or active:
        while jobs and len(active) < workers and not failed:
            arm, s = jobs.pop(0)
            lp = log_dir / f"train_{arm}_s{s}.log"
            fh = lp.open("w", encoding="utf-8")
            cmd = [sys.executable, "-X", "utf8", "-B", str(Path(__file__).resolve()),
                   "worker", "--arm", arm, "--seed", str(s), "--steps", str(steps), "--device", device]
            proc = subprocess.Popen(cmd, cwd=common.ROOT, env=common.child_env(),
                                    stdout=fh, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            active.append((arm, s, proc, fh, time.monotonic()))
            common.append_jsonl(log_dir / "train_events.jsonl",
                                {"event": "start", "utc": time.time(), "arm": arm, "seed": s, "pid": proc.pid})
            print(f"START train {arm}_s{s} pid={proc.pid}", flush=True)

        time.sleep(5)
        for item in list(active):
            arm, s, proc, fh, t0 = item
            if proc.poll() is None:
                continue
            fh.close()
            active.remove(item)
            ok = proc.returncode == 0 and (common.OUT / "training" / f"{arm}_s{s}" / "complete.json").is_file()
            dt = time.monotonic() - t0
            common.append_jsonl(log_dir / "train_events.jsonl",
                                {"event": "exit", "utc": time.time(), "arm": arm, "seed": s,
                                 "rc": proc.returncode, "seconds": round(dt, 2), "ok": ok})
            print(f"{'DONE' if ok else 'FAIL'} train {arm}_s{s} rc={proc.returncode} {dt:.1f}s", flush=True)
            if not ok:
                failed.append(f"{arm}_s{s}")

        # write heartbeat
        common.dump_json(log_dir / "train_heartbeat.json", {
            "utc": time.time(),
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "pending": [f"{a}_s{s}" for a, s in jobs],
            "running": [{"job": f"{a}_s{s}", "pid": p.pid, "elapsed_s": round(time.monotonic() - t0, 1)}
                        for a, s, p, _, t0 in active],
            "failed": failed,
        })

    print(f"ABLATION_TRAIN_FINISHED failed={failed} total_elapsed={time.monotonic() - t_start:.1f}s", flush=True)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    pw = sub.add_parser("worker")
    pw.add_argument("--arm", required=True, choices=list(common.ABLATIONS))
    pw.add_argument("--seed", type=int, required=True)
    pw.add_argument("--steps", type=int, default=common.STEPS)
    pw.add_argument("--device", default="cpu", choices=["cpu", "cuda"])

    pr = sub.add_parser("run")
    pr.add_argument("--workers", type=int, default=4)
    pr.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    pr.add_argument("--arms", default="no_gnn,no_temporal,no_grc")
    pr.add_argument("--seeds", default="1,2,3,4")
    pr.add_argument("--steps", type=int, default=common.STEPS)

    args = ap.parse_args()
    if args.mode == "worker":
        train_single(args.arm, args.seed, args.steps, args.device)
        return 0
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    return run_all(args.workers, args.device, arms, seeds, args.steps)


if __name__ == "__main__":
    raise SystemExit(main())

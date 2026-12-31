# -*- coding: utf-8 -*-
"""End-to-end unattended pipeline for ablation_20261127: traces -> train -> eval -> analyze."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_step(cmd: list[str]) -> None:
    print("PIPELINE_STEP:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-workers", type=int, default=4)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--cells", default="n20_M4,n20_M8")
    args = ap.parse_args()

    py = sys.executable
    run_step([py, "-X", "utf8", "-B", str(HERE / "prepare_traces.py")])
    run_step([py, "-X", "utf8", "-B", str(HERE / "train_ablation.py"), "run",
              "--workers", str(args.train_workers), "--device", "cpu",
              "--arms", "no_gnn,no_temporal,no_grc", "--seeds", "1,2,3,4"])
    run_step([py, "-X", "utf8", "-B", str(HERE / "eval_ablation.py"), "run",
              "--workers", str(args.eval_workers), "--arms", "full,no_gnn,no_temporal,no_grc",
              "--cells", args.cells, "--seeds", "1,2,3,4"])
    run_step([py, "-X", "utf8", "-B", str(HERE / "analyze_ablation.py"), "--cells", args.cells])
    print("PIPELINE_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

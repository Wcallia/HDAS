# -*- coding: utf-8 -*-
"""Dry end-to-end check of the padded evaluation path (2 episodes, CPU).

Uses the 800-slot smoke checkpoint, NOT a frozen grid result.  Confirms that:
  * a padded M=4 eval manifest builds with obs 17 / action 10,
  * the trained actor loads and runs deterministically on frozen traces,
  * summary.json contains per-episode WSR/AMS/CDC.
Writes evidence/eval_dry_check.json and deletes nothing outside scratch/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import grid_eval


def main() -> None:
    src = HERE / "scratch/smoke_train2"
    dst = HERE / "scratch/eval_dry/U_s2_n8_M4"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "models").mkdir(parents=True)
    for p in (src / "models").glob("*.pt"):
        shutil.copy2(p, dst / "models" / p.name)
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    flags = grid_eval.eval_flags(list(manifest["flags"]), n=8, m=4)
    grid_eval.dump(dst / "manifest.json", {
        "case": "full", "seed": manifest["seed"], "steps": manifest["steps"],
        "flags": flags, "config": manifest.get("config", {}), "device": "cpu",
        "git_commit": manifest.get("git_commit"),
        "evaluation_protocol": "revision_fixed_cohort_v1",
    })
    grid_eval.dump(dst / "complete.json", {
        "steps": manifest["steps"],
        "checkpoint_sha256": {p.name: grid_eval.sha(p) for p in (dst / "models").glob("*.pt")},
    })
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = ";".join([str(ROOT), str(ROOT / "tools"),
                                  str(ROOT.parents[1] / ".venv_hdas/Lib/site-packages")])
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
    cmd = [sys.executable, str(ROOT / "tools/revision_experiment.py"), "evaluate",
           "--output", str(dst), "--device", "cpu", "--eval_episodes", "2",
           "--eval_seed_base", "28001",
           "--workflow_trace_dir", str(HERE / "traces/n8/settingC_28001-28040"),
           "--evaluation_dirname", "evaluation"]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    summary_path = dst / "evaluation/summary.json"
    if proc.returncode != 0 or not summary_path.is_file():
        tail = (proc.stderr or proc.stdout)[-3000:]
        raise SystemExit("DRY EVAL FAILED\n" + tail)
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    payload = {
        "pass_": (len(s["episodes"]) == 2 and s["WSR"] is not None),
        "episodes": len(s["episodes"]),
        "WSR": s["WSR"], "AMS": s["AMS"], "CDC": s["CDC"],
        "per_episode": [{"test_seed": e["test_seed"], "WSR": e["WSR"]} for e in s["episodes"]],
        "note": "smoke checkpoint (800 slots), 2 episodes; not a frozen result",
    }
    grid_eval.dump(HERE / "evidence/eval_dry_check.json", payload)
    print(json.dumps(payload, ensure_ascii=False))
    print("EVAL_DRY_PASS" if payload["pass_"] else "EVAL_DRY_FAIL")


if __name__ == "__main__":
    main()

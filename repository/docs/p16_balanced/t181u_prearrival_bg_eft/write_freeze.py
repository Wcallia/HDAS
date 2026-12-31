# -*- coding: utf-8 -*-
"""Write FREEZE_MANIFEST.json from on-disk official artefacts and t181 scripts."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common import (
    DOC, ROOT, SEED_END, SEED_START, N_EPISODES, N_JOBS, SCENARIOS, SETTINGS,
    SEEDS_A, OUT, POINTER, PROTO, EVAL_WORKERS, EVAL_JOB_CAP_S, ACTION_SELECTION,
    HEFT_TIE, FIXED_STEP, a_checkpoint, a_source, dump, sha256_file, jobs, job_name,
)


OFFICIAL_CODE = [
    ROOT / "tools" / "revision_experiment.py",
    ROOT / "tools" / "generate_workflow_traces.py",
    ROOT / "onpolicy" / "utils" / "eft_rule_placement.py",
    ROOT / "onpolicy" / "envs" / "my" / "core.py",
    ROOT / "onpolicy" / "envs" / "my" / "execution_lifecycle.py",
    ROOT / "onpolicy" / "envs" / "my" / "workflow_trace.py",
    ROOT / "onpolicy" / "envs" / "my" / "environment.py",
    ROOT / "onpolicy" / "envs" / "my" / "visualize.py",
]

T181_FILES = [
    DOC / "PROTOCOL.md",
    DOC / "SEED_AUDIT.md",
    DOC / "BUDGET.md",
    DOC / "common.py",
    DOC / "t181u_lib.py",
    DOC / "t181u_hooks.py",
    DOC / "t181u_entry.py",
    DOC / "test_t181u_synthetic.py",
    DOC / "run_t181u.py",
    DOC / "analyze_t181u.py",
    DOC / "write_freeze.py",
]


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def hash_dir_files(folder: Path) -> dict:
    out = {}
    for p in sorted(folder.iterdir()):
        if p.is_file():
            out[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def main():
    tz = ZoneInfo("Asia/Shanghai")
    now = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    parent = git_head()
    code = {}
    for p in OFFICIAL_CODE:
        if not p.is_file():
            raise SystemExit(f"missing official file: {p}")
        code[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
    t181 = {}
    for p in T181_FILES:
        if not p.is_file():
            raise SystemExit(f"missing t181 file: {p}")
        t181[p.name] = sha256_file(p)
    checkpoints = {}
    for seed in SEEDS_A:
        ck = a_checkpoint(seed)
        src = a_source(seed)
        if not ck.is_dir():
            raise SystemExit(f"missing checkpoint: {ck}")
        checkpoints[f"A_s{seed}"] = {
            "checkpoint": str(ck),
            "source": str(src),
            "files": hash_dir_files(ck),
            "manifest_sha256": sha256_file(src / "manifest.json") if (src / "manifest.json").is_file() else None,
            "fixed_step": FIXED_STEP,
        }
    man = {
        "title": "t181u pre-arrival background EFT paired replay freeze",
        "time_asia_shanghai": now,
        "timezone": "Asia/Shanghai (UTC+8)",
        "parent_commit": parent,
        "freeze_commit": None,
        "note_freeze_commit": "Filled after the freeze git commit; generate/eval require FREEZE_MANIFEST.json to be in HEAD.",
        "experiment_identity": "development paired replay, not a P16 official acceptance gate",
        "historical_judgments_unchanged": [
            "P16 B-arm FAIL",
            "P14/P15 FAIL",
            "t163u 25001-25020 A-arm FAIL",
            "t178u 26001-26200 official A n=200 FAIL",
        ],
        "hypothesis_source_only": "26001-26200",
        "sealed_untouched": ["21001-21020", "23001-23020"],
        "input_range": [SEED_START, SEED_END],
        "n_episodes": N_EPISODES,
        "scenarios": list(SCENARIOS),
        "settings": SETTINGS,
        "job_count": N_JOBS,
        "jobs": [job_name(*j) for j in jobs()],
        "output_root": str(OUT),
        "pointer": str(POINTER),
        "protocol": PROTO,
        "eval_workers": EVAL_WORKERS,
        "eval_job_cap_s": EVAL_JOB_CAP_S,
        "action_selection": ACTION_SELECTION,
        "heft_tie": HEFT_TIE,
        "visual_skip": "HDAS_T178U_SKIP_VISUAL_RENDER=1 (existing t178 display-only patch; not modified this round)",
        "A_checkpoints": checkpoints,
        "official_code_sha256": code,
        "t181_file_sha256": t181,
        "pairing": {
            "unit": "independent input blocks N, not 4N",
            "dI_j": "mean over 4 checkpoints of (WSR_I - WSR_A) on input j",
            "dAE_j": "mean over 4 checkpoints of (WSR_A - WSR_EFT) on input j; EFT shared",
            "interval": "two-sided 95% Student-t CI, df=N-1",
            "A4_average": "equal-weight mean of four checkpoints",
        },
        "followup_rule": "see PROTOCOL.md; proceed only if slack3 4-ckpt mean (I-A)>0, all four ckpt means>0, paired CI entirely above 0, flip accounting identity holds, and first-arrival snapshot correspondence majority holds; else stop, no training",
        "traces_not_yet_generated": True,
    }
    dest = DOC / "FREEZE_MANIFEST.json"
    dump(dest, man)
    print("WROTE", dest, "parent", parent, "time", now, flush=True)


if __name__ == "__main__":
    main()

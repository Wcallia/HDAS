"""Build FREEZE_MANIFEST.json from official checkpoints and this directory. No 25001 I/O."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common import (
    BASELINE_JSON, FLAT_SEED, MADQN_SEED, PARENT_COMMIT, PYTHON, ROOT, SEEDS_A,
    TRAIN_INTEGRITY, a_checkpoint, dump, load, require, sha256_file, sha256_tree_pt,
)
from common import DOC

SH = timezone(timedelta(hours=8))


def pip_versions(py):
    code = (
        "import importlib.metadata as m, sys, json, numpy, torch\n"
        "import scipy\n"
        "mods=['numpy','scipy','torch','networkx']\n"
        "print(json.dumps({'executable':sys.executable,'version':sys.version,"
        "'packages':{k:m.version(k) for k in mods}}))"
    )
    out = subprocess.check_output([str(py), "-c", code], text=True)
    import json
    return json.loads(out)


def main():
    ti = load(TRAIN_INTEGRITY)
    a_models = {}
    for cand in ti["candidates"]:
        if cand["arm"] != "A":
            continue
        seed = int(cand["seed"])
        ck = Path(cand["checkpoint"])
        require(ck.resolve() == a_checkpoint(seed).resolve(), f"A{seed} path drift {ck} vs {a_checkpoint(seed)}")
        disk = sha256_tree_pt(ck)
        rec = cand["sha256"]
        require(disk == rec, f"A{seed} hash mismatch vs training_integrity")
        extras = sorted(p.name for p in ck.iterdir() if p.is_file() and p.suffix != ".pt")
        a_models[f"A_s{seed}"] = {
            "checkpoint": str(ck),
            "sha256": rec,
            "n_pt": len(rec),
            "extra_non_pt": extras,
            "initial_matches": cand.get("initial_matches"),
            "flags_match": cand.get("flags_match"),
            "slots": cand.get("slots"),
        }
    require(set(a_models) == {f"A_s{s}" for s in SEEDS_A}, "missing A seeds")

    base = load(BASELINE_JSON)["baselines"]
    baselines = {}
    for key, seed in (("flat_s1", FLAT_SEED), ("madqn_s1", MADQN_SEED)):
        rec = base[key]
        models = Path(rec["models"])
        disk = sha256_tree_pt(models)
        require(disk == rec["sha256"], key + " hash mismatch vs BASELINE.json")
        man = Path(rec["path"]) / "manifest.json"
        man_sha = sha256_file(man)
        require(man_sha == rec["manifest_sha"], key + " manifest sha mismatch")
        baselines[key] = {
            "path": rec["path"],
            "models": rec["models"],
            "sha256": rec["sha256"],
            "manifest_sha": rec["manifest_sha"],
            "disk_verified": True,
        }

    script_hashes = {}
    for p in sorted(DOC.glob("*.py")) + sorted(DOC.glob("*.md")):
        if p.name.startswith("SCAN_") or p.name in {"FREEZE_MANIFEST.md", "FREEZE_MANIFEST.json", "FREEZE_COMMIT.json"}:
            continue
        if p.is_file():
            script_hashes[p.name] = sha256_file(p)

    versions = pip_versions(PYTHON)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    status = subprocess.check_output(["git", "status", "--short", "--branch"], cwd=str(ROOT), text=True)
    freeze = {
        "title": "t159u P16 A-arm independent validation freeze (post-hoc selection of A; not a P16 preregistered pass)",
        "time_asia_shanghai": datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "parent_commit": PARENT_COMMIT,
        "head_at_freeze_write": head,
        "historical_judgments_unchanged": ["P16 B-arm development FAIL", "P14 FAIL", "P15 FAIL"],
        "not_acceptance_gates_this_round": [
            "each of four A seeds beats all baselines",
            "per-scenario A-mean vs EFT >= -2pp",
        ],
        "job_count": {"arms": 8, "scenarios": 4, "jobs": 32, "episode_records": 640},
        "input_range": "25001-25020",
        "sealed_untouched": ["21001-21020", "23001-23020"],
        "A_checkpoints": a_models,
        "baselines": baselines,
        "baseline_seed_selection": {
            "source": str(ROOT / "docs/p16_balanced/recovery/actual_restart3/exact_gate_check.json"),
            "metric": "protocol A macro WSR_w exact Fraction",
            "flat": "unique best flat_s1 = 328397189/665121600",
            "madqn": "unique best madqn_s1 = 19638435599/46558512000",
            "reselected_on_25001": False,
        },
        "code": {
            "python": versions,
            "platform": platform.platform(),
            "script_sha256": script_hashes,
            "training_integrity_sha256": sha256_file(TRAIN_INTEGRITY),
            "baseline_json_sha256": sha256_file(BASELINE_JSON),
            "generate_tool": "tools/generate_workflow_traces.py",
            "eval_entry": "tools/revision_experiment.py evaluate; MADQN train_adapted_madqn_settingA.py evaluate",
        },
        "action_selection": {
            "learned": "deterministic_argmax under torch.no_grad",
            "heft_tie": "min-EFT, lowest action index on ties; env-fixed task order",
            "cloud_greedy": "workload > 1e6 cycles -> cloud, else nearest edge; non-legacy",
        },
        "git_status_short": status,
        "untracked_draft_errata": "HASH_ERRATA_UNTRACKED_DRAFT.md; wrong A2-A4 hashes not used",
    }
    dump(DOC / "FREEZE_MANIFEST.json", freeze)
    print("WROTE", DOC / "FREEZE_MANIFEST.json", flush=True)


if __name__ == "__main__":
    main()

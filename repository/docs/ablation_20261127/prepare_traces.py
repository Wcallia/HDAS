# -*- coding: utf-8 -*-
"""Generate and freeze independent evaluation traces 34001-34100 for ablation_20261127."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


def generate_set(n_tasks: int) -> dict:
    out_root = common.OUT / "traces" / f"n{n_tasks}"
    trace_dir = out_root / f"settingC_{common.TEST_START}-{common.TEST_START + common.TEST_N - 1}"
    manifest_path = trace_dir / "manifest.json"
    if not manifest_path.is_file():
        cmd = [
            sys.executable, "-X", "utf8", "-B",
            str(common.ROOT / "tools/generate_workflow_traces.py"),
            "--preset", "settingC",
            "--seed_start", str(common.TEST_START),
            "--seed_end", str(common.TEST_START + common.TEST_N - 1),
            "--deadline_slack", "10",
            "--dag_ratio", "10",
            "--dag_num_tasks", str(n_tasks),
            "--out_root", str(out_root),
        ]
        subprocess.check_call(cmd, cwd=common.ROOT, env=common.child_env())
    files = sorted(trace_dir.glob("test_seed_*.json"))
    assert len(files) == common.TEST_N, f"expected {common.TEST_N}, got {len(files)}"
    return {
        "n_tasks": n_tasks,
        "dir": str(trace_dir),
        "n_files": len(files),
        "manifest_sha256": common.sha256_file(manifest_path),
        "file_sha256": {p.name: common.sha256_file(p) for p in files},
    }


def main() -> int:
    common.OUT.mkdir(parents=True, exist_ok=True)
    info = {
        "seed_start": common.TEST_START,
        "seed_end": common.TEST_START + common.TEST_N - 1,
        "n_episodes": common.TEST_N,
        "sets": {
            "n20": generate_set(20),
            "n8": generate_set(8),
        },
    }
    common.dump_json(HERE / "evidence/TRACE_HASHES.json", info)
    print(json.dumps({k: {"n_files": v["n_files"], "manifest_sha256": v["manifest_sha256"]}
                      for k, v in info["sets"].items()}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

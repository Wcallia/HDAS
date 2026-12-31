# -*- coding: utf-8 -*-
"""Shared helpers, paths, flags and integrity utilities for ablation_20261127."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT.parents[1]
OUT = PROJECT / "data/revision_runs_20261024/ablation_20261127"
GRID_DIR = ROOT / "docs/grid_20261121"

SEEDS = [1, 2, 3, 4]
STEPS = 32000
TEST_START = 34001
TEST_N = 100

CELLS = {
    "n20_M4": (20, 4),
    "n20_M8": (20, 8),
    "n8_M4": (8, 4),
    "n8_M8": (8, 8),
}

ABLATIONS = {
    "no_gnn": ["--no_gnn_fusion"],
    "no_temporal": ["--no_temporal_encoder"],
    "no_grc": ["--no_hierarchical_critic"],
}

ALL_ARMS = ["full", "no_gnn", "no_temporal", "no_grc"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([
        str(ROOT),
        str(ROOT / "tools"),
        str(PROJECT / ".venv_hdas/Lib/site-packages"),
    ])
    env.update({
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "P1_SKIP_ROLLOUT_DUMP": "1",
        "HDAS_T178U_SKIP_VISUAL_RENDER": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    return env


def setup_sys_path() -> None:
    import sys
    sys.path[:0] = [
        str(ROOT / "tools"),
        str(ROOT),
        str(PROJECT / ".venv_hdas/Lib/site-packages"),
    ]
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["P1_SKIP_ROLLOUT_DUMP"] = "1"
    os.environ["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"


def base_u_flags(seed: int, steps: int = STEPS) -> list[str]:
    """Exact training flags matching docs/grid_20261121/runs/U_s1..U_s4."""
    u1 = load_json(GRID_DIR / "runs/U_s1/manifest.json")
    flags = [str(x) for x in u1["flags"]]
    out = []
    i = 0
    while i < len(flags):
        if flags[i] == "--seed":
            out += ["--seed", str(seed)]
            i += 2
        elif flags[i] == "--num_env_steps":
            out += ["--num_env_steps", str(steps)]
            i += 2
        elif flags[i] == "--c0_r1_save_every_slots":
            out += ["--c0_r1_save_every_slots", "8000"]
            i += 2
        else:
            out.append(flags[i])
            i += 1
    return out


def strip_flags(flags: list[str], valued=(), switches=()) -> list[str]:
    out = []
    i = 0
    while i < len(flags):
        if flags[i] in valued:
            i += 2
        elif flags[i] in switches:
            i += 1
        else:
            out.append(flags[i])
            i += 1
    return out


def training_flags(arm: str, seed: int, steps: int = STEPS) -> list[str]:
    flags = base_u_flags(seed, steps)
    if arm != "full":
        flags = flags + list(ABLATIONS[arm])
    return flags


def eval_flags_from_train(train_flags: list[str], cell_id: str) -> list[str]:
    n, m = CELLS[cell_id]
    flags = strip_flags(
        train_flags,
        valued=["--num_servers", "--dag_num_tasks"],
        switches=["--train_grid_mix", "--train_grid_balanced"],
    )
    flags += ["--num_servers", str(m), "--dag_num_tasks", str(n)]
    return flags

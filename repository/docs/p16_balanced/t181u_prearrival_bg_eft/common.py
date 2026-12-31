# -*- coding: utf-8 -*-
"""t181u paths, identities, and helpers. Do not generate traces until freeze commit exists."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
OUT = Path(r"D:\hdas_t181u\p16_dev_prearrival_27001_20261121")
POINTER = DATA / "p16_dev_prearrival_27001_20261121.pointer.md"
SCRATCH = Path(r"D:\hdas_t181u\t181u_scratch")

SEEDS_A = (1, 2, 3, 4)
SCENARIOS = ("slack3", "stress")
SETTINGS = {"slack3": (3, 8, 10), "stress": (3, 12, 20)}
SEED_START, SEED_END = 27001, 27040
N_EPISODES = 40
N_CHECKPOINTS = 4
# 8 A + 2 EFT + 8 intervention
N_JOBS = 18
PROTO = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2"
EVAL_WORKERS = 4
EVAL_JOB_CAP_S = 28800
TRACE_CAP_S = 1800
ACTION_SELECTION = "deterministic_argmax"
HEFT_TIE = "min-EFT, lowest action index on ties; env-fixed task order"
FIXED_STEP = 8000

# Stream offsets from onpolicy/envs/my/workflow_trace.py (do not invent new ones)
ARRIVAL_STREAM_OFFSET = 900000
ASSIGN_STREAM_OFFSET = 700000
TASK_TYPE_STREAM_OFFSET = 800000
DAG_STREAM_OFFSET = 0
MOBILITY_STREAM_OFFSET = 600000
CHANNEL_STREAM_OFFSET = 500000
INIT_POS_STREAM_OFFSET = 400000
STREAM_OFFSETS = (
    DAG_STREAM_OFFSET,
    INIT_POS_STREAM_OFFSET,
    CHANNEL_STREAM_OFFSET,
    MOBILITY_STREAM_OFFSET,
    ASSIGN_STREAM_OFFSET,
    TASK_TYPE_STREAM_OFFSET,
    ARRIVAL_STREAM_OFFSET,
)

# Occupied identity ranges (training, eval, diagnosis generators). Sealed must stay untouched.
SEALED_RANGES = ((21001, 21020), (23001, 23020))
OCCUPIED_RANGES = (
    (1, 4),
    (10001, 10060),
    (11001, 11020),
    (12001, 12020),
    (13001, 13020),
    (14001, 14020),
    (15001, 15060),
    (16001, 16020),
    (17001, 19020),
    (19901, 19904),
    (20001, 20040),
    (21001, 21020),
    (21901, 21904),
    (21911, 21911),
    (22001, 22020),
    (23001, 23020),
    (24001, 24020),
    (25001, 25020),
    (25931, 25938),
    (26001, 26200),
    (26931, 26931),
)
# 26001-26200 is hypothesis source only; not a development or confirmation set.
HYPOTHESIS_SOURCE_RANGE = (26001, 26200)
USED_NOT_NEW = ((24001, 24020), (25001, 25020), (26001, 26200))

# Pre-registered follow-up numerical tolerance for flip accounting identity.
ACCOUNTING_ATOL = 1e-12


def a_checkpoint(seed: int) -> Path:
    return DATA / "p16_balanced_20261117" / "train" / f"A_s{seed}" / "models" / "checkpoint_slots_8000"


def a_source(seed: int) -> Path:
    return DATA / "p16_balanced_20261117" / "train" / f"A_s{seed}"


def trace_dir(scenario: str) -> Path:
    return OUT / "traces" / scenario / f"settingC_{SEED_START}-{SEED_END}"


def jobs():
    """Official job list: A, shared EFT (heft), intervention I, scenes slack3 and stress."""
    out = []
    for sc in SCENARIOS:
        for seed in SEEDS_A:
            out.append(("A", seed, sc))
        out.append(("heft", 0, sc))
        for seed in SEEDS_A:
            out.append(("I", seed, sc))
    return out


def job_name(arm, seed, sc):
    return f"{arm}_s{seed}_{sc}" if seed else f"{arm}_{sc}"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def dump(p: Path, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def seed_occupied(seed: int) -> bool:
    for a, b in OCCUPIED_RANGES:
        if a <= int(seed) <= b:
            return True
    return False


def stream_collision(a: int, b: int) -> bool:
    """Collision iff the difference equals a difference of official stream offsets."""
    delta = int(a) - int(b)
    offs = set(STREAM_OFFSETS)
    for x in offs:
        for y in offs:
            if delta == (x - y):
                return True
    return False

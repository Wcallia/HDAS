"""Frozen specification, paths, limits, and shared functions for P16 Arm-A independent blind test."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[1]

# Ensure project and python dependencies are first in path
sys.path[:0] = [
    str(ROOT / "tools"),
    str(ROOT.parents[1] / ".venv_hdas/Lib/site-packages"),
    str(ROOT),
    str(DOC),
    str(HERE),
]

DATA = ROOT.parents[1] / "data/revision_runs_20261024"
OUT = DATA / "p16_a_blind_20261119"
BLIND_DIR = HERE / "blind"
TRACE_DIR = OUT / "traces"
EVAL_DIR = OUT / "eval"

SEEDS_A = (1, 2, 3, 4)
SEEDS_BASELINE = (1, 2, 3)
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
SETTINGS = {
    "C0": (10, 8, 10),
    "slack3": (3, 8, 10),
    "ratio20": (10, 8, 20),
    "stress": (3, 12, 20),
}

BLIND_START = 25001
BLIND_END = 25020
NUM_EPISODES = 20

EVAL_JOB_CAP = 1800.0  # seconds per job
EVAL_WORKERS = 4       # concurrency
PROTO = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2"


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def trace_sc_dir(sc):
    return TRACE_DIR / sc / f"settingC_{BLIND_START}-{BLIND_END}"


def source(arm, seed):
    if arm == "A":
        return DATA / "p16_balanced_20261117/train" / f"A_s{seed}"
    return DATA / "p14_eft_kl_20261112/baselines" / f"{arm}_s{seed}"


def model_dir(arm, seed):
    p = source(arm, seed)
    if arm == "A":
        return p / "models/checkpoint_slots_8000"
    if arm == "madqn":
        return p / "checkpoints/slots_24000/models"
    return p / "models"


def jobs():
    controls = [("heft", 0), ("cloud_greedy", 0)]
    learned = [("A", s) for s in SEEDS_A]
    learned += [(arm, s) for arm in ("flat", "madqn") for s in SEEDS_BASELINE]
    return [(arm, s, sc) for arm, s in controls + learned for sc in SCENARIOS]


def job_name(arm, seed, sc):
    return f"{arm}_s{seed}_{sc}" if seed else f"{arm}_{sc}"

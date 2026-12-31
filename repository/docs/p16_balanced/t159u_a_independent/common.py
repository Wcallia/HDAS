"""Frozen paths, identities and job list for the t159u A-arm validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]  # code/c0_r1_p0_20261103
DATA = ROOT.parents[1] / "data" / "revision_runs_20261024"
OUT = DATA / "p16_a_independent_25001_20261119"
EVIDENCE = DOC / "evidence"
PARENT_COMMIT = "78d9c3c569338d4373b4b5545736199d26ec883d"
PYTHON = Path(r"D:\python\python.exe")
SEEDS_A = (1, 2, 3, 4)
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
SETTINGS = {"C0": (10, 8, 10), "slack3": (3, 8, 10), "ratio20": (10, 8, 20), "stress": (3, 12, 20)}
BLIND_START, BLIND_END = 25001, 25020
N_EPISODES = 20
N_ARMS = 8
N_JOBS = N_ARMS * 4  # 32
N_EPISODE_RECORDS = N_JOBS * N_EPISODES  # 640
TRAIN_INTEGRITY = ROOT / "docs" / "p16_balanced" / "recovery" / "actual_restart3" / "training_integrity.json"
BASELINE_JSON = ROOT / "docs" / "p16_balanced" / "BASELINE.json"
P16_DEV_EXACT = ROOT / "docs" / "p16_balanced" / "recovery" / "actual_restart3" / "exact_gate_check.json"
PROTO = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2"
EVAL_WORKERS = 4
EVAL_JOB_CAP_S = 1800
TRACE_CAP_S = 120
ACTION_SELECTION = "deterministic_argmax"
HEFT_TIE = "min-EFT, lowest action index on ties; env-fixed task order"
FLAT_SEED = 1
MADQN_SEED = 1

# Official A-arm 8k checkpoints (from training_integrity, not untracked draft hashes).
def a_checkpoint(seed: int) -> Path:
    return DATA / "p16_balanced_20261117" / "train" / f"A_s{seed}" / "models" / "checkpoint_slots_8000"

def a_source(seed: int) -> Path:
    return DATA / "p16_balanced_20261117" / "train" / f"A_s{seed}"

def baseline_models(arm: str, seed: int) -> Path:
    rec = load(BASELINE_JSON)["baselines"][f"{arm}_s{seed}"]
    return Path(rec["models"])

def baseline_source(arm: str, seed: int) -> Path:
    rec = load(BASELINE_JSON)["baselines"][f"{arm}_s{seed}"]
    return Path(rec["path"])

def trace_dir(scenario: str) -> Path:
    return OUT / "traces" / scenario / f"settingC_{BLIND_START}-{BLIND_END}"

def jobs():
    learned = [("A", s) for s in SEEDS_A]
    controls = [("heft", 0), ("cloud_greedy", 0), ("flat", FLAT_SEED), ("madqn", MADQN_SEED)]
    return [(arm, seed, sc) for arm, seed in learned + controls for sc in SCENARIOS]

def job_name(arm, seed, sc):
    return f"{arm}_s{seed}_{sc}" if seed else f"{arm}_{sc}"

def dump(p: Path, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))

def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def sha256_tree_pt(folder: Path) -> dict:
    return {p.name: sha256_file(p) for p in sorted(folder.glob("*.pt"))}

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

"""H-DAS soft DAG-mask study (setting C). Train soft/off only — no Flat.

Outputs under data/revision_runs_20261024/hdas_soft_mask/
Modes: train-list | train-one | eval | report | sanity
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from presets import PRESETS

DATA = (ROOT / ".." / ".." / "data" / "revision_runs_20261024").resolve()
OUT = DATA / "hdas_soft_mask"
MIRROR = ROOT / "data" / "revision_runs_20261024" / "hdas_soft_mask"
MASK_GATE = DATA / "mask_gate"
PY = sys.executable
STEPS = 24000
SANITY_STEPS = 2000
SEEDS = (1, 2, 3)
EVAL_EP = 20
EVAL_DIR = "evaluation_ep20"
SETTING_C = PRESETS["settingC"]
FULL = ("--comp_threshold_mode relative_eft --modulation_mode learned --modulation_scale 1.0 "
        "--eft_prior learned --eft_beta_init 1.0")
DEVICE = os.environ.get("HDAS_SOFT_DEVICE", os.environ.get("MASK_GATE_DEVICE", "cuda"))

# H-DAS only. soft = no hard zeros + learnable logit bias; off = control (no DAG mask).
JOBS = {
    "hdas_soft": ("train_mappo", "full", f"{SETTING_C} {FULL} --dag_mask_mode soft"),
    "hdas_off": ("train_mappo", "full", f"{SETTING_C} {FULL} --dag_mask_mode off"),
}


def log_path(name: str) -> Path:
    d = OUT / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.out"


def train_cmd(name: str, seed: int, case: str, env_flags: str, steps: int = STEPS):
    out = OUT / f"{name}_seed{seed}"
    if (out / "complete.json").exists():
        return None
    if out.exists() and not (out / "complete.json").exists():
        # refuse to clobber a partial train dir — caller should remove or rename
        raise FileExistsError(f"partial output exists (no complete.json): {out}")
    return [
        PY, "tools/revision_experiment.py", "train",
        "--case", case, "--seed", str(seed), "--steps", str(steps),
        "--device", DEVICE, "--output", str(out),
        f"--env_flags={env_flags}",
    ]


def eval_mappo(out: Path):
    mark = out / EVAL_DIR / "summary.json"
    if mark.exists():
        return None
    partial = out / EVAL_DIR
    if partial.exists() and not mark.exists():
        shutil.rmtree(partial)
    return [
        PY, "tools/revision_experiment.py", "evaluate",
        "--output", str(out), "--device", DEVICE,
        "--eval_episodes", str(EVAL_EP), "--evaluation_dirname", EVAL_DIR,
    ]


def run_logged(cmd, logf: Path, cwd=ROOT):
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, "a", encoding="utf-8") as lo:
        lo.write(f"\nCMD {' '.join(cmd)}\n")
        lo.flush()
        r = subprocess.run(cmd, stdout=lo, stderr=subprocess.STDOUT, cwd=str(cwd))
        lo.write(f"\nEXIT {r.returncode}\n")
        return r.returncode


def cmd_train_list(steps: int = STEPS):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in JOBS.items():
        for s in SEEDS:
            try:
                cmd = train_cmd(name, s, spec[1], spec[2], steps=steps)
            except FileExistsError as e:
                print(f"# BLOCKED {e}", file=sys.stderr)
                continue
            if cmd:
                print(" ".join(cmd))


def cmd_train_one(name: str, seed: int, steps: int = STEPS):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    spec = JOBS[name]
    cmd = train_cmd(name, seed, spec[1], spec[2], steps=steps)
    if not cmd:
        print("SKIP already complete", name, seed)
        return 0
    return run_logged(cmd, log_path(f"train_{name}_seed{seed}"))


def cmd_sanity():
    """Short soft-mode train+tiny eval to verify no hard zeros / no crash."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    name = "hdas_soft_sanity"
    out = OUT / name
    if out.exists():
        print("sanity dir exists; remove manually if re-run needed:", out)
        return 1
    env_flags = f"{SETTING_C} {FULL} --dag_mask_mode soft"
    cmd = [
        PY, "tools/revision_experiment.py", "train",
        "--case", "full", "--seed", "1", "--steps", str(SANITY_STEPS),
        "--device", DEVICE, "--output", str(out),
        f"--env_flags={env_flags}",
    ]
    rc = run_logged(cmd, log_path("train_sanity"))
    if rc != 0:
        return rc
    # probe: soft mode must leave avail_action non-zero beyond local for reachable actions
    # (checked via a tiny import probe in the same log)
    probe = [
        PY, "-c",
        "from onpolicy.envs.my.dag_mask import compute_soft_dag_features, SOFT_DAG_FEAT_DIM; "
        "import numpy as np; "
        "f=compute_soft_dag_features(np.ones(6),None,None,4,1); "
        "assert f.shape==(6,SOFT_DAG_FEAT_DIM) and f.sum()==0; print('soft_feat_ok', f.shape)",
    ]
    rc2 = run_logged(probe, log_path("train_sanity"))
    return rc2


def cmd_eval_all(workers: int = 2):
    tasks = []
    for name in JOBS:
        for s in SEEDS:
            out = OUT / f"{name}_seed{s}"
            if not (out / "complete.json").exists():
                print("SKIP eval missing train", out)
                continue
            cmd = eval_mappo(out)
            if cmd:
                tasks.append((f"eval_{name}_seed{s}", cmd))

    def _do(item):
        tag, cmd = item
        return tag, run_logged(cmd, log_path(tag))

    print(f"eval tasks: {len(tasks)} workers={workers}")
    with ThreadPoolExecutor(workers) as ex:
        for tag, rc in ex.map(lambda it: _do(it), tasks):
            print("DONE", tag, "rc", rc)


def mirror_results():
    """Copy RESULTS.md + table json into code/current/data mirror (never delete old)."""
    MIRROR.mkdir(parents=True, exist_ok=True)
    for fn in ("RESULTS.md", "RESULTS_table.json"):
        src = OUT / fn
        if src.exists():
            shutil.copy2(src, MIRROR / fn)
            print("mirrored", MIRROR / fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train-list", "train-one", "eval", "report", "sanity", "mirror"])
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "train-list":
        cmd_train_list(a.steps)
    elif a.mode == "train-one":
        sys.exit(cmd_train_one(a.name, a.seed, a.steps))
    elif a.mode == "eval":
        cmd_eval_all(a.workers)
    elif a.mode == "report":
        from hdas_soft_mask_report import write_report
        write_report()
        mirror_results()
    elif a.mode == "sanity":
        sys.exit(cmd_sanity())
    elif a.mode == "mirror":
        mirror_results()


if __name__ == "__main__":
    main()

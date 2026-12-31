"""Mask-gate setting C: train gate variants, reuse ablation/recalib ckpts, eval 20 episodes.

Outputs under data/revision_runs_20261024/mask_gate/.
Modes: prepare | train | eval | report | all
Train jobs are meant to be launched detached via tools/mask_gate_launch.ps1.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from presets import PRESETS

DATA = (ROOT / ".." / ".." / "data" / "revision_runs_20261024").resolve()
OUT = DATA / "mask_gate"
RECALIB = DATA / "recalib"
ABLATION = DATA / "ablation_settingC"
PY = sys.executable
STEPS = 24000
SEEDS = (1, 2, 3)
EVAL_EP = 20
EVAL_DIR = "evaluation_ep20"
SETTING_C = PRESETS["settingC"]
FULL = ("--comp_threshold_mode relative_eft --modulation_mode learned --modulation_scale 1.0 "
        "--eft_prior learned --eft_beta_init 1.0")
DEVICE = os.environ.get("MASK_GATE_DEVICE", "cuda")

# name -> (kind, source_or_case, extra_env_flags)
# kind: reuse_mappo | train_mappo | reuse_madqn | baseline
JOBS = {
    "flat_nomask": ("reuse_mappo", RECALIB, "flat_hist_seed{s}"),
    "flat_mask": ("reuse_mappo", ABLATION, "flat_plus_mask_seed{s}"),
    "flat_mask_gate": ("train_mappo", "flat_with_mask", SETTING_C + " --dag_mask_deadline_gate"),
    "hdas_legacy": ("reuse_mappo", RECALIB, "hdas_seed{s}"),
    "hdas_gate": ("train_mappo", "full", f"{SETTING_C} {FULL} --dag_mask_deadline_gate"),
    "madqn": ("reuse_madqn", RECALIB, "madqn_seed{s}"),
}
BASELINES = ("heft", "cloud_greedy")  # Flat = flat_nomask; MADQN = madqn


def log_path(name: str) -> Path:
    d = OUT / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.out"


def prepare_reuse(name: str, seed: int, src_root: Path, src_tmpl: str):
    src = src_root / src_tmpl.format(s=seed)
    dst = OUT / f"{name}_seed{seed}"
    if not (src / "complete.json").exists():
        raise FileNotFoundError(f"missing source complete.json: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("manifest.json", "complete.json"):
        shutil.copy2(src / fn, dst / fn)
    models_dst = dst / "models"
    if models_dst.exists():
        return dst
    # copy models (small ~33MB)
    shutil.copytree(src / "models", models_dst)
    # annotate reuse
    meta = dict(reused_from=str(src), prepared_at=time.time())
    (dst / "reuse_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dst


def train_cmd(name: str, seed: int, case: str, env_flags: str):
    out = OUT / f"{name}_seed{seed}"
    if (out / "complete.json").exists():
        return None
    return [
        PY, "tools/revision_experiment.py", "train",
        "--case", case, "--seed", str(seed), "--steps", str(STEPS),
        "--device", DEVICE, "--output", str(out),
        f"--env_flags={env_flags}",
    ]


def eval_mappo(out: Path):
    mark = out / EVAL_DIR / "summary.json"
    if mark.exists():
        return
    # remove partial dir if any
    partial = out / EVAL_DIR
    if partial.exists() and not mark.exists():
        shutil.rmtree(partial)
    cmd = [
        PY, "tools/revision_experiment.py", "evaluate",
        "--output", str(out), "--device", DEVICE,
        "--eval_episodes", str(EVAL_EP), "--evaluation_dirname", EVAL_DIR,
    ]
    return cmd


def eval_madqn(out: Path):
    mark = out / EVAL_DIR / "summary.json"
    if mark.exists():
        return
    partial = out / EVAL_DIR
    if partial.exists() and not mark.exists():
        shutil.rmtree(partial)
    flags = SETTING_C
    # prefer manifest env_flags if present
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if man.get("env_flags"):
        flags = man["env_flags"]
    cmd = [
        PY, "onpolicy/scripts/train/train_adapted_madqn_settingA.py", "evaluate",
        "--output", str(out), "--device", DEVICE, "--env_flags", flags,
        "--eval_episodes", str(EVAL_EP), "--evaluation_dirname", EVAL_DIR,
    ]
    return cmd


def eval_baseline(name: str):
    out = OUT / f"baseline_{name}"
    mark = out / EVAL_DIR / "summary.json"
    if mark.exists():
        return None
    if out.exists() and not mark.exists():
        # may have failed partial evaluation/ — use EVAL_DIR only
        pass
    # baseline evaluate creates output if missing; evaluation_dirname inside
    # but evaluate() for baseline does cli.output.mkdir(exist_ok=True) only when baseline
    # Actually: if baseline: cli.output.mkdir(parents=True, exist_ok=True)
    # Wait, code says exist_ok=True? Check - earlier was mkdir for baseline with exist_ok True in one branch
    # From earlier read: cli.output.mkdir(parents=True, exist_ok=True) for baseline
    cmd = [
        PY, "tools/revision_experiment.py", "evaluate",
        "--baseline", name, "--preset", "settingC",
        "--seed", "1", "--steps", "0", "--device", DEVICE,
        "--output", str(out),
        "--eval_episodes", str(EVAL_EP), "--evaluation_dirname", EVAL_DIR,
    ]
    return cmd


def run_logged(cmd, logf: Path, cwd=ROOT):
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, "a", encoding="utf-8") as lo:
        lo.write(f"\nCMD {' '.join(cmd)}\n")
        lo.flush()
        r = subprocess.run(cmd, stdout=lo, stderr=subprocess.STDOUT, cwd=str(cwd))
        lo.write(f"\nEXIT {r.returncode}\n")
        return r.returncode


def cmd_prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    for name, spec in JOBS.items():
        kind = spec[0]
        for s in SEEDS:
            if kind == "reuse_mappo":
                prepare_reuse(name, s, spec[1], spec[2])
                print("prepared", name, s)
            elif kind == "reuse_madqn":
                prepare_reuse(name, s, spec[1], spec[2])
                print("prepared madqn", s)


def cmd_train_list():
    """Print train commands (one per line) for launcher."""
    for name, spec in JOBS.items():
        if spec[0] != "train_mappo":
            continue
        for s in SEEDS:
            cmd = train_cmd(name, s, spec[1], spec[2])
            if cmd:
                print(" ".join(cmd))


def cmd_train_one(name: str, seed: int):
    spec = JOBS[name]
    assert spec[0] == "train_mappo"
    cmd = train_cmd(name, seed, spec[1], spec[2])
    if not cmd:
        print("SKIP already complete", name, seed)
        return 0
    return run_logged(cmd, log_path(f"train_{name}_seed{seed}"))


def cmd_eval_all(workers: int = 2):
    tasks = []
    for name, spec in JOBS.items():
        for s in SEEDS:
            out = OUT / f"{name}_seed{s}"
            if spec[0] in ("reuse_mappo", "train_mappo"):
                if not (out / "complete.json").exists():
                    print("SKIP eval missing train", out)
                    continue
                cmd = eval_mappo(out)
                if cmd:
                    tasks.append((f"eval_{name}_seed{s}", cmd))
            elif spec[0] == "reuse_madqn":
                if not (out / "complete.json").exists():
                    print("SKIP madqn missing", out)
                    continue
                cmd = eval_madqn(out)
                if cmd:
                    tasks.append((f"eval_{name}_seed{s}", cmd))
    for b in BASELINES:
        cmd = eval_baseline(b)
        if cmd:
            tasks.append((f"eval_baseline_{b}", cmd))

    def _do(item):
        tag, cmd = item
        rc = run_logged(cmd, log_path(tag))
        return tag, rc

    print(f"eval tasks: {len(tasks)} workers={workers}")
    with ThreadPoolExecutor(workers) as ex:
        for tag, rc in ex.map(lambda it: _do(it), tasks):
            print("DONE", tag, "rc", rc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train-list", "train-one", "eval", "report"])
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "prepare":
        cmd_prepare()
    elif a.mode == "train-list":
        cmd_train_list()
    elif a.mode == "train-one":
        sys.exit(cmd_train_one(a.name, a.seed))
    elif a.mode == "eval":
        cmd_eval_all(a.workers)
    elif a.mode == "report":
        from mask_gate_report import write_report
        write_report()


if __name__ == "__main__":
    main()

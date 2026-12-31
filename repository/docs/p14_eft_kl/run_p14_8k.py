# -*- coding: utf-8 -*-
"""P14 4-seed 8k trainer. Sequential, resumable.

Waits until no Flat-MAPPO retrain job is using CUDA, then trains seed by seed
on CUDA so P14 numerics match P13 (CPU would not be comparable). Does not
start a Flat job; the baseline driver remains responsible for queueing
flat_s2/s3. If Flat starts again mid-wait we keep waiting.

Never overwrites a complete run. Interrupted incomplete dirs are moved aside
and that seed is retried. On NaN/program error the failing seed dir is left
in place, marked failed, and remaining seeds still run. No 24k, no best-seed
picking, no early stop.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p14_eft_kl_20261112")
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
RUNS = DATA / "runs_p14"
LOGDIR = DATA / "logs" / "train8k"
DOCS = ROOT / "docs" / "p14_eft_kl"
SEEDS = (1, 2, 3, 4)
STEPS = 8000
CORR_NAMES = (
    "act.action_out.linear.weight", "act.action_out.linear.bias",
    "p12_meta_head.2.weight", "p12_meta_head.2.bias",
    "heft_residual_head.2.weight", "heft_residual_head.2.bias",
)


def log(m):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + m
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "driver.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_beta():
    p = DOCS / "calibration_result.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    if not rec.get("pass"):
        raise RuntimeError("calibration did not pass; refusing 8k training")
    beta = float(rec["beta"])
    if not (beta > 0.0) or not math.isfinite(beta):
        raise RuntimeError("invalid frozen beta %r" % (beta,))
    return beta, rec


def cuda_flat_busy():
    script = DOCS / "run_baseline_retrain.py"
    r = subprocess.run([PY, str(script), "--status"], cwd=str(ROOT), capture_output=True, text=True)
    if r.returncode != 0:
        log("WARN retrain --status exit=%s stderr=%s" % (r.returncode, r.stderr[-300:]))
        return True
    try:
        payload = json.loads(r.stdout)
    except Exception:
        return True
    for job in payload.get("jobs") or []:
        if job.get("device") == "cuda" and job.get("status") in ("running", "pending"):
            return True
    return False


def wait_for_free_gpu():
    # Sequence behind remaining Flat-MAPPO 24k jobs (running or still queued)
    # so P14 8k never shares the GPU. The baseline watcher keeps queueing
    # flat_s2/s3; this driver only starts after they are all complete.
    while cuda_flat_busy():
        log("waiting for all Flat-MAPPO CUDA jobs to finish before starting P14 8k")
        time.sleep(60)


def correction_l2(models: Path):
    out = {"agents": [], "any_updated": False,
           "note": "init last-layer of correction heads is zero; L2 vs zeros equals final-vs-init for those tensors"}
    for aid in range(10):
        p = models / ("actor_agent%d.pt" % aid)
        if not p.is_file():
            continue
        sd = torch.load(p, map_location="cpu", weights_only=True)
        rec = {"agent": aid, "present": {}, "l2": {}, "maxabs": {}}
        for n in CORR_NAMES:
            if n in sd:
                t = sd[n].detach().float()
                l2 = float(t.pow(2).sum().sqrt().item())
                mx = float(t.abs().max().item())
                rec["present"][n] = True
                rec["l2"][n] = l2
                rec["maxabs"][n] = mx
                if l2 > 0.0:
                    out["any_updated"] = True
            else:
                rec["present"][n] = False
        out["agents"].append(rec)
    return out


def seed_cmd(seed, outdir, beta):
    env_flags = (
        "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 "
        "--c0_r1_save_every_slots 2000 --cloud_max_concurrency 2 "
        "--train_scenario_mix --eft_fixed_prior --eft_fixed_prior_scale 6.978305848598663 "
        "--eft_kl_beta %s" % beta
    )
    return [
        PY, str(ROOT / "tools" / "revision_experiment.py"), "train",
        "--case", "full", "--seed", str(seed), "--steps", str(STEPS),
        "--device", "cuda", "--preset", "settingC",
        "--output", str(outdir),
        "--env_flags", env_flags,
    ]


def run_seed(seed, beta):
    outdir = RUNS / ("seed%d" % seed)
    summ_path = LOGDIR / ("seed%d_summary.json" % seed)
    if (outdir / "complete.json").is_file():
        log("SKIP seed %d already complete" % seed)
        rec = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.is_file() else {"seed": seed, "status": "already_complete"}
        return rec
    if outdir.exists():
        bak = RUNS / "_interrupted" / ("seed%d_%s" % (seed, time.strftime("%Y%m%d_%H%M%S")))
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(outdir), str(bak))
        log("moved incomplete seed %d to %s" % (seed, bak))
    wait_for_free_gpu()
    cmd = seed_cmd(seed, outdir, beta)
    lg = LOGDIR / ("seed%d.log" % seed)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "KMP_DUPLICATE_LIB_OK": "TRUE", "P1_SKIP_ROLLOUT_DUMP": "1"}
    for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    log("TRAIN seed %d beta=%s" % (seed, beta))
    t0 = time.time()
    with open(lg, "w", encoding="utf-8") as f:
        f.write("CMD " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    rec = {"seed": seed, "exit_code": p.returncode, "wall_seconds": dt, "output": str(outdir), "log": str(lg), "beta": beta}
    if p.returncode != 0:
        rec["status"] = "failed"
        tail = "\n".join(lg.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        rec["tail"] = tail
        log("FAIL seed %d exit=%s wall=%.1f\n%s" % (seed, p.returncode, dt, tail))
        dump(summ_path, rec)
        dump(outdir / "TRAIN_FAILED.json", rec)
        return rec
    comp = json.loads((outdir / "complete.json").read_text(encoding="utf-8"))
    rec["complete_seconds"] = comp.get("seconds")
    rec["checkpoint_sha256"] = comp.get("checkpoint_sha256")
    corr = correction_l2(outdir / "models")
    rec["correction"] = corr
    rec["status"] = "ok" if corr.get("any_updated") else "ok_but_correction_unmoved"
    if not corr.get("any_updated"):
        log("WARN seed %d finished but correction last-layer L2 is still 0" % seed)
    log("OK seed %d wall=%.1f correction_updated=%s" % (seed, dt, corr.get("any_updated")))
    dump(summ_path, rec)
    return rec


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    beta, cal = load_beta()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    log("P14 8k driver start git=%s beta=%s seeds=%s" % (git, beta, list(SEEDS)))
    status = {"git_commit": git, "beta": beta, "seeds": [], "started": time.strftime("%Y-%m-%d %H:%M:%S"), "zone": "Asia/Shanghai"}
    dump(LOGDIR / "driver_status.json", status)
    failed = False
    for seed in SEEDS:
        rec = run_seed(seed, beta)
        status["seeds"].append(rec)
        dump(LOGDIR / "driver_status.json", status)
        if rec.get("status") not in ("ok", "already_complete"):
            failed = True
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["pass"] = (not failed) and all(s.get("status") in ("ok", "already_complete") for s in status["seeds"])
    dump(LOGDIR / "driver_status.json", status)
    log("DONE pass=%s" % status["pass"])
    return 0 if status["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())

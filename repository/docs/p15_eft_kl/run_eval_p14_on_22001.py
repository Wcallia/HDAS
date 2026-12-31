# -*- coding: utf-8 -*-
"""t157u: evaluate frozen P14 8k checkpoints on existing 22001-22020 traces.

Exactly 16 jobs (P14 seeds 1-4 x C0/slack3/ratio20/stress). Same official
entry as docs/p15_eft_kl/run_eval_22001.py (tools/revision_experiment.py
evaluate). Uses each P14 seed's own training manifest flags with
--eft_kl_beta dropped at inference, plus the official scenario flags.

Does NOT generate or rewrite traces. Does NOT re-evaluate P15 or baselines.
Writes to a new directory; never overwrites evals_8k_22001 or evals_8k_20001.
Never touches 21001-21020 or 23001-23020. Resumable: skip completed
summary.json; move incomplete dirs aside; never delete; never start a
duplicate process for a job that already has a summary.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P14 = DATA / "p14_eft_kl_20261112"
PAIR = DATA / "p15_p14_paired_20261116"
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
TRACE_ROOT = DATA / "frozen_traces"
SEED_BASE = 22001
SEED_END = 22020
EVAL_ROOT = PAIR / "evals_p14_8k_22001"
LOG_ROOT = PAIR / "logs" / "eval_p14_8k_22001"
EXPECTED_ACTOR0 = {
    1: "2164e510c9a99696c5c568a46ab5363840a8baadd31049af52a9edb737c902ca",
    2: "849017de0c6a3bac277c468740c1de4d7b03f0d23ac9fb0d56c0655c4e63c00a",
    3: "056b768dbc599b34c9da482a6c9d5ae0ec0327ff981e175aafdba6758e7b64b4",
    4: "173a410bf6266a10f54044f6703d9634aa6f33fd4c5161b9dca21cb09b1c42ac",
}
SCEN = {
    "C0": {"flags": [],
           "trace": TRACE_ROOT / "settingC_22001-22020"},
    "slack3": {"flags": ["--deadline_slack", "3", "--dag_num_tasks", "8", "--dag_ratio", "10"],
               "trace": TRACE_ROOT / "settingC_22001-22020_slack3"},
    "ratio20": {"flags": ["--deadline_slack", "10", "--dag_num_tasks", "8", "--dag_ratio", "20"],
                "trace": TRACE_ROOT / "settingC_22001-22020_ratio20"},
    "stress": {"flags": ["--deadline_slack", "3", "--dag_num_tasks", "12", "--dag_ratio", "20"],
               "trace": TRACE_ROOT / "settingC_22001-22020_stress"},
}
P14_RUNS = {s: P14 / "runs_p14" / ("seed%d" % s) for s in (1, 2, 3, 4)}
SEEDS = (1, 2, 3, 4)
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
SEALED_TOKS = ("21001", "23001")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = now() + " " + msg
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "driver.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(payload):
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    path = LOG_ROOT / "driver_status.json"
    tmp = LOG_ROOT / "driver_status.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def git_head():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
    return (r.stdout or "").strip()


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pop_env(env):
    for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK",
              "HDAS_DIAG_PERTURB", "HDAS_FIRST_INFEAS"):
        env.pop(k, None)
    cv = env.get("CUDA_VISIBLE_DEVICES")
    if cv is not None and str(cv).strip() == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def _base_env():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "KMP_DUPLICATE_LIB_OK": "TRUE",
           "P1_SKIP_ROLLOUT_DUMP": "1"}
    return pop_env(env)


def refuse_sealed(path):
    s = str(path).replace("\\", "/")
    for tok in SEALED_TOKS:
        if tok in s:
            raise RuntimeError("refusing to touch sealed range: %s" % s)


def require_existing_traces():
    """Refuse to generate. Fail if any of the four frozen 22001 blocks is missing or incomplete."""
    missing = []
    for sc, cfg in SCEN.items():
        dest = Path(cfg["trace"])
        refuse_sealed(dest)
        if "20001" in dest.name or "21001" in dest.name or "23001" in dest.name:
            raise RuntimeError("refusing reserved/sealed trace path: %s" % dest)
        man = dest / "manifest.json"
        traces = list(dest.glob("test_seed_*.json"))
        if not dest.is_dir() or not man.is_file() or len(traces) != 20:
            missing.append({"scenario": sc, "dir": str(dest), "exists": dest.is_dir(),
                            "has_manifest": man.is_file(), "n_traces": len(traces)})
            log("TRACE missing/incomplete sc=%s dir=%s n=%d manifest=%s" % (
                sc, dest, len(traces), man.is_file()))
        else:
            log("TRACE ok sc=%s n=20 dir=%s" % (sc, dest))
    return missing


def copy_final_models(src, dest):
    (dest / "models").mkdir(parents=True, exist_ok=True)
    n = 0
    src_models = src / "models"
    if not src_models.is_dir() or not any(src_models.glob("*.pt")):
        alt = src / "models" / "checkpoint_slots_8000"
        if alt.is_dir() and any(alt.glob("*.pt")):
            src_models = alt
    for p in src_models.glob("*.pt"):
        if not p.is_file():
            continue
        tgt = dest / "models" / p.name
        if not tgt.exists():
            try:
                os.link(p, tgt)
            except Exception:
                shutil.copy2(p, tgt)
        n += 1
    return n


def move_incomplete(d, name):
    bak = EVAL_ROOT / "_failed" / ("%s_%s" % (name, time.strftime("%Y%m%d_%H%M%S")))
    bak.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), str(bak))
    log("MOVED incomplete %s -> %s" % (name, bak))


def drop_beta(flags):
    cleaned = []
    skip = False
    for x in flags:
        if skip:
            skip = False
            continue
        if x == "--eft_kl_beta":
            skip = True
            continue
        cleaned.append(x)
    return cleaned


def prerequisites():
    missing = []
    for s, src in P14_RUNS.items():
        if not (src / "complete.json").is_file():
            missing.append("complete.json %s" % src)
        if not (src / "manifest.json").is_file():
            missing.append("manifest.json %s" % src)
        a0 = src / "models" / "actor_agent0.pt"
        a0b = src / "models" / "checkpoint_slots_8000" / "actor_agent0.pt"
        if not a0.is_file() and not a0b.is_file():
            missing.append("actor_agent0.pt seed %d" % s)
            continue
        digest = sha256_file(a0 if a0.is_file() else a0b)
        if digest != EXPECTED_ACTOR0[s]:
            missing.append("actor0 hash mismatch seed %d got %s" % (s, digest))
    return missing


def job_list():
    jobs = []
    for s in SEEDS:
        for sc in SCENARIOS:
            jobs.append((s, sc))
    return jobs


def eval_p14(seed, sc):
    src = P14_RUNS[seed]
    name = "p14_s%d_%s" % (seed, sc)
    d = EVAL_ROOT / name
    refuse_sealed(d)
    if (d / "evaluation" / "summary.json").is_file():
        log("SKIP %s" % name)
        return True, name, 0.0, 0
    if d.exists():
        move_incomplete(d, name)
    if not (src / "complete.json").is_file() or not (src / "manifest.json").is_file():
        log("MISSING complete/manifest for %s at %s" % (name, src))
        return False, name, 0.0, 2
    d.mkdir(parents=True)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    flags = [x for x in list(man.get("flags") or []) if x != "--train_scenario_mix"]
    flags = drop_beta(flags)
    man["flags"] = flags + list(SCEN[sc]["flags"])
    man["eval_scenario"] = sc
    man["eval_seed_base"] = SEED_BASE
    man["eval_episodes"] = 20
    man["eval_arm"] = "p14"
    man["eval_source_dir"] = str(src)
    man["eval_git_head"] = git_head()
    man["training_eft_kl_beta"] = "0.001"
    (d / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    shutil.copy2(src / "complete.json", d / "complete.json")
    nmod = copy_final_models(src, d)
    if nmod < 1:
        log("NO final models copied for %s from %s" % (name, src))
        return False, name, 0.0, 3
    a0 = d / "models" / "actor_agent0.pt"
    if a0.is_file():
        digest = sha256_file(a0)
        if digest != EXPECTED_ACTOR0[seed]:
            log("COPIED actor0 hash mismatch %s got %s" % (name, digest))
            return False, name, 0.0, 4
    cmd = [PY, str(ROOT / "tools" / "revision_experiment.py"), "evaluate",
           "--output", str(d), "--device", "cuda",
           "--eval_episodes", "20", "--eval_seed_base", str(SEED_BASE),
           "--evaluation_dirname", "evaluation",
           "--workflow_trace_dir", str(SCEN[sc]["trace"])]
    refuse_sealed(SCEN[sc]["trace"])
    lg = LOG_ROOT / ("eval_%s.log" % name)
    log("EVAL %s models=%d" % (name, nmod))
    t0 = time.time()
    with open(lg, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), env=_base_env(), stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0 or not (d / "evaluation" / "summary.json").is_file():
        tail = ""
        if lg.is_file():
            tail = "\n".join(lg.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        log("FAIL %s exit=%s dt=%.1fs\n%s" % (name, p.returncode, dt, tail))
        return False, name, dt, p.returncode
    summ = json.loads((d / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    log("OK %s WSR=%s AMS=%s CDC=%s dt=%.1fs" % (name, summ.get("WSR"), summ.get("AMS"), summ.get("CDC"), dt))
    return True, name, dt, 0


def main():
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if EVAL_ROOT.resolve() == (DATA / "p15_eft_kl_20261113" / "evals_8k_22001").resolve():
        raise RuntimeError("refusing to write into official P15 eval dir")
    if EVAL_ROOT.resolve() == (P14 / "evals_8k_20001").resolve():
        raise RuntimeError("refusing to write into official P14 eval dir")
    head = git_head()
    started = now()
    status = {
        "git_commit": head,
        "seed_base": SEED_BASE,
        "eval_root": str(EVAL_ROOT),
        "started": started,
        "zone": "Asia/Shanghai",
        "n_jobs_planned": 16,
        "jobs": [],
        "pass": None,
    }
    write_status(status)
    log("START git=%s out=%s" % (head, EVAL_ROOT))
    missing = prerequisites()
    if missing:
        log("MISSING prerequisites: %s" % missing)
        status["pass"] = False
        status["missing"] = missing
        status["finished"] = now()
        write_status(status)
        return 3
    trace_missing = require_existing_traces()
    if trace_missing:
        log("REFUSING to generate traces; missing=%s" % trace_missing)
        status["pass"] = False
        status["trace_missing"] = trace_missing
        status["finished"] = now()
        write_status(status)
        return 2
    ok = True
    recs = []
    jobs = job_list()
    if len(jobs) != 16:
        raise RuntimeError("job list is %d, expected 16" % len(jobs))
    for i, (seed, sc) in enumerate(jobs, 1):
        good, name, dt, exit_code = eval_p14(seed, sc)
        recs.append({"job": name, "ok": good, "dt_seconds": dt, "exit_code": exit_code,
                     "index": i, "n_jobs": len(jobs)})
        status["jobs"] = recs
        status["current"] = name
        status["n_done"] = i
        status["n_jobs"] = len(jobs)
        write_status(status)
        if not good:
            ok = False
            log("CONTINUE after failure of %s (%d/%d) exit=%s" % (name, i, len(jobs), exit_code))
    status["pass"] = ok
    status["finished"] = now()
    status["current"] = None
    status["n_ok"] = sum(1 for r in recs if r["ok"])
    write_status(status)
    log("EVAL JOBS done ok=%s n=%d n_ok=%d" % (ok, len(jobs), status["n_ok"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""P15 official four-scenario eval on frozen traces 22001-22020.

Generates one frozen trace block per scenario (C0 / slack3 / ratio20 / stress)
under frozen_traces/, never writes 21001-21020 or 23001-23020, never overwrites
an existing complete block, never touches 20001-20020. Evaluates P15 seeds 1-4,
the EFT rule, Cloud-Greedy, and the frozen P14 Flat-MAPPO seeds 1-3 (final 24k)
and Adapted MADQN seeds 1-3 (final 24k). Same-input traces and official
per-episode WSR. 12 arms x 4 scenarios = 48 official jobs. Resumable: completed
summary.json is skipped; incomplete dirs are moved aside, not deleted.

Do not start this until P15 8k training of all four seeds has finished and
the P14 baseline complete.json files are still in place.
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
P15 = DATA / "p15_eft_kl_20261113"
PY = r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe"
TRACE_ROOT = DATA / "frozen_traces"
SEED_BASE = 22001
SEED_END = 22020
EVAL_ROOT = P15 / "evals_8k_22001"
LOG_ROOT = P15 / "logs" / "eval8k"
DOCS = ROOT / "docs" / "p15_eft_kl"
SEALED = ("21001-21020", "23001-23020", "21001", "23001")
PROTO = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0 --cloud_max_concurrency 2"
SCEN = {
    "C0": {"flags": [], "slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 10.0,
           "trace": TRACE_ROOT / "settingC_22001-22020"},
    "slack3": {"flags": ["--deadline_slack", "3", "--dag_num_tasks", "8", "--dag_ratio", "10"],
               "slack": 3.0, "dag_num_tasks": 8, "dag_ratio": 10.0,
               "trace": TRACE_ROOT / "settingC_22001-22020_slack3"},
    "ratio20": {"flags": ["--deadline_slack", "10", "--dag_num_tasks", "8", "--dag_ratio", "20"],
                "slack": 10.0, "dag_num_tasks": 8, "dag_ratio": 20.0,
                "trace": TRACE_ROOT / "settingC_22001-22020_ratio20"},
    "stress": {"flags": ["--deadline_slack", "3", "--dag_num_tasks", "12", "--dag_ratio", "20"],
               "slack": 3.0, "dag_num_tasks": 12, "dag_ratio": 20.0,
               "trace": TRACE_ROOT / "settingC_22001-22020_stress"},
}
P15_RUNS = {s: P15 / "runs_p15" / ("seed%d" % s) for s in (1, 2, 3, 4)}
FLAT_RUNS = {s: P14 / "baselines" / ("flat_s%d" % s) for s in (1, 2, 3)}
MADQN_RUNS = {s: P14 / "baselines" / ("madqn_s%d" % s) for s in (1, 2, 3)}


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


def pop_env(env):
    for k in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK",
              "HDAS_DIAG_PERTURB", "HDAS_FIRST_INFEAS", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    cv = env.get("CUDA_VISIBLE_DEVICES")
    if cv is not None and str(cv).strip() == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def ensure_traces():
    """Generate four scenario blocks for 22001-22020. Never touch 21001-21020 or 23001-23020."""
    ok = True
    for sc, cfg in SCEN.items():
        dest = Path(cfg["trace"])
        if any(tok in dest.name for tok in ("21001", "23001", "20001")):
            raise RuntimeError("refusing to write reserved/sealed range: %s" % dest)
        man = dest / "manifest.json"
        traces = list(dest.glob("test_seed_*.json"))
        if man.is_file() and len(traces) == 20:
            meta = json.loads(man.read_text(encoding="utf-8"))
            log("TRACE exists sc=%s n=%d slack=%s ratio=%s tasks=%s dir=%s" % (
                sc, len(traces), meta.get("deadline_slack"), meta.get("dag_ratio"),
                meta.get("dag_num_tasks"), dest))
            continue
        if dest.exists() and (man.is_file() or traces):
            log("TRACE dir incomplete, refusing to overwrite: %s n_traces=%d has_manifest=%s" % (
                dest, len(traces), man.is_file()))
            ok = False
            continue
        tmp_root = TRACE_ROOT / ("_tmp_gen_%s_%s" % (sc, time.strftime("%Y%m%d_%H%M%S")))
        tmp_root.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY, str(ROOT / "tools" / "generate_workflow_traces.py"),
            "--preset", "settingC",
            "--seed_start", str(SEED_BASE), "--seed_end", str(SEED_END),
            "--deadline_slack", str(cfg["slack"]),
            "--dag_num_tasks", str(cfg["dag_num_tasks"]),
            "--dag_ratio", str(cfg["dag_ratio"]),
            "--out_root", str(tmp_root),
        ]
        log("GEN TRACE %s %s" % (sc, " ".join(cmd)))
        r = subprocess.run(cmd, cwd=str(ROOT))
        tagged = tmp_root / "settingC_22001-22020"
        if r.returncode != 0 or not (tagged / "manifest.json").is_file():
            tail = ""
            log("TRACE gen failed sc=%s exit=%s" % (sc, r.returncode))
            ok = False
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            log("dest appeared during gen, refusing to overwrite %s" % dest)
            ok = False
            continue
        shutil.move(str(tagged), str(dest))
        try:
            tmp_root.rmdir()
        except OSError:
            pass
        n = len(list(dest.glob("test_seed_*.json")))
        log("TRACE wrote sc=%s n=%d dest=%s" % (sc, n, dest))
        if n != 20:
            ok = False
    return ok


def copy_final_models(src, dest):
    (dest / "models").mkdir(parents=True, exist_ok=True)
    n = 0
    src_models = src / "models"
    if not src_models.is_dir() or not any(src_models.glob("*.pt")):
        for alt in (src / "models" / "checkpoint_slots_8000",
                    src / "checkpoints" / "slots_24000" / "models"):
            if alt.is_dir() and any(alt.glob("*.pt")):
                src_models = alt
                break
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


def _base_env():
    env = {**os.environ, "PYTHONPATH": str(ROOT), "KMP_DUPLICATE_LIB_OK": "TRUE", "P1_SKIP_ROLLOUT_DUMP": "1"}
    return pop_env(env)


def eval_mappo(arm, seed, sc):
    if arm == "p15":
        src = P15_RUNS[seed]
    elif arm == "flat":
        src = FLAT_RUNS[seed]
    else:
        raise RuntimeError("unknown mappo arm %s" % arm)
    name = "%s_s%d_%s" % (arm, seed, sc)
    d = EVAL_ROOT / name
    if (d / "evaluation" / "summary.json").is_file():
        log("SKIP %s" % name)
        return True, name, 0.0
    if d.exists():
        move_incomplete(d, name)
    if not (src / "complete.json").is_file():
        log("MISSING complete.json for %s at %s" % (name, src))
        return False, name, 0.0
    if not (src / "manifest.json").is_file():
        log("MISSING manifest.json for %s at %s" % (name, src))
        return False, name, 0.0
    d.mkdir(parents=True)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    fl = list(SCEN[sc]["flags"])
    flags = [x for x in list(man.get("flags") or []) if x != "--train_scenario_mix"]
    # inference has no KL term; drop training-only beta if present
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
    flags = cleaned
    man["flags"] = flags + list(fl)
    man["eval_scenario"] = sc
    man["eval_seed_base"] = SEED_BASE
    man["eval_episodes"] = 20
    man["eval_arm"] = arm
    man["eval_source_dir"] = str(src)
    man["eval_git_head"] = git_head()
    (d / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    shutil.copy2(src / "complete.json", d / "complete.json")
    nmod = copy_final_models(src, d)
    if nmod < 1:
        log("NO final models copied for %s from %s" % (name, src))
        return False, name, 0.0
    cmd = [PY, str(ROOT / "tools" / "revision_experiment.py"), "evaluate",
           "--output", str(d), "--device", "cuda",
           "--eval_episodes", "20", "--eval_seed_base", str(SEED_BASE),
           "--evaluation_dirname", "evaluation",
           "--workflow_trace_dir", str(SCEN[sc]["trace"])]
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
        return False, name, dt
    summ = json.loads((d / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    log("OK %s WSR=%s AMS=%s CDC=%s dt=%.1fs" % (name, summ.get("WSR"), summ.get("AMS"), summ.get("CDC"), dt))
    return True, name, dt


def eval_rule(baseline, sc):
    name = "%s_%s" % (baseline, sc)
    d = EVAL_ROOT / name
    if (d / "evaluation" / "summary.json").is_file():
        log("SKIP %s" % name)
        return True, name, 0.0
    if d.exists():
        move_incomplete(d, name)
    fl = " ".join(SCEN[sc]["flags"])
    env_flags = (PROTO + " " + fl).strip()
    cmd = [PY, str(ROOT / "tools" / "revision_experiment.py"), "evaluate",
           "--baseline", baseline, "--case", "full", "--seed", "0", "--steps", "0",
           "--preset", "settingC", "--device", "cuda", "--output", str(d),
           "--eval_episodes", "20", "--eval_seed_base", str(SEED_BASE),
           "--evaluation_dirname", "evaluation", "--env_flags", env_flags,
           "--workflow_trace_dir", str(SCEN[sc]["trace"])]
    lg = LOG_ROOT / ("eval_%s.log" % name)
    log("EVAL %s" % name)
    t0 = time.time()
    with open(lg, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), env=_base_env(), stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0 or not (d / "evaluation" / "summary.json").is_file():
        tail = ""
        if lg.is_file():
            tail = "\n".join(lg.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        log("FAIL %s exit=%s dt=%.1fs\n%s" % (name, p.returncode, dt, tail))
        return False, name, dt
    summ = json.loads((d / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    log("OK %s WSR=%s AMS=%s CDC=%s dt=%.1fs" % (name, summ.get("WSR"), summ.get("AMS"), summ.get("CDC"), dt))
    return True, name, dt


def eval_madqn(seed, sc):
    src = MADQN_RUNS[seed]
    name = "madqn_s%d_%s" % (seed, sc)
    d = EVAL_ROOT / name
    if (d / "evaluation" / "summary.json").is_file():
        log("SKIP %s" % name)
        return True, name, 0.0
    if d.exists():
        move_incomplete(d, name)
    if not (src / "complete.json").is_file():
        log("MISSING MADQN complete.json for %s at %s" % (name, src))
        return False, name, 0.0
    d.mkdir(parents=True)
    man_src = src / "manifest.json"
    if not man_src.is_file():
        man_src = src / "checkpoints" / "slots_24000" / "manifest.json"
    if not man_src.is_file():
        log("MISSING MADQN manifest for %s" % name)
        return False, name, 0.0
    shutil.copy2(man_src, d / "manifest.json")
    nmod = copy_final_models(src, d)
    if nmod < 1 or not (d / "models" / "madqn.pt").is_file():
        log("NO madqn.pt for %s" % name)
        return False, name, 0.0
    fl = " ".join(SCEN[sc]["flags"])
    env_flags = (PROTO + " " + fl).strip()
    cmd = [
        PY, str(ROOT / "onpolicy" / "scripts" / "train" / "train_adapted_madqn_settingA.py"),
        "evaluate",
        "--output", str(d),
        "--device", "cpu",
        "--eval_episodes", "20",
        "--evaluation_dirname", "evaluation",
        "--workflow_trace_dir", str(SCEN[sc]["trace"]),
        "--eval_seed_base", str(SEED_BASE),
        "--preset", "settingC",
        "--env_flags", env_flags,
    ]
    lg = LOG_ROOT / ("eval_%s.log" % name)
    log("EVAL %s" % name)
    t0 = time.time()
    with open(lg, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), env=_base_env(), stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if p.returncode != 0 or not (d / "evaluation" / "summary.json").is_file():
        tail = ""
        if lg.is_file():
            tail = "\n".join(lg.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        log("FAIL %s exit=%s dt=%.1fs\n%s" % (name, p.returncode, dt, tail))
        return False, name, dt
    summ = json.loads((d / "evaluation" / "summary.json").read_text(encoding="utf-8"))
    log("OK %s WSR=%s AMS=%s CDC=%s dt=%.1fs" % (name, summ.get("WSR"), summ.get("AMS"), summ.get("CDC"), dt))
    return True, name, dt


def prerequisites():
    missing = []
    for s, p in P15_RUNS.items():
        if not (p / "complete.json").is_file():
            missing.append("p15 seed %d" % s)
    for s, p in FLAT_RUNS.items():
        if not (p / "complete.json").is_file():
            missing.append("flat seed %d" % s)
    for s, p in MADQN_RUNS.items():
        if not (p / "complete.json").is_file():
            missing.append("madqn seed %d" % s)
    return missing


def job_list():
    jobs = []
    for sc in SCEN:
        jobs.append(("rule", "heft", sc))
    for sc in SCEN:
        jobs.append(("rule", "cloud_greedy", sc))
    for s in (1, 2, 3, 4):
        for sc in SCEN:
            jobs.append(("p15", s, sc))
    for s in (1, 2, 3):
        for sc in SCEN:
            jobs.append(("flat", s, sc))
    for s in (1, 2, 3):
        for sc in SCEN:
            jobs.append(("madqn", s, sc))
    return jobs


def main():
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    head = git_head()
    started = now()
    status = {
        "git_commit": head,
        "seed_base": SEED_BASE,
        "eval_root": str(EVAL_ROOT),
        "started": started,
        "zone": "Asia/Shanghai",
        "jobs": [],
        "pass": None,
    }
    write_status(status)
    log("START git=%s" % head)
    missing = prerequisites()
    if missing:
        log("MISSING prerequisites: %s" % missing)
        status["pass"] = False
        status["missing"] = missing
        status["finished"] = now()
        write_status(status)
        return 3
    if not ensure_traces():
        status["pass"] = False
        status["finished"] = now()
        write_status(status)
        return 2
    ok = True
    recs = []
    jobs = job_list()
    for i, job in enumerate(jobs, 1):
        kind = job[0]
        if kind == "rule":
            good, name, dt = eval_rule(job[1], job[2])
        elif kind == "madqn":
            good, name, dt = eval_madqn(job[1], job[2])
        else:
            good, name, dt = eval_mappo(kind, job[1], job[2])
        recs.append({"job": name, "ok": good, "dt_seconds": dt, "index": i, "n_jobs": len(jobs)})
        status["jobs"] = recs
        status["current"] = name
        status["n_done"] = i
        status["n_jobs"] = len(jobs)
        write_status(status)
        if not good:
            ok = False
            log("CONTINUE after failure of %s (%d/%d)" % (name, i, len(jobs)))
    status["pass"] = ok
    status["finished"] = now()
    status["current"] = None
    write_status(status)
    log("EVAL JOBS done ok=%s n=%d" % (ok, len(jobs)))
    if not ok:
        return 1
    agg = subprocess.run([PY, str(DOCS / "aggregate_p15_22001.py")], cwd=str(ROOT))
    log("AGGREGATE exit=%s" % agg.returncode)
    return 0 if agg.returncode == 0 else 4


if __name__ == "__main__":
    sys.exit(main())

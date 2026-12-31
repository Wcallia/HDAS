# -*- coding: utf-8 -*-
"""t181u driver: freeze check, trace generation, optional 1-ep regression, 18-job eval.

Do not generate traces or start official eval until FREEZE_MANIFEST.json is in git HEAD.
Do not analyze WSR until all official jobs complete. Full N, no result-driven stopping.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from common import (
    DOC, EVAL_JOB_CAP_S, EVAL_WORKERS, HDAS, N_EPISODES, OUT, POINTER, PROTO, PYTHON,
    ROOT, SCENARIOS, SEED_END, SEED_START, SEEDS_A, SETTINGS, TRACE_CAP_S, VENV_SP,
    a_checkpoint, a_source, dump, job_name, jobs, load, require, sha256_file, trace_dir,
)

TZ = ZoneInfo("Asia/Shanghai")
PROTECTED_OFFICIAL = (
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t163u_eval1"),
    Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120"),
    Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2"),
)
OFFICIAL_25001_SLACK3 = Path(
    r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024"
    r"\p16_a_independent_25001_20261119_t163u_eval1\traces\slack3\settingC_25001-25020"
)
SCRATCH_REG = Path(r"D:\hdas_t181u\t181u_scratch\regression_25001_slack3")


def now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def prepare_env() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        os.environ.pop("CUDA_VISIBLE_DEVICES")
    parts = [str(ROOT), str(VENV_SP), str(DOC)]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("P1_SKIP_ROLLOUT_DUMP", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"


def git_in_head(rel: str) -> bool:
    try:
        subprocess.check_output(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False


def freeze_sha() -> str:
    rel = "docs/p16_balanced/t181u_prearrival_bg_eft/FREEZE_MANIFEST.json"
    require(git_in_head(rel.replace("\\", "/")) or git_in_head(rel), "FREEZE_MANIFEST.json is not in git HEAD; refuse to generate or evaluate")
    sha = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", "docs/p16_balanced/t181u_prearrival_bg_eft/FREEZE_MANIFEST.json"],
        cwd=str(ROOT), text=True,
    ).strip()
    require(bool(sha), "no commit for FREEZE_MANIFEST.json")
    return sha


def write_pointer() -> None:
    text = (
        f"# t181u raw output pointer\n\n"
        f"Timezone: Asia/Shanghai (UTC+8)\n"
        f"Written: {now()}\n\n"
        f"Raw traces, evaluation directories, logs, and full analysis live at:\n\n"
        f"    {OUT}\n\n"
        f"Do not copy large raw logs onto E:. Project docs remain under\n"
        f"docs/p16_balanced/t181u_prearrival_bg_eft/.\n"
    )
    POINTER.parent.mkdir(parents=True, exist_ok=True)
    POINTER.write_text(text, encoding="utf-8")


def generate_traces() -> None:
    prepare_env()
    sha = freeze_sha()
    OUT.mkdir(parents=True, exist_ok=True)
    write_pointer()
    stamp = {"freeze_sha": sha, "generated_at": now(), "scenarios": {}}
    for sc in SCENARIOS:
        dest_parent = OUT / "traces" / sc
        dest = trace_dir(sc)
        if dest.exists():
            existing = list(dest.glob("test_seed_*.json"))
            require(len(existing) == 0, "refusing to overwrite existing traces in " + str(dest))
        slack, tasks, ratio = SETTINGS[sc]
        cmd = [
            str(PYTHON), "-B", "-u", str(ROOT / "tools" / "generate_workflow_traces.py"),
            "--preset", "settingC",
            "--seed_start", str(SEED_START), "--seed_end", str(SEED_END),
            "--deadline_slack", str(slack), "--dag_num_tasks", str(tasks),
            "--dag_ratio", str(ratio), "--out_root", str(dest_parent),
        ]
        log = OUT / "logs" / f"generate_{sc}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print("RUN", " ".join(cmd), flush=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=TRACE_CAP_S)
        if proc.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            dump(OUT / "logs" / f"generate_{sc}_FAIL.json", {"exit_code": proc.returncode, "tail": tail})
            raise SystemExit(f"trace generation failed sc={sc} exit={proc.returncode}")
        files = sorted(dest.glob("test_seed_*.json"))
        require(len(files) == N_EPISODES, "expected %d traces in " % N_EPISODES + str(dest))
        seeds = [int(p.stem.split("_")[-1]) for p in files]
        require(seeds == list(range(SEED_START, SEED_END + 1)), "seed identity in " + sc)
        hashes = {p.name: sha256_file(p) for p in dest.glob("*.json")}
        stamp["scenarios"][sc] = hashes
    dump(OUT / "trace_hashes.json", stamp)
    (DOC / "evidence").mkdir(parents=True, exist_ok=True)
    dump(DOC / "evidence" / "trace_hashes.json", stamp)
    print("TRACES FROZEN", OUT / "trace_hashes.json", flush=True)


def classify_existing_job(name: str, dest: Path) -> str:
    ev = dest / "evaluation"
    if ev.is_dir() and (ev / "summary.json").is_file() and (ev / "workflows.jsonl").is_file():
        return "complete"
    if dest.exists():
        return "partial" if any(dest.rglob("*")) else "absent"
    return "absent"


def build_cmd(arm, seed, sc, dest: Path) -> list:
    slack, tasks, ratio = SETTINGS[sc]
    extra = ["--deadline_slack", str(slack), "--dag_num_tasks", str(tasks), "--dag_ratio", str(ratio)]
    traces = trace_dir(sc)
    common = [
        "--output", str(dest), "--eval_episodes", str(N_EPISODES), "--eval_seed_base", str(SEED_START),
        "--evaluation_dirname", "evaluation", "--workflow_trace_dir", str(traces),
    ]
    entry = str(DOC / "t181u_entry.py")
    if not seed:
        return [str(PYTHON), "-B", "-u", entry, "evaluate", *common, "--baseline", "heft",
                "--case", "full", "--seed", "0", "--steps", "0", "--device", "cuda",
                "--preset", "settingC", "--env_flags", PROTO + " " + " ".join(extra)]
    return [str(PYTHON), "-B", "-u", entry, "evaluate", *common, "--device", "cuda"]


def prepare_job_dest(arm, seed, sc, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "t181_logs").mkdir(parents=True, exist_ok=True)
    if not seed:
        return
    src = a_source(seed)
    models = a_checkpoint(seed)
    require(models.is_dir(), "missing checkpoint " + str(models))
    (dest / "models").mkdir(parents=True)
    for file in models.glob("*"):
        if file.is_file():
            shutil.copy2(file, dest / "models" / file.name)
    manifest = load(src / "manifest.json")
    slack, tasks, ratio = SETTINGS[sc]
    extra = ["--deadline_slack", str(slack), "--dag_num_tasks", str(tasks), "--dag_ratio", str(ratio)]
    flags = list(manifest.get("flags") or [])
    cleaned = []
    it = iter(flags)
    for arg in it:
        if arg in ("--train_scenario_mix", "--train_scenario_balanced"):
            continue
        if arg == "--eft_kl_beta":
            next(it)
            continue
        cleaned.append(arg)
    manifest["flags"] = cleaned + extra
    # Intervention uses the same official A checkpoint and flags; hook mode is via env only.
    manifest.update(eval_arm=arm, eval_source=str(models), eval_scenario=sc, eval_seed_base=SEED_START)
    dump(dest / "manifest.json", manifest)
    dump(dest / "complete.json", {
        "checkpoint_sha256": {p.name: sha256_file(p) for p in models.glob("*.pt")},
        "source": str(models),
        "fixed_step": 8000,
    })


def hook_mode(arm: str) -> str:
    if arm == "I":
        return "intervene"
    return "observe"


def run_one_job(arm, seed, sc) -> dict:
    prepare_env()
    name = job_name(arm, seed, sc)
    dest = OUT / "eval" / name
    state = classify_existing_job(name, dest)
    if state == "complete":
        return {"name": name, "seconds": 0.0, "resumed_skipped_complete": True, "exit": 0}
    if state == "partial":
        raise SystemExit(f"partial job present; not overwriting {name}")
    frozen = load(OUT / "trace_hashes.json")
    traces = trace_dir(sc)
    got = {p.name: sha256_file(p) for p in traces.glob("test_seed_*.json")}
    expect = frozen["scenarios"][sc]
    # hash file may include leftover keys; compare only test_seed files
    require(got == {k: expect[k] for k in got}, "trace mutation before " + name)
    require(len(got) == N_EPISODES, "trace count")
    prepare_job_dest(arm, seed, sc, dest)
    cmd = build_cmd(arm, seed, sc, dest)
    log = OUT / "logs" / f"{name}.log"
    err = OUT / "logs" / f"{name}.err"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HDAS_T181U_MODE"] = hook_mode(arm)
    env["HDAS_T181U_LOGDIR"] = str(dest / "t181_logs")
    env["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
    t0 = time.time()
    with log.open("w", encoding="utf-8") as so, err.open("w", encoding="utf-8") as se:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=so, stderr=se, timeout=EVAL_JOB_CAP_S, env=env)
    dt = time.time() - t0
    rec = {"name": name, "seconds": dt, "exit": proc.returncode, "cmd": cmd, "mode": hook_mode(arm)}
    if proc.returncode != 0:
        tail = (log.read_text(encoding="utf-8", errors="replace") + "\n" + err.read_text(encoding="utf-8", errors="replace")).splitlines()[-40:]
        rec["tail"] = tail
        dump(OUT / "logs" / f"{name}_FAIL.json", rec)
        raise SystemExit(f"EVAL FAIL {name} exit={proc.returncode}")
    ev = dest / "evaluation"
    require((ev / "summary.json").is_file(), "no summary.json " + name)
    require((ev / "workflows.jsonl").is_file(), "no workflows.jsonl " + name)
    dump(OUT / "logs" / f"{name}_DONE.json", rec)
    return rec


def write_status(payload: dict) -> None:
    payload["time_asia_shanghai"] = now()
    dump(OUT / "driver_status.json", payload)
    dump(DOC / "evidence" / "driver_status.json", payload)


def eval_all() -> None:
    prepare_env()
    sha = freeze_sha()
    require((OUT / "trace_hashes.json").is_file(), "traces not generated")
    for p in PROTECTED_OFFICIAL:
        require(p.exists(), "protected official path missing: " + str(p))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "eval").mkdir(parents=True, exist_ok=True)
    pending = []
    complete = []
    for arm, seed, sc in jobs():
        name = job_name(arm, seed, sc)
        st = classify_existing_job(name, OUT / "eval" / name)
        if st == "complete":
            complete.append(name)
        else:
            pending.append((arm, seed, sc))
    write_status({
        "phase": "eval_start",
        "freeze_sha": sha,
        "n_episodes": N_EPISODES,
        "output": str(OUT),
        "workers": EVAL_WORKERS,
        "pending": [job_name(*j) for j in pending],
        "already_complete": complete,
        "driver_pid": os.getpid(),
    })
    print("EVAL_START freeze", sha, "N", N_EPISODES, "OUT", OUT, "pending", len(pending), "driver_pid", os.getpid(), flush=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    results = []
    with ThreadPoolExecutor(max_workers=EVAL_WORKERS) as pool:
        futs = {pool.submit(run_one_job, *j): job_name(*j) for j in pending}
        write_status({
            "phase": "eval_running",
            "freeze_sha": sha,
            "n_episodes": N_EPISODES,
            "output": str(OUT),
            "workers": EVAL_WORKERS,
            "driver_pid": os.getpid(),
            "jobs_submitted": list(futs.values()),
        })
        for fut in as_completed(futs):
            name = futs[fut]
            rec = fut.result()
            results.append(rec)
            print("JOB_DONE", name, rec.get("seconds"), flush=True)
            write_status({
                "phase": "eval_progress",
                "freeze_sha": sha,
                "n_episodes": N_EPISODES,
                "output": str(OUT),
                "driver_pid": os.getpid(),
                "completed_now": name,
                "done_n": len(results) + len(complete),
                "total": N_EPISODES and 18,
            })
    write_status({
        "phase": "eval_complete",
        "freeze_sha": sha,
        "n_episodes": N_EPISODES,
        "output": str(OUT),
        "driver_pid": os.getpid(),
        "results": [{k: v for k, v in r.items() if k != "cmd"} for r in results],
    })
    print("EVAL_COMPLETE", len(results), flush=True)


def regression_1ep() -> None:
    """Null vs observe on already-used 25001 slack3, scratch only. Does not overwrite official dirs."""
    prepare_env()
    sha = freeze_sha()
    src = OFFICIAL_25001_SLACK3 / "test_seed_25001.json"
    require(src.is_file(), "missing official 25001 slack3 trace (read-only source)")
    if SCRATCH_REG.exists():
        require(not any(SCRATCH_REG.rglob("evaluation/summary.json")), "refusing to overwrite prior scratch regression")
    traces = SCRATCH_REG / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    dest_trace = traces / "test_seed_25001.json"
    if not dest_trace.exists():
        shutil.copy2(src, dest_trace)
    # do not write into official t163u tree
    require(OFFICIAL_25001_SLACK3.resolve() not in dest_trace.resolve().parents, "scratch leaked into official traces")
    results = {}
    for mode, arm_tag in (("observe", "A_obs"), ("null", "A_null")):
        dest = SCRATCH_REG / arm_tag
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        (dest / "t181_logs").mkdir()
        seed = 1
        src_model = a_source(seed)
        models = a_checkpoint(seed)
        (dest / "models").mkdir()
        for file in models.glob("*"):
            if file.is_file():
                shutil.copy2(file, dest / "models" / file.name)
        manifest = load(src_model / "manifest.json")
        extra = ["--deadline_slack", "3", "--dag_num_tasks", "8", "--dag_ratio", "10"]
        flags = list(manifest.get("flags") or [])
        cleaned = []
        it = iter(flags)
        for arg in it:
            if arg in ("--train_scenario_mix", "--train_scenario_balanced"):
                continue
            if arg == "--eft_kl_beta":
                next(it)
                continue
            cleaned.append(arg)
        manifest["flags"] = cleaned + extra
        manifest.update(eval_arm="A", eval_scenario="slack3", eval_seed_base=25001)
        dump(dest / "manifest.json", manifest)
        dump(dest / "complete.json", {"checkpoint_sha256": {p.name: sha256_file(p) for p in models.glob("*.pt")}, "source": str(models), "fixed_step": 8000, "regression": True})
        cmd = [
            str(PYTHON), "-B", "-u", str(DOC / "t181u_entry.py"), "evaluate",
            "--output", str(dest), "--eval_episodes", "1", "--eval_seed_base", "25001",
            "--evaluation_dirname", "evaluation", "--workflow_trace_dir", str(traces),
            "--device", "cuda",
        ]
        env = dict(os.environ)
        env["HDAS_T181U_MODE"] = mode
        env["HDAS_T181U_LOGDIR"] = str(dest / "t181_logs")
        env["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
        log = SCRATCH_REG / f"{arm_tag}.log"
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, timeout=EVAL_JOB_CAP_S, env=env)
        if proc.returncode != 0:
            raise SystemExit(f"regression {mode} failed exit={proc.returncode} see {log}")
        results[mode] = load(dest / "evaluation" / "summary.json")
    wsr_o = results["observe"]["episodes"][0]
    wsr_n = results["null"]["episodes"][0]
    ok = (wsr_o["success"] == wsr_n["success"] and wsr_o["admitted"] == wsr_n["admitted"]
          and wsr_o["failed"] == wsr_n["failed"] and wsr_o["unfinished"] == wsr_n["unfinished"])
    rec = {
        "freeze_sha": sha,
        "time_asia_shanghai": now(),
        "source_trace": str(src),
        "source_sha256": sha256_file(src),
        "scratch": str(SCRATCH_REG),
        "observe": {k: wsr_o[k] for k in ("test_seed", "admitted", "success", "late", "failed", "unfinished")},
        "null": {k: wsr_n[k] for k in ("test_seed", "admitted", "success", "late", "failed", "unfinished")},
        "null_matches_observe_counts": ok,
    }
    dump(SCRATCH_REG / "REGRESSION.json", rec)
    dump(DOC / "evidence" / "REGRESSION_25001.json", rec)
    print("REGRESSION", json.dumps(rec, ensure_ascii=False), flush=True)
    require(ok, "null intervention did not match observe counts")


def resource_snapshot() -> dict:
    snap = {"time_asia_shanghai": now()}
    try:
        nvidia = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw", "--format=csv,noheader,nounits"], text=True).strip()
        snap["nvidia_smi"] = nvidia
        procs = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"], text=True).strip()
        snap["gpu_procs"] = procs
    except Exception as exc:
        snap["nvidia_error"] = str(exc)
    return snap


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"generate", "regression", "eval", "analyze", "status"}:
        raise SystemExit("usage: run_t181u.py [generate|regression|eval|analyze|status]")
    cmd = sys.argv[1]
    if cmd == "generate":
        generate_traces()
    elif cmd == "regression":
        regression_1ep()
    elif cmd == "eval":
        dump(OUT / "resource_snapshot_launch.json", resource_snapshot())
        eval_all()
    elif cmd == "analyze":
        from analyze_t181u import main as amain
        amain()
    elif cmd == "status":
        print(json.dumps(resource_snapshot(), indent=2))
        p = OUT / "driver_status.json"
        if p.is_file():
            print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

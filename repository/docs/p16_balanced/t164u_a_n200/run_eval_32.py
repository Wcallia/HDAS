"""Same-input 32-job evaluation. Run only after freeze commit and trace generation.

t162u (authorized): fix complete.json inventory read/verify, and add a preflight
mode that checks all 32 job specs before any evaluation subprocess starts.
Models, configs, scenarios, inputs, action selection, metrics, and stats are
unchanged. The e32230f text remains in git; this file's hash will change and
must be re-recorded.

Stops on the first failed job: writes exit code and last 30 log lines, does not rerun.

Usage:
  python run_eval_32.py preflight [--report PATH] [--fixture PATH]
  python run_eval_32.py run
  python run_eval_32.py          # same as run: preflight, then evaluate

Optional environment:
  HDAS_T164U_INPUT   root that already contains traces/ and trace_hashes.json
  HDAS_T164U_OUTPUT  new output root for preflight/eval artifacts (must not be
                     either preserved failure site)
"""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (
    BASELINE_JSON, BLIND_END, BLIND_START, DATA, DOC, EVAL_JOB_CAP_S, EVAL_WORKERS,
    N_EPISODES, N_JOBS, OUT, PROTO, PROTECTED_OUTPUTS, PYTHON, ROOT, SETTINGS, TRAIN_INTEGRITY, a_checkpoint,
    a_source, baseline_models, baseline_source, dump, job_name, jobs, load,
    require, sha256_file, sha256_tree_pt, trace_dir,
)

# --- t162u inventory constants (A-arm official 8k eval set) ---
REQUIRED_A_PT = tuple(
    [f"actor_agent{i}.pt" for i in range(10)]
    + [f"critic_agent{i}.pt" for i in range(10)]
    + ["meta_controller.pt"]
    + [f"vnrom_agent{i}.pt" for i in range(10)]
)
VALUENORM_PT = tuple(f"vnrom_agent{i}.pt" for i in range(10))
EXPLICIT_EVAL_LOADS = tuple([f"actor_agent{i}.pt" for i in range(10)] + ["meta_controller.pt"])
TRAINING_STATE = "training_state.pt"
FREEZE_MANIFEST = DOC / "FREEZE_MANIFEST.json"
COMMITTED_TRACE_HASHES = DOC / "evidence" / "trace_hashes.json"

# Incremented only when an evaluation subprocess is actually started.
EVAL_SUBPROCESSES_STARTED = 0


def pop_empty_cuda():
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        os.environ.pop("CUDA_VISIBLE_DEVICES")


def input_root() -> Path:
    raw = os.environ.get("HDAS_T164U_INPUT")
    return Path(raw) if raw else OUT


def output_root() -> Path:
    raw = os.environ.get("HDAS_T164U_OUTPUT")
    return Path(raw) if raw else OUT


def traces_for(scenario: str) -> Path:
    return input_root() / "traces" / scenario / f"settingC_{BLIND_START}-{BLIND_END}"


def official_a_sha256(seed: int) -> dict:
    freeze = load(FREEZE_MANIFEST)["A_checkpoints"][f"A_s{seed}"]["sha256"]
    integ = None
    for rec in load(TRAIN_INTEGRITY)["candidates"]:
        if rec.get("arm") == "A" and rec.get("seed") == seed and rec.get("slots") == 8000:
            integ = rec["sha256"]
            break
    require(integ is not None, f"training_integrity.json missing A_s{seed} 8k sha256")
    require(freeze == integ, f"FREEZE_MANIFEST sha256 != training_integrity sha256 for A_s{seed}")
    require(set(freeze) == set(REQUIRED_A_PT), f"official A_s{seed} sha256 names != required 31-file eval set")
    return freeze


def verify_a_inventory(seed: int, src: Path, models: Path) -> dict:
    """Verify A-arm 8k slot against official 31-file hashes and training 32-file inventory.

    Does not treat training complete.json['sha256'] as the source of truth (that
    key does not exist). Official eval files are the 31 *.pt in checkpoint_slots_8000
    (actors, critics, meta_controller, ValueNorm vnrom_*). training_state.pt is
    extra in complete.json['checkpoint_sha256'] and lives in models/, not the 8k slot.
    """
    errors = []
    original = sha256_tree_pt(models)
    official = official_a_sha256(seed)
    complete_path = src / "complete.json"
    if not complete_path.exists():
        errors.append(f"missing training complete.json: {complete_path}")
        return {"ok": False, "errors": errors, "disk": original, "complete_path": str(complete_path)}
    complete = load(complete_path)
    if "checkpoint_sha256" not in complete:
        errors.append(f"{complete_path} has no checkpoint_sha256 (keys={list(complete)})")
        return {"ok": False, "errors": errors, "disk": original, "complete_path": str(complete_path)}
    train_map = complete["checkpoint_sha256"]
    overlap = {k: v for k, v in train_map.items() if k != TRAINING_STATE}
    if set(train_map) != set(official) | {TRAINING_STATE}:
        errors.append(
            f"A_s{seed} complete.json checkpoint_sha256 scope is {sorted(train_map)}; "
            f"expected official 31 + {TRAINING_STATE}"
        )
    if original != official:
        # be specific
        for name in sorted(set(official) | set(original)):
            if name not in original:
                errors.append(f"missing required file: {models / name}")
            elif name not in official:
                errors.append(f"unexpected slot file: {models / name}")
            elif original[name] != official[name]:
                errors.append(
                    f"hash mismatch: {models / name} expected={official[name]} actual={original[name]}"
                )
    if overlap != official:
        for name in sorted(set(official) | set(overlap)):
            if name not in overlap:
                errors.append(f"A_s{seed} complete.json checkpoint_sha256 missing official file {name}")
            elif name not in official:
                continue
            elif overlap[name] != official[name]:
                errors.append(
                    f"hash mismatch vs training complete.json: {name} "
                    f"complete={overlap[name]} official={official[name]}"
                )
    ts = src / "models" / TRAINING_STATE
    if not ts.exists():
        errors.append(f"missing {TRAINING_STATE}: {ts}")
    elif TRAINING_STATE not in train_map:
        errors.append(f"{complete_path} checkpoint_sha256 missing {TRAINING_STATE}")
    elif sha256_file(ts) != train_map[TRAINING_STATE]:
        errors.append(
            f"hash mismatch: {ts} expected={train_map[TRAINING_STATE]} actual={sha256_file(ts)}"
        )
    if (models / TRAINING_STATE).exists():
        errors.append(f"{TRAINING_STATE} must not live inside the 8k slot: {models / TRAINING_STATE}")
    slots_txt = models / "slots.txt"
    if not slots_txt.exists():
        errors.append(f"missing extra_non_pt file: {slots_txt}")
    else:
        text = slots_txt.read_text(encoding="utf-8").strip()
        if text != "8000":
            errors.append(f"{slots_txt} content is {text!r}, expected '8000'")
    for name in VALUENORM_PT:
        if name not in original:
            errors.append(f"missing required ValueNorm file: {models / name}")
    return {
        "ok": not errors,
        "errors": errors,
        "disk": original,
        "official": official,
        "complete_path": str(complete_path),
        "complete_keys": list(complete.keys()),
        "complete_n": len(train_map),
        "official_n": len(official),
        "training_state_path": str(ts),
    }


def verify_baseline_inventory(arm: int | str, seed: int, src: Path, models: Path) -> dict:
    errors = []
    original = sha256_tree_pt(models)
    rec = load(BASELINE_JSON)["baselines"][f"{arm}_s{seed}"]
    expected = rec["sha256"]
    if original != expected:
        for name in sorted(set(expected) | set(original)):
            if name not in original:
                errors.append(f"missing required file: {models / name}")
            elif name not in expected:
                errors.append(f"unexpected baseline file: {models / name}")
            elif original[name] != expected[name]:
                errors.append(
                    f"hash mismatch: {models / name} expected={expected[name]} actual={original[name]}"
                )
    cpath = src / "complete.json"
    if cpath.exists():
        complete = load(cpath)
        if "checkpoint_sha256" in complete and complete["checkpoint_sha256"] != expected:
            errors.append(f"{cpath} checkpoint_sha256 != BASELINE.json sha256 for {arm}_s{seed}")
    return {"ok": not errors, "errors": errors, "disk": original, "expected": expected}


def verify_learned_checkpoint(arm: str, seed: int, models: Path, src: Path) -> dict:
    if arm == "A":
        report = verify_a_inventory(seed, src, models)
    else:
        report = verify_baseline_inventory(arm, seed, src, models)
    require(report["ok"], "; ".join(report["errors"]))
    return report["disk"]


def official_load_targets(arm: str, models: Path, device: str) -> list[tuple[Path, str, str]]:
    """Files the official evaluate entry actually torch.loads.

    A / Flat: tools/revision_experiment.py evaluate() uses
    torch.load(..., map_location=cli.device, weights_only=True) for
    actor_agent{i}.pt and, if runner.meta_controller, meta_controller.pt.
    build() defaults include --use_meta_controller; Flat flags add
    --no_meta_controller. model_dir is unset, so restore() does not load
    critics, ValueNorm, or training_state.pt.

    MADQN: train_adapted_madqn_settingA.evaluate_checkpoint loads only
    madqn.pt with map_location=device (cpu) and weights_only=True.
    """
    if arm == "A":
        names = [f"actor_agent{i}.pt" for i in range(10)] + ["meta_controller.pt"]
    elif arm == "flat":
        names = [f"actor_agent{i}.pt" for i in range(10)]
    elif arm == "madqn":
        names = ["madqn.pt"]
    else:
        return []
    return [(models / name, device, arm) for name in names]


def _load_weights_check(items: list[tuple[Path, str, str]]) -> tuple[list[str], list[dict]]:
    """Load-check only official entry files, with the official torch.load settings.

    Always uses weights_only=True. Does not fall back to unsafe unpickling,
    and never opens training_state.pt.
    """
    errors = []
    records = []
    try:
        import torch
    except Exception as exc:
        return [f"torch import failed during preflight load check: {exc!r}"], []
    for path, device, arm in items:
        entry = (
            "onpolicy/scripts/train/train_adapted_madqn_settingA.py:evaluate_checkpoint"
            if arm == "madqn"
            else "tools/revision_experiment.py:evaluate"
        )
        rec = {
            "path": str(path),
            "file": path.name,
            "arm": arm,
            "map_location": device,
            "weights_only": True,
            "entry": entry,
        }
        if path.name == TRAINING_STATE:
            rec["ok"] = False
            rec["error"] = "refusing to torch.load training_state.pt in preflight"
            errors.append(rec["error"] + f": {path}")
            records.append(rec)
            continue
        try:
            obj = torch.load(path, map_location=device, weights_only=True)
            rec["ok"] = True
            del obj
        except Exception as exc:
            rec["ok"] = False
            rec["error"] = repr(exc)
            errors.append(f"torch.load failed: {path}: {exc!r}")
        records.append(rec)
        if device == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    return errors, records


def _fixture(path: Path | None) -> dict | None:
    if path is None:
        return None
    return load(path)


def preflight(report_path: Path | None = None, fixture_path: Path | None = None) -> dict:
    """Check all planned jobs. Must not start any evaluation subprocess."""
    global EVAL_SUBPROCESSES_STARTED
    started_before = EVAL_SUBPROCESSES_STARTED
    fx = _fixture(fixture_path)
    errors = []
    in_root = Path(fx["input_root"]) if fx and "input_root" in fx else input_root()
    out_root = Path(fx["output_root"]) if fx and "output_root" in fx else output_root()
    planned = [tuple(j) for j in fx["jobs"]] if fx and "jobs" in fx else list(jobs())
    if not fx and len(planned) != N_JOBS:
        errors.append(f"job count {len(planned)} != {N_JOBS}")
    if not fx:
        for prot in PROTECTED_OUTPUTS:
            if out_root.resolve() == prot.resolve():
                errors.append(f"output root is a preserved failure site: {out_root}")
        if in_root.resolve() in {p.resolve() for p in PROTECTED_OUTPUTS} and out_root.resolve() == in_root.resolve():
            errors.append(f"refusing to write eval outputs into preserved site {out_root}")

    # traces
    stamp_path = in_root / "trace_hashes.json"
    if not stamp_path.exists():
        if fx or ("--allow-pending-traces" in sys.argv):
            frozen = {}
        else:
            errors.append(f"missing trace_hashes.json: {stamp_path}")
            frozen = {}
    else:
        frozen = load(stamp_path)
        if not fx and COMMITTED_TRACE_HASHES.exists():
            committed = load(COMMITTED_TRACE_HASHES)
            if frozen != committed:
                errors.append("INPUT trace_hashes.json != committed evidence/trace_hashes.json")
    seed_count = 0
    scenarios = fx.get("scenarios", list(SETTINGS)) if fx else list(SETTINGS)
    for sc in scenarios:
        dest = in_root / "traces" / sc / f"settingC_{BLIND_START}-{BLIND_END}"
        if not dest.exists():
            if fx or ("--allow-pending-traces" in sys.argv):
                continue
            errors.append(f"missing trace dir: {dest}")
            continue
        files = {p.name: sha256_file(p) for p in dest.glob("*.json")}
        expected = frozen.get(sc, {})
        if files != expected:
            for name in sorted(set(files) | set(expected)):
                if name not in files:
                    errors.append(f"missing required trace: {dest / name}")
                elif name not in expected:
                    errors.append(f"unexpected trace file: {dest / name}")
                elif files[name] != expected[name]:
                    errors.append(
                        f"hash mismatch: {dest / name} expected={expected[name]} actual={files[name]}"
                    )
        seeds = sorted(int(p.stem.split("_")[-1]) for p in dest.glob("test_seed_*.json"))
        if seeds != list(range(BLIND_START, BLIND_END + 1)):
            errors.append(f"trace seed identity/count wrong in {dest}: {seeds}")
        seed_count += len(seeds)

    allow_pending = "--allow-pending-traces" in sys.argv
    if not fx and seed_count != N_EPISODES * 4:
        if allow_pending and seed_count == 0 and not stamp_path.exists():
            result_notes_pending = True  # recorded below
        else:
            errors.append(
                f"expected {N_EPISODES * 4} seed traces across 4 scenarios, found {seed_count}"
            )

    # python / entry scripts / deps
    if not PYTHON.exists():
        errors.append(f"missing interpreter: {PYTHON}")
    for rel in (
        ROOT / "tools" / "revision_experiment.py",
        ROOT / "onpolicy" / "scripts" / "train" / "train_adapted_madqn_settingA.py",
        ROOT / "tools" / "generate_workflow_traces.py",
    ):
        if not rel.exists():
            errors.append(f"missing entry script: {rel}")
    try:
        import importlib
        importlib.import_module("absl")
        importlib.import_module("absl.flags")
    except Exception as exc:
        errors.append(f"absl import failed: {exc!r}")

    load_files = []
    job_specs = []
    for arm, seed, sc in planned:
        name = job_name(arm, seed, sc)
        dest = out_root / "eval" / name
        slack, tasks, ratio = SETTINGS[sc]
        extra = ["--deadline_slack", str(slack), "--dag_num_tasks", str(tasks), "--dag_ratio", str(ratio)]
        common_flags = [
            "--output", str(dest), "--eval_episodes", str(N_EPISODES), "--eval_seed_base", str(BLIND_START),
            "--evaluation_dirname", "evaluation", "--workflow_trace_dir",
            str(in_root / "traces" / sc / f"settingC_{BLIND_START}-{BLIND_END}"),
        ]
        models = None
        src = None
        if seed:
            if fx and arm == "A" and "a_checkpoint" in fx:
                models = Path(fx["a_checkpoint"][str(seed)])
                src = Path(fx["a_source"][str(seed)])
            elif fx and arm != "A" and "baseline_models" in fx and f"{arm}_s{seed}" in fx["baseline_models"]:
                models = Path(fx["baseline_models"][f"{arm}_s{seed}"])
                src = Path(fx["baseline_source"][f"{arm}_s{seed}"])
            else:
                src = a_source(seed) if arm == "A" else baseline_source(arm, seed)
                models = a_checkpoint(seed) if arm == "A" else baseline_models(arm, seed)
            if not models.exists():
                errors.append(f"missing model dir for {name}: {models}")
            if not src.exists():
                errors.append(f"missing source dir for {name}: {src}")
            if models.exists() and src.exists():
                if arm == "A":
                    rep = verify_a_inventory(seed, src, models)
                    errors.extend(rep["errors"])
                else:
                    rep = verify_baseline_inventory(arm, seed, src, models)
                    errors.extend(rep["errors"])
                # Load-check only the files the official evaluate entry torch.loads.
                # Inventory hash checks above still cover every frozen file,
                # including Flat/A training_state.pt, which is never loaded here.
                device = "cpu" if arm == "madqn" else "cuda"
                load_files.extend(official_load_targets(arm, models, device))
            if not (src / "manifest.json").exists() and seed and arm != "madqn":
                # madqn uses its own script; A/flat need manifest
                if arm != "madqn":
                    errors.append(f"missing manifest.json for {name}: {src / 'manifest.json'}")
        if arm == "madqn":
            cmd = [str(PYTHON), "-B", "-u", str(ROOT / "onpolicy/scripts/train/train_adapted_madqn_settingA.py"),
                   "evaluate", *common_flags, "--device", "cpu", "--preset", "settingC",
                   "--env_flags", PROTO + " " + " ".join(extra)]
        elif not seed:
            cmd = [str(PYTHON), "-B", "-u", str(ROOT / "tools/revision_experiment.py"),
                   "evaluate", *common_flags, "--baseline", arm, "--case", "full", "--seed", "0",
                   "--steps", "0", "--device", "cuda", "--preset", "settingC",
                   "--env_flags", PROTO + " " + " ".join(extra)]
        else:
            cmd = [str(PYTHON), "-B", "-u", str(ROOT / "tools/revision_experiment.py"),
                   "evaluate", *common_flags, "--device", "cuda"]
        job_specs.append({
            "name": name, "arm": arm, "seed": seed, "scenario": sc,
            "settings": {"deadline_slack": slack, "dag_num_tasks": tasks, "dag_ratio": ratio},
            "dest": str(dest),
            "models": str(models) if models else None,
            "source": str(src) if src else None,
            "traces": str(in_root / "traces" / sc / f"settingC_{BLIND_START}-{BLIND_END}"),
            "cmd": cmd,
        })
        if dest.exists() and not fx:
            # official run must not reuse leftover dests from a failed start
            errors.append(f"existing eval output {dest}")

    # Non-blind official-entry load check (no episodes, no sealed/blind generation).
    uniq = []
    seen = set()
    for item in load_files:
        path, device, arm = item
        key = (str(path.resolve()), device, arm)
        if key not in seen:
            seen.add(key)
            uniq.append(item)
    load_errors, load_records = _load_weights_check(uniq)
    errors.extend(load_errors)
    loaded_names = [r["file"] for r in load_records]
    if TRAINING_STATE in loaded_names:
        errors.append("preflight must not torch.load training_state.pt")

    started_after = EVAL_SUBPROCESSES_STARTED
    if started_after != started_before:
        errors.append(f"preflight started {started_after - started_before} evaluation subprocesses; expected 0")

    result = {
        "ok": not errors,
        "errors": errors,
        "n_jobs": len(planned),
        "jobs": [j["name"] for j in job_specs],
        "job_specs": job_specs,
        "input_root": str(in_root),
        "output_root": str(out_root),
        "eval_subprocesses_started": started_after - started_before,
        "fixture": str(fixture_path) if fixture_path else None,
        "seed_traces": seed_count,
        "load_checks": load_records,
        "load_check_count": len(load_records),
        "load_check_files": sorted(set(loaded_names)),
    }
    if report_path is not None:
        dump(report_path, result)
    return result



def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        import ctypes
        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    except Exception:
        return False


def acquire_driver_lock() -> Path:
    lock = output_root() / "driver.lock"
    if lock.exists():
        try:
            rec = load(lock)
        except Exception:
            rec = {}
        pid = rec.get("pid")
        if _pid_alive(pid) and Path(str(rec.get("out") or "")).resolve() == output_root().resolve():
            raise SystemExit(f"refusing to start a second driver; pid {pid} still holds {lock}")
    dump(lock, {"pid": os.getpid(), "out": str(output_root()), "argv": sys.argv})
    return lock


def classify_existing_job(name: str, dest: Path) -> str:
    """Return complete | failed | partial | absent."""
    fail = output_root() / "logs" / f"{name}_FAIL.json"
    if not dest.exists() and not fail.exists():
        return "absent"
    if fail.exists():
        return "failed"
    ev = dest / "evaluation"
    if not (ev / "summary.json").exists():
        return "partial"
    try:
        summary = load(ev / "summary.json")
        seeds = sorted(int(e["test_seed"]) for e in summary.get("episodes", []))
    except Exception:
        return "partial"
    if seeds == list(range(BLIND_START, BLIND_END + 1)) and len(set(seeds)) == N_EPISODES:
        return "complete"
    return "partial"


def one_job(arm, seed, sc):
    name = job_name(arm, seed, sc)
    dest = output_root() / "eval" / name
    state = classify_existing_job(name, dest)
    if state == "complete":
        return {"name": name, "seconds": 0.0, "resumed_skipped_complete": True, "exit": 0}
    if state == "failed":
        raise SystemExit(f"refusing to overwrite failed job {name}")
    if state == "partial":
        raise SystemExit(f"partial job present; cannot reliably mid-job resume, not overwriting {name}")
    frozen = load(input_root() / "trace_hashes.json")[sc]
    traces = traces_for(sc)
    require({p.name: sha256_file(p) for p in traces.glob("*.json")} == frozen, "trace mutation before " + name)
    slack, tasks, ratio = SETTINGS[sc]
    extra = ["--deadline_slack", str(slack), "--dag_num_tasks", str(tasks), "--dag_ratio", str(ratio)]
    common = [
        "--output", str(dest), "--eval_episodes", str(N_EPISODES), "--eval_seed_base", str(BLIND_START),
        "--evaluation_dirname", "evaluation", "--workflow_trace_dir", str(traces),
    ]
    dest.mkdir(parents=True, exist_ok=False)
    original = {}
    models = None
    if seed:
        src = a_source(seed) if arm == "A" else baseline_source(arm, seed)
        models = a_checkpoint(seed) if arm == "A" else baseline_models(arm, seed)
        original = verify_learned_checkpoint(arm, seed, models, src)
        (dest / "models").mkdir(parents=True)
        for file in models.glob("*.pt"):
            shutil.copy2(file, dest / "models" / file.name)
        manifest = load(src / "manifest.json")
        if arm != "madqn":
            flags = manifest["flags"]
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
        manifest.update(eval_arm=arm, eval_source=str(models), eval_scenario=sc, eval_seed_base=BLIND_START)
        dump(dest / "manifest.json", manifest)
        dump(dest / "complete.json", {
            "checkpoint_sha256": original,
            "source": str(models),
            "fixed_step": 8000 if arm == "A" else 24000,
        })
    if arm == "madqn":
        cmd = [str(PYTHON), "-B", "-u", str(ROOT / "onpolicy/scripts/train/train_adapted_madqn_settingA.py"),
               "evaluate", *common, "--device", "cpu", "--preset", "settingC",
               "--env_flags", PROTO + " " + " ".join(extra)]
    elif not seed:
        cmd = [str(PYTHON), "-B", "-u", str(ROOT / "tools/revision_experiment.py"),
               "evaluate", *common, "--baseline", arm, "--case", "full", "--seed", "0",
               "--steps", "0", "--device", "cuda", "--preset", "settingC",
               "--env_flags", PROTO + " " + " ".join(extra)]
    else:
        cmd = [str(PYTHON), "-B", "-u", str(ROOT / "tools/revision_experiment.py"),
               "evaluate", *common, "--device", "cuda"]
    log = output_root() / "logs" / f"{name}.log"
    err = output_root() / "logs" / f"{name}.err"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    global EVAL_SUBPROCESSES_STARTED
    EVAL_SUBPROCESSES_STARTED += 1
    with log.open("w", encoding="utf-8") as so, err.open("w", encoding="utf-8") as se:
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=so, stderr=se, timeout=EVAL_JOB_CAP_S)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = (log.read_text(encoding="utf-8", errors="replace") + "\n" +
                err.read_text(encoding="utf-8", errors="replace")).splitlines()[-30:]
        dump(output_root() / "logs" / f"{name}_FAIL.json", {
            "exit_code": proc.returncode, "seconds": dt, "cmd": cmd, "tail": tail,
        })
        raise SystemExit(f"EVAL FAIL {name} exit={proc.returncode}")
    ev = dest / "evaluation"
    require((ev / "summary.json").exists(), "no summary.json (do not treat training complete.json as eval done) " + name)
    summary = load(ev / "summary.json")
    seeds = sorted(e["test_seed"] for e in summary["episodes"])
    require(seeds == list(range(BLIND_START, BLIND_END + 1)), "episode identity/count " + name)
    require(len(set(seeds)) == N_EPISODES, "duplicate seeds " + name)
    require({p.name: sha256_file(p) for p in traces.glob("*.json")} == frozen, "trace changed during " + name)
    if seed:
        require(sha256_tree_pt(models) == original, "source model changed during " + name)
    evidence = output_root() / "evidence" / "eval" / name
    evidence.mkdir(parents=True, exist_ok=False)
    for fname in ("summary.json", "effective_config.json", "baseline_manifest.json"):
        if (ev / fname).exists():
            shutil.copy2(ev / fname, evidence / fname)
    if (ev / "workflows.jsonl").exists():
        with (ev / "workflows.jsonl").open("rb") as src, gzip.open(evidence / "workflows.jsonl.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
    dump(evidence / "provenance.json", {
        "trace_sha256": frozen,
        "workflows_sha256": sha256_file(ev / "workflows.jsonl") if (ev / "workflows.jsonl").exists() else None,
        "output": str(dest),
        "source_models": original,
        "source_checkpoint": str(models) if models else None,
        "seconds": dt,
        "exit_code": 0,
    })
    return {"name": name, "seconds": dt, "exit_code": 0}


def main():
    pop_empty_cuda()
    args = [a for a in sys.argv[1:] if a]
    fixture = None
    report = None
    if "--fixture" in args:
        i = args.index("--fixture")
        fixture = Path(args[i + 1])
        del args[i:i + 2]
    if "--report" in args:
        i = args.index("--report")
        report = Path(args[i + 1])
        del args[i:i + 2]
    while "--allow-pending-traces" in args:
        args.remove("--allow-pending-traces")
    mode = args[0] if args else "run"
    require(mode in {"preflight", "run", "eval"}, "usage: run_eval_32.py preflight|run [--report PATH] [--fixture PATH]")
    if mode == "preflight":
        outp = report or (output_root() / "preflight.json")
        result = preflight(outp, fixture)
        print("PREFLIGHT", "PASS" if result["ok"] else "FAIL", "errors", len(result["errors"]), "started", result["eval_subprocesses_started"], flush=True)
        if result["errors"]:
            for e in result["errors"]:
                print("ERROR", e, flush=True)
        raise SystemExit(0 if result["ok"] else 1)

    # run / eval: preflight first, then jobs. Never start subprocesses if preflight fails.
    require((input_root() / "trace_hashes.json").exists(), "traces not frozen")
    out_root = output_root()
    for prot in PROTECTED_OUTPUTS:
        require(out_root.resolve() != prot.resolve(), "refusing to write into preserved failure site " + str(out_root))
    pre_report = report or (out_root / "preflight.json")
    result = preflight(pre_report, None)
    print("PREFLIGHT", "PASS" if result["ok"] else "FAIL", "errors", len(result["errors"]), flush=True)
    if not result["ok"]:
        for e in result["errors"]:
            print("ERROR", e, flush=True)
        raise SystemExit("preflight failed; not starting evaluation subprocesses")

    acquire_driver_lock()
    planned = jobs()
    require(len(planned) == N_JOBS, f"job count {len(planned)} != {N_JOBS}")
    # Job-level resume: never overwrite failed or partial dirs; skip complete jobs.
    resume_states = {}
    for arm, seed, sc in planned:
        name = job_name(arm, seed, sc)
        resume_states[name] = classify_existing_job(name, output_root() / "eval" / name)
    failed_existing = [n for n, s in resume_states.items() if s == "failed"]
    partial_existing = [n for n, s in resume_states.items() if s == "partial"]
    if failed_existing or partial_existing:
        dump(output_root() / "RESUME_GAP.json", {
            "failed": failed_existing, "partial": partial_existing,
            "complete": [n for n, s in resume_states.items() if s == "complete"],
            "note": "Failed jobs are not overwritten. Partial jobs are preserved and not silently rerun.",
        })
        if failed_existing:
            raise SystemExit("resume gap: failed jobs present, not overwritten: " + ", ".join(failed_existing))
        if partial_existing:
            raise SystemExit("resume gap: partial jobs cannot be reliably continued mid-episode: " + ", ".join(partial_existing))
    status = {"jobs": [], "failed": None, "resume_states": resume_states}
    from concurrent.futures import ThreadPoolExecutor
    pending = list(planned)
    inflight = {}
    results = []
    with ThreadPoolExecutor(max_workers=EVAL_WORKERS) as pool:
        while pending or inflight:
            while pending and len(inflight) < EVAL_WORKERS:
                arm, seed, sc = pending.pop(0)
                fut = pool.submit(one_job, arm, seed, sc)
                inflight[fut] = (arm, seed, sc)
            done = []
            for fut in list(inflight):
                if fut.done():
                    done.append(fut)
            if not done:
                time.sleep(1.0)
                continue
            for fut in done:
                ident = inflight.pop(fut)
                try:
                    rec = fut.result()
                except SystemExit as e:
                    status["failed"] = {"job": ident, "error": str(e)}
                    dump(output_root() / "eval_status.json", status)
                    pending.clear()
                    print("STOP after failure:", e, flush=True)
                    raise
                results.append(rec)
                status["jobs"] = results
                dump(output_root() / "eval_status.json", status)
                print("DONE", rec["name"], rec["seconds"], flush=True)
    require(len(results) == N_JOBS, "incomplete without explicit failure record")
    status["pass_complete"] = True
    dump(output_root() / "eval_status.json", status)
    print("ALL 32 JOBS COMPLETE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

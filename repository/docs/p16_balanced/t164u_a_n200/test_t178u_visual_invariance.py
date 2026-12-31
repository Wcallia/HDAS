# -*- coding: utf-8 -*-
"""Non-blind visualizer invariance test on existing 25001 traces (NOT 26001-26200).

Does not train, does not generate new eval inputs, does not write into official OUTs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HDAS = ROOT.parents[1]
VENV_SP = HDAS / ".venv_hdas" / "Lib" / "site-packages"
PYTHON = Path(r"D:\python\python.exe")
sys.path.insert(0, str(HERE))
import common as C

TRACE = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p16_a_independent_25001_20261119_t163u_eval1\traces\C0\settingC_25001-25020")
TEST_ROOT = Path(r"D:\hdas_t164u\t178u_vis_test")
VIS = ROOT / "onpolicy" / "envs" / "my" / "visualize.py"


def apply_env():
    parts = [str(ROOT), str(VENV_SP)]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("P1_SKIP_ROLLOUT_DUMP", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    for name in ("HDAS_DIAG", "HDAS_P10_DECISION_DIAG", "HDAS_LOCAL_MASK", "HDAS_DIAG_PERTURB",
                 "HDAS_FIRST_INFEAS", "HDAS_TRAIN_DIAG", "HDAS_TRAIN_MIX_LOG"):
        os.environ.pop(name, None)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_two_ep(dest: Path, skip_visual: bool) -> dict:
    if dest.exists():
        raise SystemExit(f"refuse overwrite {dest}")
    dest.mkdir(parents=True)
    models_src = C.a_checkpoint(1)
    src = C.a_source(1)
    (dest / "models").mkdir()
    for f in models_src.glob("*.pt"):
        shutil.copy2(f, dest / "models" / f.name)
    manifest = C.load(src / "manifest.json")
    flags = manifest.get("flags") or []
    cleaned = []
    it = iter(flags)
    for arg in it:
        if arg in ("--train_scenario_mix", "--train_scenario_balanced"):
            continue
        if arg == "--eft_kl_beta":
            next(it)
            continue
        cleaned.append(arg)
    extra = ["--deadline_slack", "10", "--dag_num_tasks", "8", "--dag_ratio", "10"]
    manifest["flags"] = cleaned + extra
    manifest.update(eval_arm="A", eval_source=str(models_src), eval_scenario="C0", eval_seed_base=25001)
    C.dump(dest / "manifest.json", manifest)
    C.dump(dest / "complete.json", {"checkpoint_sha256": C.sha256_tree_pt(models_src), "source": str(models_src), "fixed_step": 8000})
    apply_env()
    if skip_visual:
        os.environ["HDAS_T178U_SKIP_VISUAL_RENDER"] = "1"
    else:
        os.environ.pop("HDAS_T178U_SKIP_VISUAL_RENDER", None)
    log = dest / "job.log"
    err = dest / "job.err"
    cmd = [str(PYTHON), "-B", "-u", str(ROOT / "tools" / "revision_experiment.py"),
           "evaluate", "--output", str(dest), "--eval_episodes", "2", "--eval_seed_base", "25001",
           "--evaluation_dirname", "evaluation", "--workflow_trace_dir", str(TRACE), "--device", "cuda"]
    t0 = __import__("time").time()
    with log.open("w", encoding="utf-8") as so, err.open("w", encoding="utf-8") as se:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ), stdout=so, stderr=se, timeout=1800)
    dt = __import__("time").time() - t0
    ev = dest / "evaluation"
    rec = {
        "dest": str(dest),
        "exit_code": proc.returncode,
        "seconds": dt,
        "skip_visual": skip_visual,
        "visualize_py_sha256": sha(VIS),
        "skip_env": os.environ.get("HDAS_T178U_SKIP_VISUAL_RENDER"),
    }
    if proc.returncode != 0:
        rec["err_tail"] = err.read_text(encoding="utf-8", errors="replace")[-3000:]
        rec["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-2000:]
        return rec
    rec["summary_sha256"] = sha(ev / "summary.json")
    rec["workflows_sha256"] = sha(ev / "workflows.jsonl")
    rec["episode_files"] = {}
    for seed in (25001, 25002):
        rec["episode_files"][str(seed)] = {
            "actions": sha(ev / f"actions_seed{seed}.jsonl"),
            "assignments": sha(ev / f"assignments_seed{seed}.jsonl") if (ev / f"assignments_seed{seed}.jsonl").exists() else None,
            "decisions": sha(ev / f"decisions_seed{seed}.jsonl") if (ev / f"decisions_seed{seed}.jsonl").exists() else None,
            "exo": sha(ev / f"exo_seed{seed}.jsonl") if (ev / f"exo_seed{seed}.jsonl").exists() else None,
            "exo_hashes": sha(ev / f"exo_hashes_seed{seed}.json") if (ev / f"exo_hashes_seed{seed}.json").exists() else None,
        }
    summary = C.load(ev / "summary.json")
    rec["episodes"] = summary.get("episodes")
    return rec


def compare(a: dict, b: dict) -> dict:
    keys = ["summary_sha256", "workflows_sha256", "episode_files", "episodes"]
    return {
        "same_summary_hash": a.get("summary_sha256") == b.get("summary_sha256"),
        "same_workflows_hash": a.get("workflows_sha256") == b.get("workflows_sha256"),
        "same_episode_files": a.get("episode_files") == b.get("episode_files"),
        "same_episode_metrics": a.get("episodes") == b.get("episodes"),
        "a_exit": a.get("exit_code"),
        "b_exit": b.get("exit_code"),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test_t178u_visual_invariance.py baseline|skip|closeonly|compare", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    if mode in {"baseline", "skip", "closeonly"}:
        dest = TEST_ROOT / mode
        rec = run_two_ep(dest, skip_visual=(mode == "skip"))
        (TEST_ROOT / f"{mode}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: rec[k] for k in rec if k not in ("err_tail", "log_tail", "episodes")}, indent=2))
        return 0 if rec["exit_code"] == 0 else 1
    if mode == "compare":
        def loadm(name):
            return json.loads((TEST_ROOT / f"{name}.json").read_text(encoding="utf-8"))
        base = loadm("baseline")
        out = {"baseline_vs_skip": compare(base, loadm("skip")) if (TEST_ROOT / "skip.json").exists() else None,
               "baseline_vs_closeonly": compare(base, loadm("closeonly")) if (TEST_ROOT / "closeonly.json").exists() else None}
        (TEST_ROOT / "COMPARE.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        skip_ok = out["baseline_vs_skip"] and all(out["baseline_vs_skip"][k] is True for k in
                    ("same_summary_hash", "same_workflows_hash", "same_episode_files", "same_episode_metrics"))
        close_ok = out["baseline_vs_closeonly"] and all(out["baseline_vs_closeonly"][k] is True for k in
                    ("same_summary_hash", "same_workflows_hash", "same_episode_files", "same_episode_metrics")) if out["baseline_vs_closeonly"] else None
        print("SKIP_OK", skip_ok, "CLOSEONLY_OK", close_ok)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

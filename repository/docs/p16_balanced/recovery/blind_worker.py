"""Worker process entry point for P16 Arm-A blind test.
Handles trace generation and individual evaluation job execution with rigorous provenance recording.
"""
import gzip
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parent
ROOT = DOC.parents[1]

# Prepend necessary project paths
sys.path[:0] = [
    str(ROOT / "tools"),
    str(ROOT.parents[1] / ".venv_hdas/Lib/site-packages"),
    str(ROOT),
    str(DOC),
    str(HERE),
]

import blind_common as bc


def run_script(path, argv):
    sys.argv = [str(path)] + argv
    runpy.run_path(str(path), run_name="__main__")


def generate_traces():
    print("Generating blind traces 25001-25020 for four scenarios...", flush=True)
    for sc, (slack, tasks, ratio) in bc.SETTINGS.items():
        out_dir = bc.TRACE_DIR / sc
        out_dir.mkdir(parents=True, exist_ok=True)
        run_script(
            ROOT / "tools/generate_workflow_traces.py",
            [
                "--preset", "settingC",
                "--seed_start", str(bc.BLIND_START),
                "--seed_end", str(bc.BLIND_END),
                "--deadline_slack", str(slack),
                "--dag_num_tasks", str(tasks),
                "--dag_ratio", str(ratio),
                "--out_root", str(out_dir),
            ],
        )
    # Lock trace hashes
    frozen = {}
    for sc in bc.SCENARIOS:
        p = bc.trace_sc_dir(sc)
        traces = sorted(list(p.glob("test_seed_*.json")))
        bc.require(len(traces) == bc.NUM_EPISODES, f"Expected 20 traces in {sc}, found {len(traces)}")
        frozen[sc] = {f.name: bc.sha(f) for f in p.glob("*.json")}
    bc.dump(bc.BLIND_DIR / "trace_hashes.json", frozen)
    print("Blind traces generated and hashes successfully locked.", flush=True)


def evaluate_job(arm, seed, sc):
    name = bc.job_name(arm, seed, sc)
    dest = bc.EVAL_DIR / name
    bc.require(not dest.exists(), f"Existing eval output directory: {name}")

    trace_hashes_file = bc.BLIND_DIR / "trace_hashes.json"
    bc.require(trace_hashes_file.exists(), "trace_hashes.json not found; traces must be generated first")
    frozen_sc_hashes = bc.load(trace_hashes_file)[sc]
    current_sc_hashes = {p.name: bc.sha(p) for p in bc.trace_sc_dir(sc).glob("*.json")}
    bc.require(current_sc_hashes == frozen_sc_hashes, f"Trace mutation detected before running {name}")

    slack, tasks, ratio = bc.SETTINGS[sc]
    extra = ["--deadline_slack", str(slack), "--dag_num_tasks", str(tasks), "--dag_ratio", str(ratio)]
    common = [
        "--output", str(dest),
        "--eval_episodes", str(bc.NUM_EPISODES),
        "--eval_seed_base", str(bc.BLIND_START),
        "--evaluation_dirname", "evaluation",
        "--workflow_trace_dir", str(bc.trace_sc_dir(sc)),
    ]

    models = None
    original_hashes = {}
    if seed:
        src = bc.source(arm, seed)
        models = bc.model_dir(arm, seed)
        bc.require(models.exists(), f"Model directory not found: {models}")
        original_hashes = {p.name: bc.sha(p) for p in models.glob("*.pt")}

        if arm == "A":
            expected = bc.load(HERE / "actual_restart3/training_integrity.json")["candidates"][seed - 1]["sha256"]
        else:
            baseline_data = bc.load(DOC / "BASELINE.json")["baselines"][f"{arm}_s{seed}"]
            expected = baseline_data["sha256"]

        for k, v in expected.items():
            bc.require(original_hashes.get(k) == v, f"Checkpoint file {k} hash mismatch in {name}")

        (dest / "models").mkdir(parents=True, exist_ok=True)
        for f in models.glob("*.pt"):
            shutil.copy2(f, dest / "models" / f.name)

        manifest = bc.load(src / "manifest.json")
        if arm != "madqn":
            flags = manifest.get("flags", [])
            cleaned = []
            it = iter(flags)
            for arg in it:
                if arg in ("--train_scenario_mix", "--train_scenario_balanced"):
                    continue
                if arg == "--eft_kl_beta":
                    next(it, None)
                    continue
                cleaned.append(arg)
            manifest["flags"] = cleaned + extra
        manifest.update(
            eval_arm=arm,
            eval_source=str(models),
            eval_scenario=sc,
            eval_seed_base=bc.BLIND_START,
        )
        bc.dump(dest / "manifest.json", manifest)
        bc.dump(
            dest / "complete.json",
            dict(
                checkpoint_sha256=original_hashes,
                source=str(models),
                fixed_step=8000 if arm == "A" else 24000,
            ),
        )

    print(f"Starting execution of job {name}...", flush=True)
    if arm == "madqn":
        run_script(
            ROOT / "onpolicy/scripts/train/train_adapted_madqn_settingA.py",
            ["evaluate", *common, "--device", "cpu", "--preset", "settingC", "--env_flags", bc.PROTO + " " + " ".join(extra)],
        )
    elif not seed:
        run_script(
            ROOT / "tools/revision_experiment.py",
            [
                "evaluate", *common,
                "--baseline", arm,
                "--case", "full",
                "--seed", "0",
                "--steps", "0",
                "--device", "cuda",
                "--preset", "settingC",
                "--env_flags", bc.PROTO + " " + " ".join(extra),
            ],
        )
    else:
        run_script(ROOT / "tools/revision_experiment.py", ["evaluate", *common, "--device", "cuda"])

    # Integrity verifications
    ev = dest / "evaluation"
    summary_path = ev / "summary.json"
    bc.require(summary_path.exists(), f"Evaluation summary missing for {name}")
    summary = bc.load(summary_path)

    observed_seeds = sorted(e["test_seed"] for e in summary["episodes"])
    expected_seeds = list(range(bc.BLIND_START, bc.BLIND_END + 1))
    bc.require(observed_seeds == expected_seeds, f"Episode seeds mismatch in {name}: {observed_seeds} vs {expected_seeds}")

    post_trace_hashes = {p.name: bc.sha(p) for p in bc.trace_sc_dir(sc).glob("*.json")}
    bc.require(post_trace_hashes == frozen_sc_hashes, f"Trace file mutation detected during {name}")

    if seed and models:
        post_model_hashes = {p.name: bc.sha(p) for p in models.glob("*.pt")}
        bc.require(post_model_hashes == original_hashes, f"Source model mutation detected during {name}")

    # Evidence preservation
    evidence = bc.BLIND_DIR / "eval" / name
    evidence.mkdir(parents=True, exist_ok=False)
    for fname in ("summary.json", "effective_config.json", "baseline_manifest.json"):
        if (ev / fname).exists():
            shutil.copy2(ev / fname, evidence / fname)

    # Workflow digest & compression
    wf_file = ev / "workflows.jsonl"
    bc.require(wf_file.exists(), f"workflows.jsonl missing for {name}")
    from docs.p15_eft_kl.aggregate_p15_22001 import wf_digest
    bc.dump(evidence / "workflow_digest.json", wf_digest(wf_file))
    with wf_file.open("rb") as srcfile, gzip.open(evidence / "workflows.jsonl.gz", "wb") as target:
        shutil.copyfileobj(srcfile, target)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    bc.dump(
        evidence / "provenance.json",
        dict(
            trace_sha256=frozen_sc_hashes,
            workflows_sha256=bc.sha(wf_file),
            output=str(dest),
            source_models=original_hashes if seed else {},
            source_checkpoint=str(models) if seed else None,
            git_commit=git_commit,
        ),
    )
    print(f"EVAL COMPLETE {name}", flush=True)


def main():
    import torch
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    mode = sys.argv[1]
    args = sys.argv[2:]
    if mode == "traces":
        generate_traces()
    elif mode == "eval":
        arm = args[0]
        seed = int(args[1])
        sc = args[2]
        evaluate_job(arm, seed, sc)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()

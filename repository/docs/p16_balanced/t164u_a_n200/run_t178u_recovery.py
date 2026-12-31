#!/usr/bin/env python
"""t178u scheme-A recovery driver.

Runs only the 28 jobs that are not the frozen-complete A_s1 four.
Writes exclusively to HDAS_T164U_OUTPUT (the new attempt directory).
Reads traces and does not write to the original t164u OUT or its driver.lock.

Job specs, device, N=200, seed_base=26001, official evaluate entry, workers=4
and stats definitions are unchanged. This file is a technical-recovery revision
(t178u); it is not a claim that the frozen t164 driver already supported this.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C
import run_eval_32 as D

ORIG = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120")
NEW = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120_t178u_attempt2")
FROZEN_KEEP = {"A_s1_C0", "A_s1_slack3", "A_s1_ratio20", "A_s1_stress"}
N_RECOVERY_JOBS = C.N_JOBS - len(FROZEN_KEEP)  # 28
EXPECTED_TRACE = "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab"
A_S1_SUMMARY = {
    "A_s1_C0": "18280ef44675a334d98b987136e104e4f5ab975f52f5e35b07f10107a55355f3",
    "A_s1_slack3": "a3cd978dab19b481fc3a7cc856623a2dd59ecbd815421cd1bc3590cce9ceb972",
    "A_s1_ratio20": "6bca638db7ccf690ad790bfe39b184d2ea9197e4986a79f7536b60a2a50724fd",
    "A_s1_stress": "15b20b5b4f3ea36f36796762d01f52c1d462bd604f09fe3bb7782f517802c6ab",
}
A_S1_WORKFLOWS = {
    "A_s1_C0": "580e42e7cb688a0bf77636615d86a0b202e423c178c5179e2cbd1aae77af4505",
    "A_s1_slack3": "e0594de2f07c73713c0cc9e02502f788c39e8679b09ccfdbd76d7bd5eb0ce73b",
    "A_s1_ratio20": "bf47428cd469c2eec722fbe60b1d9f4ed52edfd3027c53da4e2ea125caa07e26",
    "A_s1_stress": "6ee72df6d3c11f4926aa9359e21f6efd152d9a408437d02445413a6d508300d6",
}


def recovery_jobs():
    return [j for j in C.jobs() if C.job_name(*j) not in FROZEN_KEEP]


def _require_isolation() -> None:
    inp = D.input_root().resolve()
    out = D.output_root().resolve()
    C.require(inp == ORIG.resolve(), f"INPUT must be original OUT, got {inp}")
    C.require(out == NEW.resolve(), f"OUTPUT must be attempt2, got {out}")
    C.require(out != inp, "recovery must not write into the original OUT")
    C.require(out != Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120").resolve(), "isolation")
    orig_lock = ORIG / "driver.lock"
    C.require(orig_lock.exists(), "original stale lock missing; refusing to proceed without the archived site")


def verify_original_four() -> list[str]:
    errors = []
    for name, sum_sha in A_S1_SUMMARY.items():
        dest = ORIG / "eval" / name
        ev = dest / "evaluation"
        if not (ev / "summary.json").exists() or not (ev / "workflows.jsonl").exists():
            errors.append(f"original complete job missing official files: {name}")
            continue
        if D.classify_existing_job(name, dest) != "complete":
            # classify uses output_root()/logs FAIL.json — would look in NEW. Do not use it
            # on original paths. Check identity here instead.
            pass
        try:
            summary = C.load(ev / "summary.json")
            seeds = sorted(int(e["test_seed"]) for e in summary.get("episodes", []))
        except Exception as exc:
            errors.append(f"{name} summary unreadable: {exc!r}")
            continue
        if seeds != list(range(C.BLIND_START, C.BLIND_END + 1)) or len(set(seeds)) != C.N_EPISODES:
            errors.append(f"{name} official seed identity not 26001-26200")
        got_s = C.sha256_file(ev / "summary.json")
        got_w = C.sha256_file(ev / "workflows.jsonl")
        if got_s != sum_sha:
            errors.append(f"{name} summary.json hash changed: {got_s} != {sum_sha}")
        if got_w != A_S1_WORKFLOWS[name]:
            errors.append(f"{name} workflows.jsonl hash changed: {got_w}")
        models = dest / "models"
        official = C.sha256_tree_pt(C.a_checkpoint(1))
        if C.sha256_tree_pt(models) != official:
            errors.append(f"{name} dest models no longer match official A_s1 8k checkpoint")
    return errors


def preflight_recovery(report_path: Path) -> dict:
    _require_isolation()
    errors = []
    # Reuse official preflight for the 28 recovery jobs via a fixture so n_jobs!=32 is allowed.
    planned = recovery_jobs()
    C.require(len(planned) == N_RECOVERY_JOBS, f"recovery job count {len(planned)}")
    fixture = {
        "input_root": str(D.input_root()),
        "output_root": str(D.output_root()),
        "jobs": [list(j) for j in planned],
        "scenarios": list(C.SCENARIOS),
    }
    fx_path = D.output_root() / "preflight_fixture_28.json"
    C.dump(fx_path, fixture)
    result = D.preflight(report_path, fx_path)
    errors.extend(result.get("errors") or [])
    # traces vs committed 5a8484
    th = D.input_root() / "trace_hashes.json"
    got = C.sha256_file(th) if th.exists() else None
    if got != EXPECTED_TRACE:
        errors.append(f"trace_hashes.json sha256 {got} != {EXPECTED_TRACE}")
    errors.extend(verify_original_four())
    if D.output_root().resolve() == ORIG.resolve():
        errors.append("refusing: attempt2 output equals original OUT")
    result["ok"] = not errors
    result["errors"] = errors
    result["recovery_jobs"] = [C.job_name(*j) for j in planned]
    result["frozen_keep"] = sorted(FROZEN_KEEP)
    result["n_recovery_jobs"] = len(planned)
    result["original_four_hash_check"] = "see errors if any"
    result["trace_hashes_sha256"] = got
    result["skip_visual_render"] = os.environ.get("HDAS_T178U_SKIP_VISUAL_RENDER")
    C.dump(report_path, result)
    return result


def run_recovery() -> int:
    _require_isolation()
    report = D.output_root() / "preflight.json"
    result = preflight_recovery(report)
    print("PREFLIGHT", "PASS" if result["ok"] else "FAIL", "errors", len(result["errors"]),
          "started", result.get("eval_subprocesses_started"), flush=True)
    if not result["ok"]:
        for e in result["errors"]:
            print("ERROR", e, flush=True)
        return 1
    if result.get("eval_subprocesses_started"):
        print("ERROR preflight started eval subprocesses", flush=True)
        return 1

    # Own lock in the NEW directory only.
    D.acquire_driver_lock()
    planned = recovery_jobs()
    C.require(len(planned) == N_RECOVERY_JOBS, "recovery job count")
    resume_states = {}
    for arm, seed, sc in planned:
        name = C.job_name(arm, seed, sc)
        resume_states[name] = D.classify_existing_job(name, D.output_root() / "eval" / name)
    failed_existing = [n for n, s in resume_states.items() if s == "failed"]
    partial_existing = [n for n, s in resume_states.items() if s == "partial"]
    if failed_existing or partial_existing:
        C.dump(D.output_root() / "RESUME_GAP.json", {
            "failed": failed_existing,
            "partial": partial_existing,
            "complete": [n for n, s in resume_states.items() if s == "complete"],
            "note": "t178u attempt2: failed/partial jobs in the NEW directory are not overwritten or cherry-picked.",
        })
        if failed_existing:
            raise SystemExit("resume gap in attempt2 (not overwritten): " + ", ".join(failed_existing))
        if partial_existing:
            raise SystemExit("partial attempt2 jobs cannot be mid-job resumed: " + ", ".join(partial_existing))

    status = {"jobs": [], "failed": None, "resume_states": resume_states, "recovery": "t178u_attempt2"}
    from concurrent.futures import ThreadPoolExecutor
    pending = list(planned)
    inflight = {}
    results = []
    with ThreadPoolExecutor(max_workers=C.EVAL_WORKERS) as pool:
        while pending or inflight:
            while pending and len(inflight) < C.EVAL_WORKERS:
                arm, seed, sc = pending.pop(0)
                fut = pool.submit(D.one_job, arm, seed, sc)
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
                    C.dump(D.output_root() / "eval_status.json", status)
                    pending.clear()
                    print("STOP after failure:", e, flush=True)
                    raise
                results.append(rec)
                status["jobs"] = results
                C.dump(D.output_root() / "eval_status.json", status)
                print("DONE", rec["name"], rec.get("seconds"), rec.get("resumed_skipped_complete"), flush=True)
    C.require(len(results) == N_RECOVERY_JOBS, "incomplete recovery without explicit failure record")
    status["pass_complete"] = True
    C.dump(D.output_root() / "eval_status.json", status)
    print("ALL 28 RECOVERY JOBS COMPLETE", flush=True)
    return 0


def main() -> int:
    D.pop_empty_cuda()
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode not in {"preflight", "run", "eval"}:
        print("usage: run_t178u_recovery.py preflight|eval", file=sys.stderr)
        return 2
    if mode == "preflight":
        result = preflight_recovery(D.output_root() / "preflight.json")
        print("PREFLIGHT", "PASS" if result["ok"] else "FAIL", "errors", len(result["errors"]),
              "started", result.get("eval_subprocesses_started"), flush=True)
        if result["errors"]:
            for e in result["errors"]:
                print("ERROR", e, flush=True)
        return 0 if result["ok"] else 1
    return run_recovery()


if __name__ == "__main__":
    raise SystemExit(main())

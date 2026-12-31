#!/usr/bin/env python3
# Read-only audit + snapshot of the t168u / t164u eval interrupt site.
# Does not modify eval/, traces/, original logs, lock, or status.
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

DOC = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200")
sys.path.insert(0, str(DOC))
import common  # frozen helpers only

SH = timezone(timedelta(hours=8))
OUT = common.OUT
SNAP = Path(r"D:\hdas_t164u\p16_a_independent_26001_20261120\evidence\t168u_interrupt_20261120_1716")
COPIES = SNAP / "copies"
REPO = DOC.parents[2]
BLIND_START, BLIND_END = common.BLIND_START, common.BLIND_END
N_EPISODES = common.N_EPISODES
EXPECTED_SEEDS = list(range(BLIND_START, BLIND_END + 1))
JSONL_PAT = re.compile(
    r"^(actions|assignments|exo|decisions|diag_events|diag_submissions|"
    r"diag_probe|mask_triggers|reward_comp|first_infeas)_seed(\d+)\.jsonl$"
)
JSON_PAT = re.compile(r"^(reward_totals|exo_hashes|mask_stats)_seed(\d+)\.json$")
SUMMARY_KEYS = {
    "AMS", "CDC", "WSR", "admitted", "arrived", "completed",
    "exo_trail_sha256", "failed", "final_slot", "late", "success",
    "test_seed", "unfinished",
}


def now_sh() -> str:
    return datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_meta(p: Path) -> dict:
    st = p.stat()
    return {
        "path": str(p),
        "bytes": st.st_size,
        "mtime_asia_shanghai": datetime.fromtimestamp(st.st_mtime, SH).strftime("%Y-%m-%d %H:%M:%S"),
        "sha256": sha256_file(p),
    }


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def parse_jsonl(p: Path) -> tuple[int, int, str | None]:
    """Return (n_nonempty, n_ok, first_error)."""
    n = 0
    ok = 0
    err = None
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            n += 1
            try:
                json.loads(line)
                ok += 1
            except Exception as exc:
                if err is None:
                    err = f"line {i}: {exc}"
    return n, ok, err


def classify(name: str, dest: Path) -> str:
    fail = OUT / "logs" / f"{name}_FAIL.json"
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
    if seeds == EXPECTED_SEEDS and len(set(seeds)) == N_EPISODES:
        return "complete"
    return "partial"


def per_seed_files(ev: Path) -> dict[int, dict[str, Path]]:
    by: dict[int, dict[str, Path]] = defaultdict(dict)
    if not ev.exists():
        return {}
    for p in ev.iterdir():
        if not p.is_file():
            continue
        m = JSONL_PAT.match(p.name) or JSON_PAT.match(p.name)
        if not m:
            continue
        typ, seed = m.group(1), int(m.group(2))
        by[seed][typ] = p
    return dict(by)


def audit_job(arm, seed, sc) -> dict:
    name = common.job_name(arm, seed, sc)
    dest = OUT / "eval" / name
    ev = dest / "evaluation"
    state = classify(name, dest)
    rec: dict = {
        "name": name,
        "arm": arm,
        "checkpoint_seed": seed,
        "scenario": sc,
        "classify": state,
        "dest_exists": dest.exists(),
        "fail_json_exists": (OUT / "logs" / f"{name}_FAIL.json").exists(),
    }
    if not dest.exists():
        rec["written_seed_file_groups"] = 0
        rec["per_seed_artifacts_ok"] = []
        rec["per_seed_incomplete_or_invalid"] = []
        return rec

    rec["dest_meta"] = {
        "mtime_asia_shanghai": datetime.fromtimestamp(dest.stat().st_mtime, SH).strftime("%Y-%m-%d %H:%M:%S"),
    }
    top = {}
    for p in dest.iterdir():
        if p.is_file():
            top[p.name] = file_meta(p)
    rec["dest_files"] = {k: {"bytes": v["bytes"], "mtime_asia_shanghai": v["mtime_asia_shanghai"], "sha256": v["sha256"]} for k, v in top.items()}

    ev_other = []
    if ev.exists():
        for p in ev.iterdir():
            if p.is_file() and not JSONL_PAT.match(p.name) and not JSON_PAT.match(p.name):
                ev_other.append({"name": p.name, **file_meta(p)})
    rec["evaluation_non_per_seed"] = ev_other

    by = per_seed_files(ev) if ev.exists() else {}
    rec["written_seed_file_groups"] = len(by)
    rec["written_seeds_min_max"] = [min(by), max(by)] if by else None
    rec["written_seeds_sorted"] = sorted(by)
    expected_from_start = list(range(BLIND_START, BLIND_START + len(by))) if by else []
    rec["written_seeds_contiguous_from_26001"] = sorted(by) == expected_from_start and (not by or min(by) == BLIND_START)
    rec["seed_type_counts"] = {str(s): sorted(types) for s, types in sorted(by.items())}

    # model hashes if present
    models = dest / "models"
    if models.exists() and seed:
        disk = common.sha256_tree_pt(models)
        rec["dest_model_n"] = len(disk)
        rec["dest_model_sha256"] = disk
        declared = None
        if (dest / "complete.json").exists():
            try:
                declared = load(dest / "complete.json").get("checkpoint_sha256")
            except Exception as exc:
                rec["complete_json_error"] = repr(exc)
        rec["dest_models_match_complete_json"] = disk == declared if declared is not None else None
        src = common.a_checkpoint(seed) if arm == "A" else common.baseline_models(arm, seed)
        official = common.sha256_tree_pt(src) if src.exists() else None
        rec["official_source"] = str(src)
        rec["dest_models_match_official_source"] = disk == official if official is not None else None
        if official is not None and disk != official:
            rec["model_mismatches"] = sorted(set(disk) ^ set(official) | {k for k in set(disk) & set(official) if disk[k] != official[k]})

    # summary / workflows (official job completeness)
    if ev.exists() and (ev / "summary.json").exists():
        summary = load(ev / "summary.json")
        eps = summary.get("episodes") or []
        rec["summary_n_episodes"] = len(eps)
        seeds = [int(e["test_seed"]) for e in eps]
        rec["summary_unique"] = len(set(seeds))
        rec["summary_duplicates"] = sorted(s for s, c in Counter(seeds).items() if c > 1)
        rec["summary_missing_expected"] = [s for s in EXPECTED_SEEDS if s not in set(seeds)]
        rec["summary_unexpected"] = [s for s in seeds if s not in set(EXPECTED_SEEDS)]
        rec["summary_identity_ok"] = seeds == EXPECTED_SEEDS or sorted(seeds) == EXPECTED_SEEDS
        # keep official list order check separate: official classify uses sorted()
        rec["summary_sorted_equals_26001_26200"] = sorted(seeds) == EXPECTED_SEEDS and len(set(seeds)) == N_EPISODES
        missing_keys = []
        zero_admitted = []
        for e in eps:
            miss = sorted(SUMMARY_KEYS - set(e))
            if miss:
                missing_keys.append({"test_seed": e.get("test_seed"), "missing": miss})
            if e.get("admitted") == 0:
                zero_admitted.append(int(e["test_seed"]))
        rec["summary_episodes_missing_keys"] = missing_keys
        rec["zero_admitted_seeds"] = zero_admitted
        rec["zero_admitted_n"] = len(zero_admitted)

    if ev.exists() and (ev / "workflows.jsonl").exists():
        n, ok, err = parse_jsonl(ev / "workflows.jsonl")
        rec["workflows_jsonl"] = {"bytes": (ev / "workflows.jsonl").stat().st_size, "n_nonempty": n, "n_ok": ok, "error": err}
        wf_seeds = []
        with (ev / "workflows.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    wf_seeds.append(int(json.loads(line)["test_seed"]))
                except Exception as exc:
                    rec.setdefault("workflows_parse_errors", []).append(repr(exc))
                    break
        rec["workflows_unique_test_seeds"] = sorted(set(wf_seeds))
        rec["workflows_n_lines"] = len(wf_seeds)
        rec["workflows_unique_n"] = len(set(wf_seeds))
        if ev.exists() and (ev / "summary.json").exists():
            summary = load(ev / "summary.json")
            sum_seeds = sorted(int(e["test_seed"]) for e in summary.get("episodes", []))
            rec["workflows_unique_equals_summary_seeds"] = sorted(set(wf_seeds)) == sum_seeds

    # per-seed artifact completeness vs complete-job type union/intersection later filled
    rec["_by_seed_types"] = {int(s): sorted(types) for s, types in by.items()}
    rec["_by_seed_meta"] = {}
    for s, types in by.items():
        rec["_by_seed_meta"][int(s)] = {
            typ: {
                "bytes": p.stat().st_size,
                "mtime_asia_shanghai": datetime.fromtimestamp(p.stat().st_mtime, SH).strftime("%Y-%m-%d %H:%M:%S"),
            }
            for typ, p in types.items()
        }
    return rec


def apply_type_baseline(jobs_out: list[dict], required_types: set[str]) -> None:
    for rec in jobs_out:
        if "_by_seed_types" not in rec:
            rec["per_seed_artifacts_ok"] = []
            rec["per_seed_artifacts_ok_n"] = 0
            rec["per_seed_incomplete_or_invalid"] = []
            rec["per_seed_incomplete_or_invalid_n"] = 0
            rec["required_types"] = sorted(required_types)
            rec["last_written_seed"] = None
            rec["last_written_seed_is_artifacts_ok"] = None
            rec["accepted_complete_episodes_job_level"] = 0
            rec["written_not_job_accepted"] = 0
            rec["written_seed_file_groups"] = rec.get("written_seed_file_groups") or 0
            continue
        by = rec.pop("_by_seed_types")
        meta = rec.pop("_by_seed_meta", {})
        ok_seeds = []
        bad = []
        ev = OUT / "eval" / rec["name"] / "evaluation"
        for s in sorted(by):
            types = set(by[s])
            missing = sorted(required_types - types)
            extra = sorted(types - required_types)
            problems = []
            if missing:
                problems.append({"missing_types": missing})
            # parse required types
            parse_errs = []
            exo_issue = None
            for typ in sorted(types):
                if typ not in required_types and typ not in types:
                    continue
                p = ev / (
                    f"{typ}_seed{s}.jsonl" if typ in {
                        "actions", "assignments", "exo", "decisions", "diag_events",
                        "diag_submissions", "diag_probe", "mask_triggers", "reward_comp", "first_infeas",
                    } else f"{typ}_seed{s}.json"
                )
                # typ may use json or jsonl; locate from actual name
                cands = list(ev.glob(f"{typ}_seed{s}.*"))
                if not cands:
                    parse_errs.append(f"{typ}: missing file")
                    continue
                p = cands[0]
                if p.suffix == ".jsonl":
                    n, n_ok, err = parse_jsonl(p)
                    if err or n_ok != n:
                        parse_errs.append(f"{p.name}: {err} nonempty={n} ok={n_ok}")
                else:
                    try:
                        obj = json.loads(p.read_text(encoding="utf-8"))
                    except Exception as exc:
                        parse_errs.append(f"{p.name}: {exc}")
                        obj = None
                    if typ == "exo_hashes" and obj is not None:
                        trail = obj.get("trail_sha256")
                        if not (isinstance(trail, str) and len(trail) == 64):
                            exo_issue = f"trail_sha256 invalid: {trail!r}"
            if parse_errs:
                problems.append({"parse": parse_errs})
            if exo_issue:
                problems.append({"exo_hashes": exo_issue})
            last_mtime = None
            if s in meta:
                times = [v["mtime_asia_shanghai"] for v in meta[s].values()]
                last_mtime = max(times) if times else None
            entry = {"test_seed": s, "types": sorted(types), "n_types": len(types), "last_mtime_asia_shanghai": last_mtime}
            if problems:
                entry["problems"] = problems
                if extra:
                    entry["extra_types"] = extra
                bad.append(entry)
            else:
                if extra:
                    entry["extra_types"] = extra
                ok_seeds.append(s)
        rec["per_seed_artifacts_ok"] = ok_seeds
        rec["per_seed_artifacts_ok_n"] = len(ok_seeds)
        rec["per_seed_incomplete_or_invalid"] = bad
        rec["per_seed_incomplete_or_invalid_n"] = len(bad)
        rec["required_types"] = sorted(required_types)
        # last written seed
        written = rec.get("written_seeds_sorted") or []
        rec["last_written_seed"] = written[-1] if written else None
        if written:
            last = written[-1]
            rec["last_written_seed_is_artifacts_ok"] = last in ok_seeds
            rec["last_written_seed_types"] = by.get(last)
        # accepted complete episodes under frozen job-level rule
        rec["accepted_complete_episodes_job_level"] = N_EPISODES if rec["classify"] == "complete" else 0
        rec["written_not_job_accepted"] = rec["written_seed_file_groups"] if rec["classify"] != "complete" else 0


def verify_traces() -> dict:
    committed = DOC / "evidence" / "trace_hashes.json"
    out_copy = OUT / "trace_hashes.json"
    out_hash = sha256_file(out_copy) if out_copy.exists() else None
    committed_hash = sha256_file(committed) if committed.exists() else None
    frozen = load(out_copy) if out_copy.exists() else None
    scenes = {}
    all_ok = True
    for sc in ("C0", "slack3", "ratio20", "stress"):
        d = common.trace_dir(sc)
        disk = {p.name: sha256_file(p) for p in sorted(d.glob("*.json"))}
        expected = (frozen or {}).get(sc)
        seeds = []
        for name in disk:
            m = re.match(r".*_(\d+)\.json$", name) or re.match(r"(\d+)\.json$", name)
            # test_seed json names vary; parse from file
        # load test_seed from each non-stamp
        test_seeds = []
        for p in d.glob("*.json"):
            if p.name.lower().startswith("stamp") or p.name == "trace_hashes.json":
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                if "test_seed" in obj:
                    test_seeds.append(int(obj["test_seed"]))
            except Exception:
                pass
        match = disk == expected
        if not match:
            all_ok = False
        scenes[sc] = {
            "dir": str(d),
            "n_json": len(disk),
            "unique_test_seeds": sorted(set(test_seeds)),
            "unique_n": len(set(test_seeds)),
            "has_26001_26200": sorted(set(test_seeds)) == EXPECTED_SEEDS,
            "matches_frozen_map": match,
            "stamp_sha256": disk.get("stamp.json") or disk.get("STAMP.json"),
        }
        if expected is not None and not match:
            only_disk = sorted(set(disk) - set(expected))
            only_exp = sorted(set(expected) - set(disk))
            changed = sorted(k for k in set(disk) & set(expected) if disk[k] != expected[k])
            scenes[sc]["diff"] = {"only_disk_n": len(only_disk), "only_expected_n": len(only_exp), "changed_n": len(changed), "changed_sample": changed[:10]}
    return {
        "out_trace_hashes_sha256": out_hash,
        "committed_trace_hashes_sha256": committed_hash,
        "out_equals_committed_file": out_hash == committed_hash,
        "expected_inventory_sha256": "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab",
        "matches_1dd2453_record": out_hash == "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab" and committed_hash == "5a8484fefd44082e9f1cfc2659ee88ecc4cbda0e73bf0788c86ca5ce4c745dab",
        "all_scenes_match_frozen_map": all_ok,
        "scenes": scenes,
    }


def verify_code() -> dict:
    manifest = load(DOC / "FREEZE_MANIFEST.json")
    expected = manifest["code"]
    mismatches = []
    current = {}
    for rel, exp in expected.items():
        p = DOC / rel if not rel.startswith("tools/") and not rel.startswith("onpolicy/") else REPO / rel
        if rel in {
            "common.py", "stats.py", "test_stats_synthetic.py", "generate_traces.py",
            "independent_recompute.py", "run_eval_32.py", "run_t164u.py", "PROTOCOL.md",
            "SCAN_REPORT.md", "BUDGET.md", "seed_inventory.py", "test_preflight_negative.py",
        }:
            p = DOC / rel
        else:
            p = REPO / rel
        if not p.exists():
            mismatches.append({"rel": rel, "error": "missing", "expected": exp})
            continue
        got = sha256_file(p)
        current[rel] = got
        if got != exp:
            mismatches.append({"rel": rel, "expected": exp, "got": got})
    return {"current": current, "mismatches": mismatches, "ok": not mismatches}


def official_models() -> dict:
    rows = {}
    mismatches = []
    for seed in (1, 2, 3, 4):
        src = common.a_checkpoint(seed)
        disk = common.sha256_tree_pt(src)
        rows[f"A_s{seed}"] = {"n": len(disk), "dir": str(src)}
        # compare to dest copies when present
    # also compare freeze MODEL if present
    verify_path = DOC / "evidence" / "MODEL_HASH_VERIFY.json"
    rec = {"per_seed_n": {k: v["n"] for k, v in rows.items()}, "verify_file": None, "mismatches": []}
    if verify_path.exists():
        frozen = load(verify_path)
        rec["verify_file_sha256"] = sha256_file(verify_path)
        rec["verify_file"] = str(verify_path)
        # structure unknown; record whether current A hashes still match dest+official already in job audit
    rec["A_counts"] = rows
    return rec


def copy_small() -> list[str]:
    copied = []
    logs = OUT / "logs"
    for p in [
        OUT / "driver.lock",
        OUT / "eval_status.json",
        OUT / "t168u_eval_launch.json",
        OUT / "preflight.json",
        OUT / "trace_hashes.json",
    ]:
        if p.exists():
            shutil.copy2(p, COPIES / p.name)
            copied.append(p.name)
    for p in logs.glob("*_FAIL.json"):
        shutil.copy2(p, COPIES / p.name)
        copied.append(p.name)
    for p in logs.glob("A_*.err"):
        shutil.copy2(p, COPIES / p.name)
        copied.append(p.name)
    # last 30 lines of each job log
    tails = {}
    for p in sorted(logs.glob("A_*.log")):
        text = p.read_text(encoding="utf-8", errors="replace").splitlines()
        tails[p.name] = {"n_lines": len(text), "mtime_asia_shanghai": datetime.fromtimestamp(p.stat().st_mtime, SH).strftime("%Y-%m-%d %H:%M:%S"), "bytes": p.stat().st_size, "tail30": text[-30:]}
    (COPIES / "job_log_tails30.json").write_text(json.dumps(tails, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    copied.append("job_log_tails30.json")
    term = Path(r"C:\Users\Administrator\terminals\960556.txt")
    if term.exists():
        shutil.copy2(term, COPIES / "driver_terminal_960556.txt")
        copied.append("driver_terminal_960556.txt")
    return copied


def main() -> int:
    COPIES.mkdir(parents=True, exist_ok=True)
    copied = copy_small()
    planned = list(common.jobs())
    raw_jobs = [audit_job(arm, seed, sc) for arm, seed, sc in planned]

    # required types = intersection of types present for every seed of every complete job
    complete_type_sets = []
    for rec in raw_jobs:
        if rec["classify"] != "complete":
            continue
        by = rec["_by_seed_types"]
        if len(by) != N_EPISODES:
            continue
        inter = None
        for types in by.values():
            s = set(types)
            inter = s if inter is None else inter & s
        if inter is not None:
            complete_type_sets.append(inter)
    required = set.intersection(*complete_type_sets) if complete_type_sets else set()
    apply_type_baseline(raw_jobs, required)

    # exo consistency on complete jobs: summary exo_trail vs exo_hashes trail
    for rec in raw_jobs:
        if rec["classify"] != "complete":
            continue
        ev = OUT / "eval" / rec["name"] / "evaluation"
        summary = load(ev / "summary.json")
        mismatches = []
        missing = []
        for e in summary.get("episodes", []):
            ts = int(e["test_seed"])
            p = ev / f"exo_hashes_seed{ts}.json"
            if not p.exists():
                missing.append(ts)
                continue
            trail = load(p).get("trail_sha256")
            if trail != e.get("exo_trail_sha256"):
                mismatches.append({"test_seed": ts, "summary": e.get("exo_trail_sha256"), "exo_hashes": trail})
        rec["exo_trail_vs_exo_hashes_mismatches"] = mismatches
        rec["exo_hashes_missing_for_summary"] = missing
        rec["exo_consistency_ok"] = not mismatches and not missing

    by_state = defaultdict(list)
    for rec in raw_jobs:
        by_state[rec["classify"]].append(rec["name"])

    accepted = sum(r["accepted_complete_episodes_job_level"] for r in raw_jobs)
    written_groups = sum(r["written_seed_file_groups"] for r in raw_jobs)
    written_ok = sum(r["per_seed_artifacts_ok_n"] for r in raw_jobs)
    written_bad = sum(r["per_seed_incomplete_or_invalid_n"] for r in raw_jobs)
    written_not_accepted = sum(r["written_not_job_accepted"] for r in raw_jobs)

    # compact job table (drop huge type maps already processed)
    jobs_compact = []
    for r in raw_jobs:
        jobs_compact.append({k: v for k, v in r.items() if k not in {"dest_model_sha256", "seed_type_counts"}})
        # keep dest_model_n and match flags

    # re-add model match flags already there; strip full sha maps to sidecar
    model_maps = {}
    for r in raw_jobs:
        if "dest_model_sha256" in r:
            model_maps[r["name"]] = r["dest_model_sha256"]

    report = {
        "audit_time_asia_shanghai": now_sh(),
        "timezone": "Asia/Shanghai (UTC+8)",
        "out": str(OUT),
        "repo": str(REPO),
        "branch_expected": "exp/p16-a-n200-26001-20261120",
        "frozen_commits": {
            "d25a5bd": "d25a5bd7f70185d08edc373e4147180ea3d74bd3",
            "fe4c2ce": "fe4c2ce7777aa9a14bcd17769417aa879cce01bb",
            "trace_inventory_1dd2453": "1dd2453076af367859ba978284131bf1637c54cd",
        },
        "snapshot_copies": copied,
        "classify_counts": {k: len(v) for k, v in by_state.items()},
        "classify_jobs": {k: v for k, v in by_state.items()},
        "progress": {
            "accepted_complete_episodes_job_level": accepted,
            "accepted_complete_jobs": len(by_state.get("complete", [])),
            "written_seed_file_groups_all_jobs": written_groups,
            "written_seed_groups_with_required_artifacts_ok": written_ok,
            "written_seed_groups_incomplete_or_invalid": written_bad,
            "written_groups_not_job_accepted": written_not_accepted,
            "planned_jobs": common.N_JOBS,
            "planned_episodes": common.N_EPISODE_RECORDS,
            "note": "1128-style raw written counts are not accepted official episodes. Official job-level accept requires summary.json with unique seeds 26001-26200. Partial/failed jobs have no summary.json or workflows.jsonl (those files are written only after all 200 episodes).",
        },
        "required_per_seed_types_from_complete_jobs_intersection": sorted(required),
        "traces": verify_traces(),
        "code_hashes": verify_code(),
        "official_models_brief": official_models(),
        "jobs": jobs_compact,
    }
    (SNAP / "INTERRUPT_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SNAP / "DEST_MODEL_SHA256.json").write_text(json.dumps(model_maps, indent=2) + "\n", encoding="utf-8")

    # hash inventory of snapshot + key OUT metadata + all eval metadata files (not every jsonl body list beyond hashes of per-seed? that's large but useful)
    inv = {"audit_time_asia_shanghai": now_sh(), "files": []}
    for p in [
        OUT / "driver.lock", OUT / "eval_status.json", OUT / "t168u_eval_launch.json",
        OUT / "preflight.json", OUT / "preflight_models.json", OUT / "trace_hashes.json",
    ]:
        if p.exists():
            inv["files"].append({"rel": str(p.relative_to(OUT)), **file_meta(p)})
    for p in sorted((OUT / "logs").iterdir()):
        if p.is_file():
            inv["files"].append({"rel": str(p.relative_to(OUT)), **file_meta(p)})
    # eval metadata only (complete.json, manifest, summary, effective_config, provenance under evidence)
    for p in (OUT / "eval").rglob("*"):
        if not p.is_file():
            continue
        if p.suffix in {".pt"}:
            inv["files"].append({"rel": str(p.relative_to(OUT)), "bytes": p.stat().st_size, "mtime_asia_shanghai": datetime.fromtimestamp(p.stat().st_mtime, SH).strftime("%Y-%m-%d %H:%M:%S"), "sha256": sha256_file(p)})
            continue
        name = p.name
        if name in {"complete.json", "manifest.json", "summary.json", "effective_config.json", "baseline_manifest.json", "provenance.json"} or name.endswith(".gz"):
            inv["files"].append({"rel": str(p.relative_to(OUT)), **file_meta(p)})
    (SNAP / "HASH_INVENTORY_METADATA.json").write_text(json.dumps(inv, indent=2) + "\n", encoding="utf-8")

    print("AUDIT_TIME", now_sh())
    print("CLASSIFY", dict(by_state))
    print("ACCEPTED_JOB_LEVEL_EPISODES", accepted, "of", common.N_EPISODE_RECORDS)
    print("WRITTEN_SEED_GROUPS", written_groups, "OK", written_ok, "BAD", written_bad, "NOT_ACCEPTED", written_not_accepted)
    print("REQUIRED_TYPES", sorted(required))
    print("TRACES_OK", report["traces"]["matches_1dd2453_record"], "SCENES", report["traces"]["all_scenes_match_frozen_map"])
    print("CODE_OK", report["code_hashes"]["ok"], "MISMATCHES", report["code_hashes"]["mismatches"])
    print("COPIED", copied)
    print("WROTE", SNAP / "INTERRUPT_AUDIT.json")
    # compact per-job one-liners
    for r in raw_jobs:
        if r["classify"] == "absent":
            continue
        print(
            f"JOB {r['name']} classify={r['classify']} written={r['written_seed_file_groups']} "
            f"ok={r['per_seed_artifacts_ok_n']} bad={r['per_seed_incomplete_or_invalid_n']} "
            f"last={r.get('last_written_seed')} last_ok={r.get('last_written_seed_is_artifacts_ok')} "
            f"models_match_official={r.get('dest_models_match_official_source')} "
            f"models_match_complete={r.get('dest_models_match_complete_json')} "
            f"summary_n={r.get('summary_n_episodes')} exo_ok={r.get('exo_consistency_ok')} "
            f"zero_admitted={r.get('zero_admitted_n')} wf_eq={r.get('workflows_unique_equals_summary_seeds')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

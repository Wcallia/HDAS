# -*- coding: utf-8 -*-
"""Integrity and input-alignment check for t157u P14-on-22001 jobs.

Read-only on official P15 / EFT-rule evals_8k_22001. Writes a new report
under p15_p14_paired_20261116/. Does not overwrite old results, does not
touch 21001 or 23001, does not re-evaluate.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15 = DATA / "p15_eft_kl_20261113"
PAIR = DATA / "p15_p14_paired_20261116"
P14_EVAL = PAIR / "evals_p14_8k_22001"
P15_EVAL = P15 / "evals_8k_22001"
OUT = PAIR / "integrity"
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
SEEDS = (1, 2, 3, 4)
TEST_SEEDS = list(range(22001, 22021))


def digest_obj(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def wf_digest(path):
    by = {}
    p = Path(path)
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        ts = str(int(rec.get("test_seed") or 0))
        tasks = {
            str(tid): {
                "compute_workload": t.get("compute_workload"),
                "input_size": t.get("input_size"),
                "output_size": t.get("output_size"),
                "predecessors": t.get("predecessors"),
            }
            for tid, t in (rec.get("tasks") or {}).items()
        }
        payload = {
            "workflow_id": rec.get("workflow_id"),
            "create_time": rec.get("create_time"),
            "deadline_relative": rec.get("deadline_relative"),
            "deadline_absolute": rec.get("deadline_absolute"),
            "tasks": tasks,
            "edges": rec.get("edges"),
        }
        by.setdefault(ts, []).append(payload)
    out = {}
    for ts, rows in by.items():
        rows.sort(key=lambda r: (float(r.get("create_time") or 0), str(r.get("workflow_id"))))
        out[ts] = digest_obj(rows)
    return out


def load_arm(root, name):
    d = root / name
    ev = d / "evaluation"
    summ_p = ev / "summary.json"
    rec = {
        "name": name,
        "dir": str(d),
        "has_summary": summ_p.is_file(),
        "n_action_files": 0,
        "episode_seeds_from_files": [],
        "error": None,
        "episodes": [],
        "wf": None,
        "exo": {},
    }
    if ev.is_dir():
        files = sorted(ev.glob("actions_seed*.jsonl"))
        rec["n_action_files"] = len(files)
        seeds = []
        for p in files:
            try:
                seeds.append(int(p.name.replace("actions_seed", "").replace(".jsonl", "")))
            except ValueError:
                pass
        rec["episode_seeds_from_files"] = seeds
    if not summ_p.is_file():
        rec["error"] = "missing_summary"
        return rec
    s = json.loads(summ_p.read_text(encoding="utf-8"))
    rec["episodes"] = list(s.get("episodes") or [])
    rec["exo"] = {
        str(int(e.get("test_seed"))): e.get("exo_trail_sha256")
        for e in rec["episodes"] if e.get("test_seed") is not None
    }
    rec["wf"] = wf_digest(ev / "workflows.jsonl")
    rec["WSR"] = s.get("WSR")
    rec["AMS"] = s.get("AMS")
    rec["CDC"] = s.get("CDC")
    return rec


def episode_audit(rec):
    eps = rec["episodes"]
    seeds = [int(e.get("test_seed")) for e in eps if e.get("test_seed") is not None]
    want = set(TEST_SEEDS)
    got = set(seeds)
    return {
        "n_episodes": len(eps),
        "n_unique_test_seeds": len(got),
        "n_duplicate_test_seeds": len(seeds) - len(got),
        "missing_test_seeds": sorted(want - got),
        "extra_test_seeds": sorted(got - want),
        "n_action_files": rec["n_action_files"],
        "action_file_dups": len(rec["episode_seeds_from_files"]) - len(set(rec["episode_seeds_from_files"])),
        "action_file_set_ok": set(rec["episode_seeds_from_files"]) == want and len(rec["episode_seeds_from_files"]) == 20,
        "complete_20": (len(eps) == 20 and got == want and (len(seeds) - len(got) == 0)),
    }


def compare_maps(a, b, label):
    if a is None or b is None:
        return {"ok": False, "reason": "missing_%s" % label, "n_mismatch": None}
    keys = sorted(set(a) | set(b))
    mism = []
    for k in keys:
        if a.get(k) != b.get(k):
            mism.append(k)
            if len(mism) >= 20:
                break
    return {
        "ok": (keys == [str(s) for s in TEST_SEEDS] and len(mism) == 0),
        "n_keys_a": len(a),
        "n_keys_b": len(b),
        "n_mismatch": len(mism) if keys else 0,
        "mismatch_test_seeds_head": mism,
        "missing_keys": sorted(set(str(s) for s in TEST_SEEDS) - set(keys)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    audits = {}
    alignments = []
    all_ok = True
    for s in SEEDS:
        for sc in SCENARIOS:
            name = "p14_s%d_%s" % (s, sc)
            rec = load_arm(P14_EVAL, name)
            aud = episode_audit(rec)
            audits[name] = {"audit": aud, "error": rec["error"], "has_summary": rec["has_summary"]}
            job_ok = rec["has_summary"] and aud["complete_20"] and aud["action_file_set_ok"]
            if not job_ok:
                all_ok = False
            refs = {
                "heft": load_arm(P15_EVAL, "heft_%s" % sc),
                "p15_s1": load_arm(P15_EVAL, "p15_s1_%s" % sc),
                "p15_s2": load_arm(P15_EVAL, "p15_s2_%s" % sc),
                "p15_s3": load_arm(P15_EVAL, "p15_s3_%s" % sc),
                "p15_s4": load_arm(P15_EVAL, "p15_s4_%s" % sc),
            }
            row = {"job": name, "episode_ok": job_ok, "wf": {}, "exo": {}}
            for rk, rr in refs.items():
                wf_c = compare_maps(rec["wf"], rr["wf"], "wf")
                exo_c = compare_maps(rec["exo"], rr["exo"], "exo")
                row["wf"][rk] = wf_c
                row["exo"][rk] = exo_c
                if not wf_c["ok"] or not exo_c["ok"]:
                    all_ok = False
                    job_ok = False
            row["aligned"] = all(row["wf"][rk]["ok"] and row["exo"][rk]["ok"] for rk in refs)
            alignments.append(row)
            jobs.append({"job": name, "complete_20": aud["complete_20"], "aligned": row["aligned"]})

    report = {
        "n_jobs": 16,
        "n_present": sum(1 for v in audits.values() if v["has_summary"]),
        "all_ok": all_ok,
        "audits": audits,
        "alignments": alignments,
        "jobs": jobs,
        "zone": "Asia/Shanghai",
    }
    (OUT / "integrity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# t157u P14-on-22001 完整性与输入对齐",
        "",
        "- 作业数：16；已有 summary：%d；全部通过：%s" % (report["n_present"], all_ok),
        "",
        "| 作业 | 20 唯一回合 | 与 heft/P15 wf+exo 对齐 |",
        "|------|-------------|-------------------------|",
    ]
    for j in jobs:
        lines.append("| %s | %s | %s |" % (j["job"], j["complete_20"], j["aligned"]))
    (OUT / "INTEGRITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("integrity all_ok=%s present=%d/16" % (all_ok, report["n_present"]))
    return 0 if all_ok and report["n_present"] == 16 else 1


if __name__ == "__main__":
    sys.exit(main())

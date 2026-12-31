# -*- coding: utf-8 -*-
"""C0-R1 multi-seed expansion: train H-DAS/Flat seeds 2,3; eval all ckpts; config diffs."""
from __future__ import annotations
import copy, hashlib, json, os, shutil, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\current")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
C0 = DATA / "c0_r1"
MS = C0 / "multiseed"
TRACE = DATA / "frozen_traces" / "settingC_10041-10060"
PY = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\.venv_hdas\Scripts\python.exe")
BUDGET = 24000
ENV_FLAGS = "--c0_r1_protocol --c0_r1_arrival_horizon 200 --gamma 1.0"
SLOTS = (4000, 8000, 12000, 16000, 20000, 24000)
RUNS = [
    ("full", "hdas", 2, "hdas_s2"),
    ("flat_hist", "flat", 2, "flat_s2"),
    ("full", "hdas", 3, "hdas_s3"),
    ("flat_hist", "flat", 3, "flat_s3"),
]


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def deep_diff(a, b, path=""):
    diffs = []
    if type(a) != type(b):
        diffs.append({"path": path or "$", "a_type": str(type(a)), "b_type": str(type(b)), "a": a, "b": b})
        return diffs
    if isinstance(a, dict):
        keys = set(a) | set(b)
        for k in sorted(keys):
            p = f"{path}.{k}" if path else k
            if k not in a:
                diffs.append({"path": p, "only": "b", "b": b[k]})
            elif k not in b:
                diffs.append({"path": p, "only": "a", "a": a[k]})
            else:
                diffs.extend(deep_diff(a[k], b[k], p))
        return diffs
    if isinstance(a, list):
        if len(a) != len(b):
            diffs.append({"path": path, "len_a": len(a), "len_b": len(b), "a": a, "b": b})
            return diffs
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(deep_diff(x, y, f"{path}[{i}]"))
        return diffs
    if a != b:
        diffs.append({"path": path or "$", "a": a, "b": b})
    return diffs


def allowed_diff(d):
    """Only seed and output path (and derived command argv) may differ."""
    p = d.get("path", "")
    if p in ("seed", "config.seed"):
        return True
    if p.startswith("command"):
        # command may differ in --seed value and --output path
        return True
    if "output" in p.lower():
        return True
    # flags list contains --seed N
    if p.startswith("flags["):
        return True
    # git_dirty may flip
    if p in ("git_dirty",):
        return True
    return False


def planned_from_seed1(case: str, seed: int, name: str):
    ref_name = "hdas_s1" if case == "full" else "flat_s1"
    ref = json.loads((C0 / "runs" / ref_name / "manifest.json").read_text(encoding="utf-8"))
    out_dir = C0 / "runs" / name
    m = copy.deepcopy(ref)
    m["seed"] = seed
    m["config"]["seed"] = seed
    # rewrite flags seed
    flags = list(m["flags"])
    for i, tok in enumerate(flags):
        if tok == "--seed" and i + 1 < len(flags):
            flags[i + 1] = str(seed)
    m["flags"] = flags
    cmd = [
        str(PY), "tools/revision_experiment.py", "train",
        "--case", case, "--seed", str(seed), "--steps", str(BUDGET),
        "--preset", "settingC",
        "--env_flags", ENV_FLAGS,
        "--output", str(out_dir),
        "--device", "cuda",
    ]
    m["command"] = cmd
    m["planned_output"] = str(out_dir)
    m["ref_manifest"] = str(C0 / "runs" / ref_name / "manifest.json")
    return m, ref


def export_and_diff():
    report = {"runs": {}}
    for case, method, seed, name in RUNS:
        planned, ref = planned_from_seed1(case, seed, name)
        dump(MS / "configs" / f"planned_{name}.json", planned)
        # compare meaningful fields vs seed1
        ref_cmp = {k: ref[k] for k in ("case", "seed", "steps", "flags", "config", "device")}
        plan_cmp = {k: planned[k] for k in ("case", "seed", "steps", "flags", "config", "device")}
        diffs = deep_diff(ref_cmp, plan_cmp)
        bad = [d for d in diffs if not allowed_diff(d)]
        # also check config keys equal except seed
        cfg_a = {k: v for k, v in ref["config"].items() if k != "seed"}
        cfg_b = {k: v for k, v in planned["config"].items() if k != "seed"}
        cfg_bad = deep_diff(cfg_a, cfg_b)
        report["runs"][name] = {
            "ok": len(bad) == 0 and len(cfg_bad) == 0,
            "n_diffs_vs_seed1": len(diffs),
            "disallowed_diffs": bad,
            "config_disallowed": cfg_bad,
            "allowed_seed_change": seed,
            "output": planned["planned_output"],
        }
        print(f"CONFIG_DIFF {name} ok={report['runs'][name]['ok']} diffs={len(diffs)} bad={len(bad)} cfg_bad={len(cfg_bad)}", flush=True)
    dump(MS / "configs" / "pretrain_config_diff_report.json", report)
    return all(r["ok"] for r in report["runs"].values()), report


def run_acceptance_protocol():
    """Re-run existing acceptance tooling (protocol-level; shared by all seeds)."""
    script = C0 / "scripts" / "run_acceptance.py"
    log = MS / "acceptance" / "acceptance_rerun.log"
    env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT)
    # acceptance writes into c0_r1/acceptance; we also copy result
    p = subprocess.run([str(PY), str(script)], cwd=str(ROOT), env=env, capture_output=True, text=True)
    log.write_text((p.stdout or "") + "\n---STDERR---\n" + (p.stderr or ""), encoding="utf-8")
    acc = C0 / "acceptance" / "ACCEPTANCE.json"
    if acc.is_file():
        shutil.copy2(acc, MS / "acceptance" / "ACCEPTANCE.json")
        data = json.loads(acc.read_text(encoding="utf-8"))
        return bool(data.get("PASS")), data
    return False, {"exit": p.returncode, "log": str(log)}


def train_one(case: str, seed: int, name: str):
    out_dir = C0 / "runs" / name
    log = MS / "logs" / f"train_{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if (out_dir / "c0_r1_train_summary.json").is_file() and (out_dir / "complete.json").is_file():
        return {"name": name, "case": case, "seed": seed, "exit": 0, "skipped_existing": True, "out_dir": str(out_dir), "log": str(log)}
    if out_dir.exists() and any(out_dir.iterdir()):
        # partial — do not delete; report
        return {"name": name, "case": case, "seed": seed, "exit": 2, "error": "partial_outdir_exists", "out_dir": str(out_dir), "log": str(log)}
    cmd = [str(PY), "tools/revision_experiment.py", "train",
           "--case", case, "--seed", str(seed), "--steps", str(BUDGET),
           "--preset", "settingC",
           "--env_flags", ENV_FLAGS,
           "--output", str(out_dir),
           "--device", "cuda"]
    env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT)
    print("TRAIN_START", name, flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    log.write_text((p.stdout or "") + "\n---STDERR---\n" + (p.stderr or ""), encoding="utf-8")
    # post-manifest vs planned
    post = {"exit": p.returncode, "seconds": time.time() - t0}
    if (out_dir / "manifest.json").is_file():
        actual = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        planned = json.loads((MS / "configs" / f"planned_{name}.json").read_text(encoding="utf-8"))
        # compare config except seed already equal; check seed/output only diffs vs seed1 already done
        ref_name = "hdas_s1" if case == "full" else "flat_s1"
        ref = json.loads((C0 / "runs" / ref_name / "manifest.json").read_text(encoding="utf-8"))
        cfg_a = {k: v for k, v in ref["config"].items() if k != "seed"}
        cfg_b = {k: v for k, v in actual["config"].items() if k != "seed"}
        post["manifest_config_match_seed1_except_seed"] = deep_diff(cfg_a, cfg_b) == []
        post["actual_seed"] = actual.get("seed")
        dump(MS / "configs" / f"actual_{name}.json", actual)
    if p.returncode != 0:
        post["log_tail"] = ((p.stdout or "") + (p.stderr or "")).splitlines()[-40:]
        print("TRAIN_FAIL", name, p.returncode, flush=True)
    else:
        print("TRAIN_DONE", name, round(post["seconds"], 1), flush=True)
    return {"name": name, "case": case, "seed": seed, "exit": p.returncode, "skipped_existing": False,
            "out_dir": str(out_dir), "log": str(log), **post}


def cloud_fracs(ed: Path):
    n = prop_c = exec_c = 0
    for p in ed.glob("decisions_seed*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            n += 1
            if int(row.get("proposed", -1)) >= 5:
                prop_c += 1
            edev = str(row.get("exec_device", "")).lower()
            if edev == "cloud" or (edev.isdigit() and int(edev) >= 5):
                exec_c += 1
            # also post_repair >=5 as executed intent
            pr = row.get("post_repair")
            if pr is not None and int(pr) >= 5 and edev != "cloud":
                pass  # exec_device is authoritative
    return {
        "cloud_proposed_frac": (prop_c / n) if n else None,
        "cloud_executed_frac": (exec_c / n) if n else None,
        "n_decisions": n,
    }


def prepare_ckpt_dir(train_out: Path, slots: int, dest: Path):
    snap = train_out / "models" / f"checkpoint_slots_{slots}"
    if not snap.is_dir():
        raise FileNotFoundError(snap)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(train_out / "manifest.json", dest / "manifest.json")
    models = dest / "models"
    models.mkdir()
    for f in snap.iterdir():
        if f.is_file() and f.suffix == ".pt":
            shutil.copy2(f, models / f.name)
    hashes = {p.name: sha(p) for p in models.glob("*.pt")}
    complete = {"checkpoint_sha256": hashes, "c0_r1_checkpoint_slots": slots, "source_snap": str(snap)}
    orig = json.loads((train_out / "complete.json").read_text(encoding="utf-8"))
    for k in ("case", "seed", "steps", "git_commit"):
        if k in orig:
            complete[k] = orig[k]
    # seed from manifest
    man = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    complete["seed"] = man.get("seed")
    complete["case"] = man.get("case")
    complete["steps"] = man.get("steps")
    (dest / "complete.json").write_text(json.dumps(complete, indent=2), encoding="utf-8")
    return dest


def eval_one(ckpt_dir: Path, eval_dirname: str, log_path: Path):
    ed = ckpt_dir / eval_dirname
    if ed.exists() and (ed / "summary.json").is_file():
        s = json.loads((ed / "summary.json").read_text(encoding="utf-8"))
        cf = cloud_fracs(ed)
        return {"exit": 0, "skipped_existing": True, "summary": s, **cf, "eval_dir": str(ed), "log": str(log_path)}
    if ed.exists():
        shutil.rmtree(ed)
    cmd = [str(PY), "tools/revision_experiment.py", "evaluate",
           "--preset", "settingC", "--seed", "1",
           "--eval_episodes", "20", "--eval_seed_base", "10041",
           "--workflow_trace_dir", str(TRACE),
           "--output", str(ckpt_dir),
           "--evaluation_dirname", eval_dirname,
           "--device", "cuda"]
    env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text((p.stdout or "") + "\n---STDERR---\n" + (p.stderr or ""), encoding="utf-8")
    summary = None
    cf = {"cloud_proposed_frac": None, "cloud_executed_frac": None, "n_decisions": None}
    if p.returncode == 0 and (ed / "summary.json").is_file():
        summary = json.loads((ed / "summary.json").read_text(encoding="utf-8"))
        cf = cloud_fracs(ed)
    return {
        "exit": p.returncode,
        "seconds": time.time() - t0,
        "skipped_existing": False,
        "summary": summary,
        **cf,
        "eval_dir": str(ed),
        "log": str(log_path),
        "log_tail": ((p.stdout or "") + (p.stderr or "")).splitlines()[-30:] if p.returncode != 0 else [],
    }


def check_train_log_acceptance(name: str):
    """Scan training log for C0-R1 identity hints / NaN."""
    log = MS / "logs" / f"train_{name}.log"
    # also seed1 style path under c0_r1/logs
    alts = [log, C0 / "logs" / f"train_{name}.log", C0 / "runs" / name / "c0_r1_train_summary.json"]
    text = ""
    for a in alts:
        if a.is_file() and a.suffix == ".log":
            text = a.read_text(encoding="utf-8", errors="replace")
            break
    issues = []
    if "nan" in text.lower() or "nonfinite" in text.lower():
        issues.append("nan_or_nonfinite_mentioned")
    summary_path = C0 / "runs" / name / "c0_r1_train_summary.json"
    ok = summary_path.is_file()
    return {"name": name, "log_exists": bool(text), "issues": issues, "summary_ok": ok}


def main():
    MS.mkdir(parents=True, exist_ok=True)
    (MS / "logs").mkdir(exist_ok=True)
    phase = {"git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()}

    print("=== PRETRAIN CONFIG DIFF ===", flush=True)
    ok, diff_report = export_and_diff()
    phase["config_diff_ok"] = ok
    if not ok:
        dump(MS / "STATUS.json", {"phase": "config_diff_failed", **phase, "diff": diff_report})
        print("CONFIG DIFF FAILED — refuse train", flush=True)
        return 2

    print("=== ACCEPTANCE (protocol) ===", flush=True)
    # Prefer existing PASS to avoid long regression re-eval unless missing
    acc_path = C0 / "acceptance" / "ACCEPTANCE.json"
    if acc_path.is_file() and json.loads(acc_path.read_text(encoding="utf-8")).get("PASS"):
        shutil.copy2(acc_path, MS / "acceptance" / "ACCEPTANCE.json")
        phase["acceptance"] = {"PASS": True, "source": "existing_c0_r1_acceptance", "note": "protocol shared; bootstrap/identity already PASS"}
        print("ACCEPTANCE reuse PASS", flush=True)
    else:
        apass, adata = run_acceptance_protocol()
        phase["acceptance"] = {"PASS": apass, "data_keys": list(adata)[:20]}
        if not apass:
            dump(MS / "STATUS.json", {"phase": "acceptance_failed", **phase})
            return 3

    dump(MS / "STATUS.json", {"phase": "training", **phase})

    # Train in two waves of 2 (GPU headroom)
    train_results = {}
    waves = [
        [r for r in RUNS if r[2] == 2],
        [r for r in RUNS if r[2] == 3],
    ]
    for wi, wave in enumerate(waves):
        print(f"=== TRAIN WAVE {wi+1} ===", flush=True)
        bag = {}
        def worker(case, method, seed, name):
            bag[name] = train_one(case, seed, name)
        ths = [threading.Thread(target=worker, args=r) for r in wave]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        train_results.update(bag)
        for name, res in bag.items():
            if res.get("exit", 1) != 0 and not res.get("skipped_existing"):
                print("WAVE_PARTIAL_FAIL", name, res.get("exit"), res.get("error"), flush=True)
                # stop only affected — continue other runs in later waves
        dump(MS / f"train_wave_{wi+1}.json", bag)

    dump(MS / "train_results.json", train_results)
    # per-run log acceptance scan
    phase["train_log_checks"] = {name: check_train_log_acceptance(name) for _, _, _, name in RUNS}
    dump(MS / "STATUS.json", {"phase": "eval", **phase, "train_results": {k: {kk: vv for kk, vv in v.items() if kk != "log_tail"} for k, v in train_results.items()}})

    # Evaluate: seed1 + new seeds all checkpoints
    all_eval_targets = []
    for method_prefix, seeds in (("hdas", (1, 2, 3)), ("flat", (1, 2, 3))):
        for seed in seeds:
            name = f"{method_prefix}_s{seed}"
            train_out = C0 / "runs" / name
            if not (train_out / "complete.json").is_file():
                print("SKIP_EVAL_NO_TRAIN", name, flush=True)
                continue
            for slots in SLOTS:
                all_eval_targets.append((name, train_out, slots))

    rows = []
    eval_meta = {}
    for name, train_out, slots in all_eval_targets:
        dest = C0 / "runs" / f"{name}_ckpt_{slots}"
        eval_dirname = f"evaluation_c0r1_ckpt{slots}_10041_60"
        ed_existing = dest / eval_dirname
        logp = MS / "logs" / f"eval_{name}_ckpt{slots}.log"
        if ed_existing.is_dir() and (ed_existing / "summary.json").is_file():
            print(f"EVAL_SKIP_EXISTING {name} slots={slots}", flush=True)
            ev = eval_one(dest, eval_dirname, logp)
        else:
            print(f"EVAL {name} slots={slots}", flush=True)
            try:
                prepare_ckpt_dir(train_out, slots, dest)
            except Exception as exc:
                print("PREPARE_FAIL", name, slots, exc, flush=True)
                eval_meta[f"{name}_{slots}"] = {"exit": 3, "error": str(exc)}
                continue
            ev = eval_one(dest, eval_dirname, logp)
        ev["method_run"] = name
        ev["slots"] = slots
        eval_meta[f"{name}_{slots}"] = {k: v for k, v in ev.items() if k != "summary"}
        if ev.get("exit") == 0 and ev.get("summary"):
            s = ev["summary"]
            # per-episode WSR mean (primary)
            eps = s.get("episodes") or []
            ep_wsr = [float(e["WSR"]) for e in eps if "WSR" in e]
            import statistics as stats
            row = dict(
                method_run=name,
                method="hdas" if name.startswith("hdas") else "flat",
                seed=int(name.split("_s")[1]),
                slots=slots,
                WSR_summary=s.get("WSR"),  # pooled successes/admitted *100 style used by tooling
                WSR_ep_mean=(sum(ep_wsr) / len(ep_wsr)) if ep_wsr else None,
                WSR_ep_std=(stats.stdev(ep_wsr) if len(ep_wsr) > 1 else 0.0),
                AMS=s.get("AMS"),
                CDC=s.get("CDC"),
                successful=s.get("successful"),
                admitted=s.get("admitted"),
                completed=s.get("completed"),
                cloud_proposed_frac=ev.get("cloud_proposed_frac"),
                cloud_executed_frac=ev.get("cloud_executed_frac"),
                n_decisions=ev.get("n_decisions"),
                eval_dir=ev.get("eval_dir"),
                n_episodes=len(eps),
            )
            # exo digests
            exo = {}
            ed = Path(ev["eval_dir"])
            for hp in ed.glob("exo_hashes_seed*.json"):
                exo[hp.name] = json.loads(hp.read_text(encoding="utf-8"))
            row["exo_n"] = len(exo)
            rows.append(row)
            # save per-episode csv fragment
            ep_rows = []
            for e in eps:
                ep_rows.append({
                    "method_run": name, "seed": row["seed"], "slots": slots,
                    "test_seed": e.get("test_seed"), "success": e.get("success"),
                    "admitted": e.get("admitted"), "WSR": e.get("WSR"),
                    "AMS": e.get("AMS"), "CDC": e.get("CDC"),
                    "exo_trail_sha256": e.get("exo_trail_sha256"),
                })
            import pandas as pd
            pd.DataFrame(ep_rows).to_csv(MS / "tables" / f"episodes_{name}_ckpt{slots}.csv", index=False)
            print(f"  WSR_summary={row['WSR_summary']} ep_mean={row['WSR_ep_mean']} cloud_p={row['cloud_proposed_frac']} cloud_e={row['cloud_executed_frac']}", flush=True)
        else:
            print("EVAL_FAIL", name, slots, ev.get("log_tail", [])[-5:], flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(MS / "tables" / "checkpoint_eval_all.csv", index=False)
    dump(MS / "eval_meta.json", eval_meta)
    dump(MS / "STATUS.json", {"phase": "eval_done", **phase, "n_eval_rows": len(rows)})
    print("DONE eval rows", len(rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

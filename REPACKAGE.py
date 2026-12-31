# -*- coding: utf-8 -*-
"""Build updated 20261127 comprehensive core experiment package including ablation_20261127.

Reads 20261126 six-scene ZIP read-only (raw compressed copy for 117,755 retained members),
appends all verified ablation_20261127 docs, models, traces, and per-episode logs,
writes portable_index metadata, and verifies every member SHA-256 upon completion.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = ROOT.parents[3]
SOURCE = WORKSPACE / "outputs/hdas_core_experiments_20261126"
DEST = WORKSPACE / "outputs/hdas_core_experiments_20261127"
ARCHIVE = "HDAS_CORE_EXPERIMENTS_20261127.zip"

ABL_DOCS = ROOT / "docs/ablation_20261127"
ABL_DATA = ROOT.parents[1] / "data/revision_runs_20261024/ablation_20261127"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def event(stage, **fields):
    row = {"utc": time.time(), "pid": os.getpid(), "stage": stage, **fields}
    with (DEST / "packaging_events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def raw_copy(src, dst, info, end):
    assert not info.flag_bits & 9
    src.fp.seek(info.header_offset)
    header = src.fp.read(30)
    fields = struct.unpack("<4s5H3L2H", header)
    assert fields[0] == b"PK\x03\x04"
    assert fields[2] == info.flag_bits
    length = 30 + fields[-2] + fields[-1] + info.compress_size
    assert info.header_offset + length == end
    new = copy.copy(info)
    new.header_offset = dst.fp.tell()
    dst._writecheck(new)
    dst._didModify = True
    src.fp.seek(info.header_offset)
    remaining = length
    while remaining:
        b = src.fp.read(min(4 * 1024 * 1024, remaining))
        assert b
        dst.fp.write(b)
        remaining -= len(b)
    dst.filelist.append(new)
    dst.NameToInfo[new.filename] = new
    dst.start_dir = dst.fp.tell()


def collect_ablation_files() -> list[dict]:
    out = []
    # 1. docs/ablation_20261127
    for p in sorted(ABL_DOCS.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(ABL_DOCS).as_posix()
        out.append({
            "archive_path": f"repository/docs/ablation_20261127/{rel}",
            "source": str(p),
            "bytes": p.stat().st_size,
            "group": "ablation_20261127",
            "sha256": sha(p),
        })
    # 2. data/revision_runs_20261024/ablation_20261127
    for p in sorted(ABL_DATA.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(ABL_DATA).as_posix()
        out.append({
            "archive_path": f"project_data/ablation_20261127/{rel}",
            "source": str(p),
            "bytes": p.stat().st_size,
            "group": "ablation_20261127_raw",
            "sha256": sha(p),
        })
    return out


def write_guide(src, folder: Path, checks: dict, retained: list, ablation_files: list, provenance: dict):
    folder.mkdir()
    abl_res = load(ABL_DOCS / "results/RESULTS.json")
    assert abl_res["recompute_mismatches"] == 0

    text = """# H-DAS 综合核心实验包（含六场景主包 + 新代码组件消融，2026-11-27）

本版完整保留 2026-11-26 六场景核心包全部 117,755 个已校验实验证据，并正式并入 `ablation_20261127`（新代码框架下的受控组件消融实验：12 个 32k 训练检查点、100 个全新独立测试输入块 `34001–34100`、32 个评估目录共 3,200 回合与独立复算统计）。

## 场景、批次与结果入口

| 组别 / 批次 | 输入区间 | 核心性质与判定 | 报告链接 |
|---|---|---|---|
| 原始确认 (`original_t178u`) | 26001–26200 | 独立确认；原完整四场景总体 FAIL 保留（包内保留 `ratio20` 与 `stress` 补充呈现） | [T178U_FINAL_REPORT.md](repository/docs/p16_balanced/t164u_a_n200/T178U_FINAL_REPORT.md) |
| 规模探索 (`grid_20261121`) | 28001–28040 | 探索性（不与确认输入合并） | [REPORT.md](repository/docs/grid_20261121/REPORT.md) |
| 规模确认 (`grid_confirm_20261124`) | 32001–32200 | 固定模型 2×2 独立确认；四场景等权主判定 **PASS** | [REPORT.md](repository/docs/grid_confirm_20261124/REPORT.md) |
| **新代码组件消融 (`ablation_20261127`)** | **34001–34100** | **`n20_M4`/`n20_M8` 100 块单因素受控消融（`full` vs `no_gnn`/`no_temporal`/`no_grc`），复算 0 失配** | [REPORT.md](repository/docs/ablation_20261127/REPORT.md) |

## 新并入组件消融核心发现（2026-11-27）
- 完整版 `full`（`U_s1`–`U_s4`）在两格取得最低跨种子标准差（`0.46%`、`0.37%`）；
- 移除时序编码器（`no_temporal`）使完成工作流平均完工时间（AMS）显著延长 `+0.081 s`（$p = 1.69\\times 10^{-4}$）；
- 在强固定 EFT 先验（$\\lambda \\approx 6.98$）主导下，移除 GNN 与 GRC 未造成 WSR 显著下降；轻量版 `no_gnn` 在 `n20_M8` 上 WSR 反超完整版 `+0.813 pp`（96.71% vs 95.89%）。

## 校验方式
- `python VERIFY_PACKAGE.py HDAS_CORE_EXPERIMENTS_20261127.zip`
- 全包成员清单与逐文件 SHA-256 见 `MANIFEST.json`、`SHA256SUMS.txt` 与 `SOURCE_MAP.csv`。
"""
    (folder / "README.md").write_text(text, encoding="utf-8")

    # Preserve 72-row CORE_PER_ARM.csv unchanged
    (folder / "CORE_PER_ARM.csv").write_bytes(src.read("CORE_PER_ARM.csv"))

    # Add ABLATION_PER_ARM.csv (32 rows)
    with (folder / "ABLATION_PER_ARM.csv").open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "cell", "arm", "seed", "macro_WSR", "pooled_WSR", "AMS", "CDC", "admitted", "success", "mismatches"
        ])
        w.writeheader()
        w.writerows(abl_res["per_seed"])

    # Add ABLATION_PAIRED_DELTAS.csv (9 rows: 3 combined + 6 per-cell)
    with (folder / "ABLATION_PAIRED_DELTAS.csv").open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "cell", "ablated", "n", "wsr_mean_pp", "wsr_ci_lo", "wsr_ci_hi", "wsr_t",
            "wsr_p_one", "wsr_p_holm", "wins", "ties", "losses", "ams_mean_s", "ams_ci_lo", "ams_ci_hi"
        ])
        w.writeheader()
        for ent in abl_res["combined_deltas"] + abl_res["paired_deltas"]:
            wsr = ent["WSR"]
            ams = ent["AMS"]
            w.writerow({
                "cell": ent["cell"], "ablated": ent["ablated"], "n": wsr["n"],
                "wsr_mean_pp": wsr["mean"], "wsr_ci_lo": wsr["ci_lo"], "wsr_ci_hi": wsr["ci_hi"],
                "wsr_t": wsr["t"], "wsr_p_one": wsr["p_one_sided"], "wsr_p_holm": wsr["p_holm"],
                "wins": wsr["wins"], "ties": wsr["ties"], "losses": wsr["losses"],
                "ams_mean_s": ams["mean"], "ams_ci_lo": ams["ci_lo"], "ams_ci_hi": ams["ci_hi"],
            })

    all_payload = retained + ablation_files
    with (folder / "SOURCE_MAP.csv").open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["archive_path", "source", "bytes", "group"], extrasaction="ignore")
        w.writeheader()
        w.writerows(all_payload)

    (folder / "VERIFY_PACKAGE.py").write_bytes(src.read("VERIFY_PACKAGE.py"))
    dump(folder / "PACKAGE_INPUT_CHECKS.json", checks)
    dump(folder / "SCOPE_CHANGE.json", provenance)
    shutil.copy2(Path(__file__), folder / "REPACKAGE.py")


def main() -> int:
    start = time.monotonic()
    assert not DEST.exists(), f"Refusing to overwrite existing destination: {DEST}"
    DEST.mkdir(parents=True)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dump(DEST / "BUILD_STARTED.json", {"utc": time.time(), "pid": os.getpid(), "git": git})

    old_receipt = load(SOURCE / "PACKAGE_COMPLETE.json")
    old_zip = Path(old_receipt["archive"])
    before = old_zip.stat()
    event("verify_source_archive_sha256")
    assert before.st_size == old_receipt["archive_bytes"]
    assert sha(old_zip) == old_receipt["archive_sha256"], "Source 20261126 ZIP hash mismatch"

    event("collect_ablation_20261127_files")
    ablation_files = collect_ablation_files()
    abl_res = load(ABL_DOCS / "results/RESULTS.json")
    assert len(abl_res["per_seed"]) == 32 and abl_res["recompute_mismatches"] == 0

    output = DEST / ARCHIVE
    with zipfile.ZipFile(old_zip) as src:
        old = json.loads(src.read("MANIFEST.json"))
        retained = [r for r in old["files"] if r["group"] != "package_guide_v2"]
        checks = dict(old["experiment_checks"])
        checks["ablation_confirmation"] = {
            "complete": True,
            "cells": ["n20_M4", "n20_M8"],
            "arms": ["full", "no_gnn", "no_temporal", "no_grc"],
            "seeds": [1, 2, 3, 4],
            "episodes_per_job": 100,
            "total_eval_jobs": 32,
            "total_eval_episodes": 3200,
            "recompute_mismatches": 0,
            "report_sha256": sha(ABL_DOCS / "REPORT.md"),
            "results_json_sha256": sha(ABL_DOCS / "results/RESULTS.json"),
        }
        provenance = {
            "schema": "hdas_core_package_v3_ablation_merge",
            "utc": time.time(),
            "reason": "Merge verified ablation_20261127 component study into 20261127 core package while keeping 20261126 archive read-only",
            "source_archive": str(old_zip),
            "source_archive_sha256": old_receipt["archive_sha256"],
            "retained_original_members": len(retained),
            "added_ablation_members": len(ablation_files),
            "original_archive_preserved": True,
            "historical_results_unchanged": True,
        }

        guide = DEST / "portable_index"
        write_guide(src, guide, checks, retained, ablation_files, provenance)
        guide_records = [{
            "archive_path": p.name,
            "source": str(p),
            "bytes": p.stat().st_size,
            "group": "package_guide_v3",
            "sha256": sha(p),
        } for p in sorted(guide.iterdir())]

        records = retained + ablation_files + guide_records
        assert len({r["archive_path"] for r in records}) == len(records), "Duplicate archive paths detected"

        byname = {r["archive_path"]: r for r in retained}
        entries = sorted(src.infolist(), key=lambda i: i.header_offset)

        event("write_archive_start", retained=len(retained), ablation=len(ablation_files), guide=len(guide_records))
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as dst:
            done = 0
            for i, info in enumerate(entries):
                if info.filename not in byname:
                    continue
                assert info.file_size == byname[info.filename]["bytes"]
                end = entries[i + 1].header_offset if i + 1 < len(entries) else src.start_dir
                raw_copy(src, dst, info, end)
                done += 1
                if done % 20000 == 0:
                    event("raw_copy_progress", files_done=done, total=len(retained))

            for idx, r in enumerate(ablation_files + guide_records, 1):
                dst.write(r["source"], arcname=r["archive_path"])
                if idx % 5000 == 0:
                    event("ablation_compress_progress", files_done=idx, total=len(ablation_files) + len(guide_records))

            manifest = {
                "schema": "hdas_core_experiment_package/v3",
                "created_utc": time.time(),
                "packaging_code_commit": git,
                "packaging_script_sha256": sha(__file__),
                "experiment_checks": checks,
                "scope_change": provenance,
                "files": records,
                "payload_file_count": len(records),
                "payload_bytes": sum(r["bytes"] for r in records),
                "nonpayload_members": ["MANIFEST.json", "SHA256SUMS.txt"],
            }
            dst.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
            dst.writestr("SHA256SUMS.txt", "".join(r["sha256"] + "  " + r["archive_path"] + "\n" for r in records))

    dump(DEST / "MANIFEST.json", manifest)
    event("independent_full_member_verification")
    spec = importlib.util.spec_from_file_location("verify_pkg", guide / "VERIFY_PACKAGE.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verification = verifier.verify(output)
    assert verification["pass"]
    dump(DEST / "PACKAGE_VERIFICATION.json", verification)

    event("hash_final_archive")
    digest = sha(output)
    (DEST / (ARCHIVE + ".sha256")).write_text(digest + "  " + ARCHIVE + "\n", encoding="utf-8")
    after = old_zip.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)

    receipt = {
        "complete": True,
        "archive": str(output),
        "archive_sha256": digest,
        "archive_bytes": output.stat().st_size,
        "payload_files": len(records),
        "retained_original_members": len(retained),
        "added_ablation_members": len(ablation_files),
        "verification_pass": True,
        "experiment_checks": checks,
        "source_archive": str(old_zip),
        "source_archive_sha256": old_receipt["archive_sha256"],
        "source_archive_unchanged": True,
        "seconds": time.monotonic() - start,
        "utc": time.time(),
    }
    dump(DEST / "PACKAGE_COMPLETE.json", receipt)
    dump(HERE / "PACKAGE_COMPLETE.json", receipt)
    event("complete", archive=str(output), bytes=receipt["archive_bytes"], seconds=round(receipt["seconds"], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

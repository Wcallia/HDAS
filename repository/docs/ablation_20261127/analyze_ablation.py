# -*- coding: utf-8 -*-
"""Independent recomputation from workflows.jsonl and paired statistical analysis for ablation_20261127."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

TZ = timezone(timedelta(hours=8))


def recompute_arm(arm: str, seed: int, cell_id: str) -> tuple[list[dict], dict]:
    ev_dir = common.OUT / "eval" / f"{arm}_s{seed}_{cell_id}" / "evaluation"
    summ = common.load_json(ev_dir / "summary.json")
    summ_eps = {int(e["test_seed"]): e for e in summ["episodes"]}

    by_seed = {}
    with (ev_dir / "workflows.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ts = int(rec["test_seed"])
            b = by_seed.setdefault(ts, {"admitted": 0, "success": 0, "completed": 0, "ams": [], "cdc": []})
            b["admitted"] += 1
            if bool(rec.get("success")):
                b["success"] += 1
            if bool(rec.get("completed")):
                b["completed"] += 1
                if rec.get("makespan") is not None:
                    b["ams"].append(float(rec["makespan"]))
                if rec.get("cdc_kb") is not None:
                    b["cdc"].append(float(rec["cdc_kb"]))

    rows = []
    mismatches = 0
    for ts in range(common.TEST_START, common.TEST_START + common.TEST_N):
        b = by_seed[ts]
        s = summ_eps[ts]
        wsr = 100.0 * b["success"] / b["admitted"] if b["admitted"] else 0.0
        ams = float(np.mean(b["ams"])) if b["ams"] else None
        cdc = float(np.mean(b["cdc"])) if b["cdc"] else None
        if abs(wsr - float(s["WSR"])) > 1e-9 or b["admitted"] != int(s["admitted"]) or b["success"] != int(s["success"]):
            mismatches += 1
        rows.append({
            "cell": cell_id, "arm": arm, "seed": seed, "test_seed": ts,
            "admitted": b["admitted"], "success": b["success"], "completed": b["completed"],
            "WSR": wsr, "AMS": ams, "CDC": cdc,
        })

    all_ams = [x for ts in by_seed for x in by_seed[ts]["ams"]]
    all_cdc = [x for ts in by_seed for x in by_seed[ts]["cdc"]]
    adm_tot = sum(r["admitted"] for r in rows)
    suc_tot = sum(r["success"] for r in rows)
    agg = {
        "cell": cell_id, "arm": arm, "seed": seed,
        "macro_WSR": float(np.mean([r["WSR"] for r in rows])),
        "pooled_WSR": 100.0 * suc_tot / adm_tot if adm_tot else 0.0,
        "AMS": float(np.mean(all_ams)) if all_ams else None,
        "CDC": float(np.mean(all_cdc)) if all_cdc else None,
        "admitted": adm_tot, "success": suc_tot,
        "mismatches": mismatches,
    }
    return rows, agg


def paired_stats(a: list[float], b: list[float], higher_better: bool = True) -> dict:
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if x is not None and y is not None]
    d = np.asarray([x - y for x, y in pairs], dtype=float)
    n = int(d.size)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    lo, hi = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem if sem > 0 else 1e-12)
    t_stat = mean / sem if sem > 0 else (math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0))
    # One-sided p-value for H1: Full > Ablated (if higher_better) else Full < Ablated
    if sem > 0:
        p_one = float(stats.t.sf(t_stat, df=n - 1)) if higher_better else float(stats.t.cdf(t_stat, df=n - 1))
    else:
        p_one = 0.5 if abs(mean) < 1e-12 else (0.0 if (mean > 0) == higher_better else 1.0)
    wins = int(np.sum(d > 1e-9)) if higher_better else int(np.sum(d < -1e-9))
    ties = int(np.sum(np.abs(d) <= 1e-9))
    losses = int(np.sum(d < -1e-9)) if higher_better else int(np.sum(d > 1e-9))
    return {
        "n": n, "mean": mean, "sd": sd, "sem": sem,
        "ci_lo": float(lo), "ci_hi": float(hi),
        "t": float(t_stat), "df": n - 1, "p_one_sided": p_one,
        "wins": wins, "ties": ties, "losses": losses,
    }


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, orig in enumerate(idx):
        val = min(1.0, max(prev, (m - rank) * pvals[orig]))
        adj[orig] = val
        prev = val
    return adj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="n20_M4,n20_M8")
    args = ap.parse_args()
    cells = [x.strip() for x in args.cells.split(",") if x.strip()]

    all_rows = []
    per_seed_agg = []
    recompute_mismatches = 0

    for cell_id in cells:
        for arm in common.ALL_ARMS:
            for s in common.SEEDS:
                rows, agg = recompute_arm(arm, s, cell_id)
                recompute_mismatches += agg["mismatches"]
                all_rows.extend(rows)
                per_seed_agg.append(agg)

    assert recompute_mismatches == 0, f"Recompute mismatch count: {recompute_mismatches}"

    # Per-arm summary across 4 seeds
    by_cell_arm = {}
    for cell_id in cells:
        for arm in common.ALL_ARMS:
            sub = [r for r in per_seed_agg if r["cell"] == cell_id and r["arm"] == arm]
            by_cell_arm[(cell_id, arm)] = {
                "macro_WSR_mean": float(np.mean([r["macro_WSR"] for r in sub])),
                "macro_WSR_sd": float(np.std([r["macro_WSR"] for r in sub], ddof=1)),
                "pooled_WSR_mean": float(np.mean([r["pooled_WSR"] for r in sub])),
                "AMS_mean": float(np.mean([r["AMS"] for r in sub])),
                "CDC_mean": float(np.mean([r["CDC"] for r in sub])),
            }

    # Build per-episode seed_mean series per (cell, arm)
    ep_series = {}
    for cell_id in cells:
        for arm in common.ALL_ARMS:
            ep_series[(cell_id, arm)] = {}
            for ts in range(common.TEST_START, common.TEST_START + common.TEST_N):
                sub = [r for r in all_rows if r["cell"] == cell_id and r["arm"] == arm and r["test_seed"] == ts]
                ep_series[(cell_id, arm)][ts] = {
                    "WSR": float(np.mean([r["WSR"] for r in sub])),
                    "AMS": float(np.mean([r["AMS"] for r in sub if r["AMS"] is not None])),
                    "CDC": float(np.mean([r["CDC"] for r in sub if r["CDC"] is not None])),
                }

    # Paired comparisons: Full H-DAS minus Ablated (per cell & combined)
    deltas = []
    for cell_id in cells:
        p_wsr_list = []
        cell_entries = []
        for abl in ["no_gnn", "no_temporal", "no_grc"]:
            f_wsr = [ep_series[(cell_id, "full")][ts]["WSR"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
            a_wsr = [ep_series[(cell_id, abl)][ts]["WSR"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
            f_ams = [ep_series[(cell_id, "full")][ts]["AMS"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
            a_ams = [ep_series[(cell_id, abl)][ts]["AMS"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
            f_cdc = [ep_series[(cell_id, "full")][ts]["CDC"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
            a_cdc = [ep_series[(cell_id, abl)][ts]["CDC"] for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]

            st_wsr = paired_stats(f_wsr, a_wsr, higher_better=True)
            st_ams = paired_stats(f_ams, a_ams, higher_better=False)
            st_cdc = paired_stats(f_cdc, a_cdc, higher_better=False)
            p_wsr_list.append(st_wsr["p_one_sided"])
            cell_entries.append({"cell": cell_id, "ablated": abl, "WSR": st_wsr, "AMS": st_ams, "CDC": st_cdc})
        holm_p = holm_adjust(p_wsr_list)
        for ent, hp in zip(cell_entries, holm_p):
            ent["WSR"]["p_holm"] = hp
            deltas.append(ent)

    # Combined equal-weight across tested cells
    comb_entries = []
    comb_p = []
    for abl in ["no_gnn", "no_temporal", "no_grc"]:
        f_wsr = [float(np.mean([ep_series[(c, "full")][ts]["WSR"] for c in cells]))
                 for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
        a_wsr = [float(np.mean([ep_series[(c, abl)][ts]["WSR"] for c in cells]))
                 for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
        f_ams = [float(np.mean([ep_series[(c, "full")][ts]["AMS"] for c in cells]))
                 for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
        a_ams = [float(np.mean([ep_series[(c, abl)][ts]["AMS"] for c in cells]))
                 for ts in range(common.TEST_START, common.TEST_START + common.TEST_N)]
        st_wsr = paired_stats(f_wsr, a_wsr, higher_better=True)
        st_ams = paired_stats(f_ams, a_ams, higher_better=False)
        comb_p.append(st_wsr["p_one_sided"])
        comb_entries.append({"cell": "combined", "ablated": abl, "WSR": st_wsr, "AMS": st_ams})
    for ent, hp in zip(comb_entries, holm_adjust(comb_p)):
        ent["WSR"]["p_holm"] = hp

    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with (res_dir / "PER_EPISODE.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cell", "arm", "seed", "test_seed", "admitted", "success", "completed", "WSR", "AMS", "CDC"])
        for r in all_rows:
            w.writerow([r["cell"], r["arm"], r["seed"], r["test_seed"], r["admitted"], r["success"], r["completed"], r["WSR"], r["AMS"], r["CDC"]])

    summary_obj = {
        "created": datetime.now(TZ).isoformat(timespec="seconds"),
        "cells": cells,
        "test_seed_range": [common.TEST_START, common.TEST_START + common.TEST_N - 1],
        "recompute_mismatches": recompute_mismatches,
        "by_cell_arm": {f"{k[0]}__{k[1]}": v for k, v in by_cell_arm.items()},
        "per_seed": per_seed_agg,
        "paired_deltas": deltas,
        "combined_deltas": comb_entries,
    }
    common.dump_json(res_dir / "RESULTS.json", summary_obj)

    # Generate REPORT.md
    L = [
        "# 新代码框架组件消融实验报告 (ablation_20261127)",
        "",
        f"- **生成时间**：{summary_obj['created']}",
        f"- **测试输入块**：`{common.TEST_START}–{common.TEST_START + common.TEST_N - 1}`（{common.TEST_N} 个全新独立输入块，跨所有臂配对）",
        f"- **独立复算校验**：0 失配（`recompute_mismatches = 0`）",
        "",
        "## 1. 各消融臂汇总表现（4 种子等权均值）",
        "",
        "| 场景 | 实验臂 | macro WSR (%) | 4种子 SD | pooled WSR (%) | AMS (s) | CDC (KB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in cells:
        for arm in common.ALL_ARMS:
            v = by_cell_arm[(c, arm)]
            L.append(f"| {c} | **{arm}** | {v['macro_WSR_mean']:.2f} | {v['macro_WSR_sd']:.2f} | "
                     f"{v['pooled_WSR_mean']:.2f} | {v['AMS_mean']:.3f} | {v['CDC_mean']:.1f} |")
    L.extend([
        "",
        "## 2. 完整 H-DAS 相对各消融臂的配对差值（Full minus Ablated）",
        "",
        "> WSR 差值正数（>0）表示完整模型优于移除对应组件后的消融版本（即组件产生正向贡献）；AMS 差值负数（<0）表示完整模型完工时间更短。",
        "",
        "| 场景 | 被对比消融臂 | WSR 差值 (pp) | 95% CI (pp) | t ($df=99$) | 单侧 p | Holm p | W / T / L | AMS 差值 (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for ent in comb_entries + deltas:
        w = ent["WSR"]
        a = ent["AMS"]
        L.append(f"| {ent['cell']} | {ent['ablated']} | **{w['mean']:+.3f}** | "
                 f"[{w['ci_lo']:+.3f}, {w['ci_hi']:+.3f}] | {w['t']:.2f} | {w['p_one_sided']:.3e} | "
                 f"{w['p_holm']:.3e} | {w['wins']}/{w['ties']}/{w['losses']} | {a['mean']:+.3f} |")

    (HERE / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ANALYSIS_COMPLETE mismatches=0 report=" + str(HERE / "REPORT.md"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

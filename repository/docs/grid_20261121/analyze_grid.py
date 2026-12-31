# -*- coding: utf-8 -*-
"""Aggregate the exploratory grid round: training curves, WSR/AMS/CDC, deltas.

Pre-specified descriptive stability rule (declared before results were visible):
a training curve is called "flat at the budget end" only if
  |mean(last 20% of points) - mean(previous 20%)| <= 2.0 (pp for WSR proxy,
  relative units for losses) AND std(last 20%) <= 5.0 pp for the WSR proxy.
Otherwise the round is reported as NOT stable and stays exploratory.  This rule
is descriptive only; it does not gate the experiment and does not trigger
budget extension.

Outputs under docs/grid_20261121/results/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CELLS = {"n8_M4": (8, 4), "n20_M4": (20, 4), "n8_M8": (8, 8), "n20_M8": (20, 8)}
SEEDS = (1, 2, 3, 4)
BASELINES = ("heft", "cloud_greedy")
OUT = HERE / "results"
FIGS = OUT / "figs"
OUT.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
ANALYSIS_VERSION = "grid_analysis_v1"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary_of(arm: str, cell: str) -> dict | None:
    p = HERE / "eval" / f"{arm}_{cell}" / "evaluation/summary.json"
    return load(p) if p.is_file() else None


def episode_series(summary: dict, key: str):
    return [e.get(key) for e in summary["episodes"]]


def mean_sd(xs):
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None, None
    m = float(np.mean(xs))
    s = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
    return m, s


def paired_stats(a, b):
    """Paired differences a-b over input blocks; 95% t CI (df=n-1)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return dict(n=n, mean=mean, ci=None, sd=None)
    sd = float(d.std(ddof=1))
    sem = sd / math.sqrt(n)
    try:
        from scipy import stats
        lo, hi = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem if sem > 0 else 1e-12)
    except Exception:
        lo = hi = mean
    wins = int(np.sum(d > 0))
    ties = int(np.sum(np.isclose(d, 0.0)))
    loss = int(np.sum(d < 0))
    return dict(n=n, mean=mean, sd=sd, ci=[float(lo), float(hi)], wins=wins, ties=ties, losses=loss)


def parse_training(seed: int) -> dict:
    run = HERE / f"runs/U_s{seed}"
    rows = []
    p = run / "training.jsonl"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    steps = [int(r["steps"]) for r in rows]
    diag = {}
    for key in ("value_loss", "policy_loss", "dist_entropy", "approx_kl", "clip_fraction", "eft_kl"):
        diag[key] = [float(np.mean([a[key] for a in r["agents"]])) if r.get("agents") else None
                     for r in rows]
    # stdout trace: team_R proxy at 200-slot boundaries
    team = []
    out_log = HERE / f"logs/U_s{seed}.out.log"
    if out_log.is_file():
        pending = None
        for line in out_log.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("[C0-R1] slots="):
                parts = dict(p.split("=", 1) for p in s.split() if "=" in p)
                pending = int(parts.get("slots", "0").split("/")[0])
            elif s.startswith("world.time=") and pending is not None:
                parts = dict(p.split("=", 1) for p in s.split() if "=" in p)
                raw = parts.get("team_R", "None")
                try:
                    val = float(raw)
                except ValueError:
                    val = None
                team.append({"slots": pending, "world_time": int(parts["world.time"]),
                             "n_workflows": parts.get("N"), "team_R": val,
                             "ep_done": parts.get("ep_done") == "True"})
                pending = None
    mix = run / "grid_mix.jsonl"
    labels = [json.loads(l) for l in mix.read_text(encoding="utf-8").splitlines()] if mix.is_file() else []
    complete = load(run / "complete.json") if (run / "complete.json").is_file() else None
    per_cell_counts = {c: sum(1 for r in labels if r.get("label") == c) for c in CELLS}
    return {"seed": seed, "updates": len(rows), "steps": steps, "diag": diag,
            "team_trace": team, "mix_rows": len(labels), "mix_counts": per_cell_counts,
            "complete": complete}


def stability(series):
    vals = [v for v in series if v is not None]
    if len(vals) < 10:
        return {"stable": None, "reason": "fewer than 10 points",
                "shift": None, "last_sd": None, "last_mean": None, "prev_mean": None}
    k = max(2, len(vals) // 5)
    last, prev = np.asarray(vals[-k:], dtype=float), np.asarray(vals[-2 * k:-k], dtype=float)
    shift = float(last.mean() - prev.mean())
    spread = float(last.std(ddof=1)) if len(last) > 1 else 0.0
    return {"stable": abs(shift) <= 2.0 and spread <= 5.0,
            "window": k, "last_mean": float(last.mean()), "prev_mean": float(prev.mean()),
            "shift": shift, "last_sd": spread,
            "rule": "|last_mean-prev_mean|<=2.0 and last_sd<=5.0 (prespecified descriptive)"}


def fmt(x, spec="+.4f"):
    return "n/a" if x is None else format(x, spec)


def main() -> None:
    payload = {"analysis_version": ANALYSIS_VERSION, "cells": {}, "training": {}, "deltas": {}}
    by_cell_arms = {}
    for cell in CELLS:
        payload["cells"][cell] = {}
        for seed in SEEDS:
            s = summary_of(f"U_s{seed}", cell)
            if s is None:
                continue
            payload["cells"][cell][f"U_s{seed}"] = {
                "training_seed": seed,
                "macro_WSR": float(np.mean(episode_series(s, "WSR"))),
                "pooled_WSR": float(s["WSR"]),
                "AMS": s.get("AMS"), "CDC": s.get("CDC"),
                "admitted": s.get("admitted"), "completed": s.get("completed"),
                "successful": s.get("successful"),
                "episodes": [{"test_seed": e["test_seed"], "WSR": e["WSR"],
                              "AMS": e.get("AMS"), "CDC": e.get("CDC"),
                              "success": e.get("success"), "admitted": e.get("admitted")}
                             for e in s["episodes"]],
            }
        for b in BASELINES:
            s = summary_of(b, cell)
            if s is None:
                continue
            payload["cells"][cell][b] = {
                "training_seed": None,
                "macro_WSR": float(np.mean(episode_series(s, "WSR"))),
                "pooled_WSR": float(s["WSR"]),
                "AMS": s.get("AMS"), "CDC": s.get("CDC"),
                "admitted": s.get("admitted"), "completed": s.get("completed"),
                "successful": s.get("successful"),
                "episodes": [{"test_seed": e["test_seed"], "WSR": e["WSR"],
                              "AMS": e.get("AMS"), "CDC": e.get("CDC"),
                              "success": e.get("success"), "admitted": e.get("admitted")}
                             for e in s["episodes"]],
            }

    # deltas, paired by input block (test seed)
    for cell, arms in payload["cells"].items():
        if not any(k.startswith("U_s") for k in arms):
            continue
        seeds_present = [s for s in SEEDS if f"U_s{s}" in arms]
        base_series = {b: [e["WSR"] for e in arms[b]["episodes"]] for b in BASELINES if b in arms}
        deltas = {}
        for b in BASELINES:
            if b not in base_series:
                continue
            per_seed = {}
            for s in seeds_present:
                h = arms[f"U_s{s}"]
                if len(h["episodes"]) != len(base_series[b]):
                    continue
                st = paired_stats([e["WSR"] for e in h["episodes"]], base_series[b])
                st["AMS_delta"] = (None if h["AMS"] is None or arms[b]["AMS"] is None
                                   else float(h["AMS"] - arms[b]["AMS"]))
                st["CDC_delta"] = (None if h["CDC"] is None or arms[b]["CDC"] is None
                                   else float(h["CDC"] - arms[b]["CDC"]))
                per_seed[f"U_s{s}"] = st
            # 4-seed equal-weight episode series, paired against the shared baseline
            avg = []
            for j in range(min(len(arms[f"U_s{s}"]["episodes"]) for s in seeds_present)):
                avg.append(float(np.mean([arms[f"U_s{s}"]["episodes"][j]["WSR"] for s in seeds_present])))
            agg = paired_stats(avg, base_series[b][:len(avg)])
            deltas[b] = {"per_seed": per_seed, "seed_mean": agg,
                         "macro_mean_delta": float(np.mean([v["mean"] for v in per_seed.values()]))}
        payload["deltas"][cell] = deltas

    # training curves + stability
    for seed in SEEDS:
        t = parse_training(seed)
        wsr_series = [None if p["team_R"] is None else 100.0 * p["team_R"] for p in t["team_trace"]]
        t["stability"] = {
            "value_loss": stability(t["diag"]["value_loss"]),
            "dist_entropy": stability(t["diag"]["dist_entropy"]),
            "approx_kl": stability(t["diag"]["approx_kl"]),
            "train_wsr_proxy_pp": stability(wsr_series),
        }
        payload["training"][f"U_s{seed}"] = t

    # model hashes
    hashes = {}
    for seed in SEEDS:
        run = HERE / f"runs/U_s{seed}"
        if (run / "models").is_dir():
            hashes[f"U_s{seed}"] = {p.name: sha(p) for p in (run / "models").glob("*.pt")}
    payload["model_hashes"] = hashes
    payload["config_matrix_sha256"] = sha(HERE / "CONFIG_MATRIX.json")

    (OUT / "RESULTS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                     encoding="utf-8")

    # CSV tables
    rows = []
    for cell, arms in payload["cells"].items():
        for arm, v in arms.items():
            rows.append(dict(cell=cell, arm=arm, training_seed=v["training_seed"],
                             macro_WSR=round(v["macro_WSR"], 4),
                             pooled_WSR=round(v["pooled_WSR"], 4),
                             AMS=None if v["AMS"] is None else round(v["AMS"], 4),
                             CDC=None if v["CDC"] is None else round(v["CDC"], 4),
                             admitted=v["admitted"], completed=v["completed"]))
    write_csv(OUT / "table_by_arm.csv", rows)

    drows = []
    for cell, ds in payload["deltas"].items():
        for b, d in ds.items():
            for arm, st in d["per_seed"].items():
                drows.append(dict(cell=cell, baseline=b, arm=arm,
                                  delta_WSR_pp=round(st["mean"], 4),
                                  ci_lo=round(st["ci"][0], 4) if st["ci"] else None,
                                  ci_hi=round(st["ci"][1], 4) if st["ci"] else None,
                                  wins=st["wins"], ties=st["ties"], losses=st["losses"],
                                  delta_AMS=st["AMS_delta"], delta_CDC=st["CDC_delta"]))
            s = d["seed_mean"]
            drows.append(dict(cell=cell, baseline=b, arm="seed_mean",
                              delta_WSR_pp=round(s["mean"], 4),
                              ci_lo=round(s["ci"][0], 4) if s["ci"] else None,
                              ci_hi=round(s["ci"][1], 4) if s["ci"] else None,
                              wins=s["wins"], ties=s["ties"], losses=s["losses"],
                              delta_AMS=None, delta_CDC=None))
    write_csv(OUT / "table_deltas.csv", drows)

    make_plots(payload)
    write_markdown(payload)
    print("ANALYSIS_DONE", json.dumps({"cells": len(payload["cells"]),
                                       "training": len(payload["training"])}))


def write_csv(path: Path, rows) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    lines = [",".join(keys)]
    for r in rows:
        lines.append(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plots(payload) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for seed in SEEDS:
        t = payload["training"].get(f"U_s{seed}")
        if not t:
            continue
        if t["steps"]:
            axes[0, 0].plot(t["steps"], t["diag"]["dist_entropy"], label=f"seed {seed}", lw=1)
            axes[0, 1].plot(t["steps"], t["diag"]["value_loss"], label=f"seed {seed}", lw=1)
            axes[1, 0].plot(t["steps"], t["diag"]["approx_kl"], label=f"seed {seed}", lw=1)
        xs = [p["slots"] for p in t["team_trace"] if p["team_R"] is not None]
        ys = [100.0 * p["team_R"] for p in t["team_trace"] if p["team_R"] is not None]
        if xs:
            # Phase-aliased 200-slot snapshots: show as points, not a curve.
            axes[1, 1].scatter(xs, ys, s=6, alpha=0.55, label=f"seed {seed}")
            if len(ys) >= 10:
                win = 10
                roll = [max(ys[max(0, i - win):i + 1]) for i in range(len(ys))]
                axes[1, 1].plot(xs, roll, lw=1, alpha=0.9)
    axes[0, 0].set_title("policy entropy (mean over agents)")
    axes[0, 1].set_title("value loss (mean over agents)")
    axes[1, 0].set_title("approx KL")
    axes[1, 1].set_title("200-slot team_R snapshots (phase-aliased, NOT a WSR curve)")
    for ax in axes.ravel():
        ax.set_xlabel("env steps")
        ax.grid(alpha=0.25)
        if ax is not axes[1, 1]:
            ax.legend(fontsize=7)
    fig.suptitle("Unified H-DAS grid training (4 seeds, 32000 slots, balanced cells)")
    fig.tight_layout()
    fig.savefig(FIGS / "training_curves.png", dpi=160)
    plt.close(fig)

    # per-cell WSR: seeds + baselines
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    for ax, cell in zip(axes, CELLS):
        arms = payload["cells"].get(cell, {})
        labels, vals, colors = [], [], []
        for seed in SEEDS:
            k = f"U_s{seed}"
            if k in arms:
                labels.append(f"s{seed}")
                vals.append(arms[k]["macro_WSR"])
                colors.append("#2b6cb0")
        for b in BASELINES:
            if b in arms:
                labels.append(b)
                vals.append(arms[b]["macro_WSR"])
                colors.append("#c05621")
        ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set_title(cell)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("macro WSR (%)")
    fig.suptitle("Validation WSR on frozen traces 28001-28040 (exploratory)")
    fig.tight_layout()
    fig.savefig(FIGS / "wsr_by_cell.png", dpi=160)
    plt.close(fig)


def write_markdown(payload) -> None:
    L = []
    L.append("# 探索性结果：统一 H-DAS 在 2×2 配置上的训练与验证")
    L.append("")
    L.append(f"- 分析版本：`{ANALYSIS_VERSION}`；配置矩阵 SHA-256：`{payload['config_matrix_sha256']}`")
    L.append("- 状态：**探索性**，非盲测，不构成最终验收；历史判定不变。")
    L.append("")
    L.append("## 1. 各配置 WSR / AMS / CDC")
    L.append("")
    L.append("| cell | arm | macro WSR (%) | pooled WSR (%) | AMS | CDC |")
    L.append("|---|---|---|---|---|---|")
    for cell, arms in payload["cells"].items():
        for arm, v in arms.items():
            ams = "" if v["AMS"] is None else f"{v['AMS']:.3f}"
            cdc = "" if v["CDC"] is None else f"{v['CDC']:.1f}"
            L.append(f"| {cell} | {arm} | {v['macro_WSR']:.2f} | {v['pooled_WSR']:.2f} | "
                     f"{ams} | {cdc} |")
    L.append("")
    L.append("## 2. H-DAS 相对基线的配对差值（WSR, pp）")
    L.append("")
    L.append("| cell | baseline | arm | ΔWSR (pp) | 95% CI | W/T/L |")
    L.append("|---|---|---|---|---|---|")
    for cell, ds in payload["deltas"].items():
        for b, d in ds.items():
            for arm, st in d["per_seed"].items():
                ci = "" if not st["ci"] else f"[{st['ci'][0]:+.2f}, {st['ci'][1]:+.2f}]"
                L.append(f"| {cell} | {b} | {arm} | {st['mean']:+.2f} | {ci} | "
                         f"{st['wins']}/{st['ties']}/{st['losses']} |")
            s = d["seed_mean"]
            ci = "" if not s["ci"] else f"[{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}]"
            L.append(f"| {cell} | {b} | **seed_mean** | **{s['mean']:+.2f}** | {ci} | "
                     f"{s['wins']}/{s['ties']}/{s['losses']} |")
    L.append("")
    L.append("## 3. 训练曲线与预算末稳定性")
    L.append("")
    L.append("预声明描述性判据：|末段 20% 均值 − 前段 20% 均值| ≤ 2.0 且末段标准差 ≤ 5.0 记为“趋于平坦”。")
    L.append("")
    L.append("| seed | updates | mix rows | value_loss shift | entropy shift | KL shift | WSR proxy stable |")
    L.append("|---|---|---|---|---|---|---|")
    for seed in SEEDS:
        t = payload["training"].get(f"U_s{seed}")
        if not t:
            continue
        st = t["stability"]
        L.append(f"| {seed} | {t['updates']} | {t['mix_rows']} | "
                 f"{fmt(st['value_loss'].get('shift'))} | {fmt(st['dist_entropy'].get('shift'))} | "
                 f"{fmt(st['approx_kl'].get('shift'), '+.5f')} | {st['train_wsr_proxy_pp'].get('stable')} |")
    L.append("")
    L.append("图：`figs/training_curves.png`、`figs/wsr_by_cell.png`。")
    L.append("")
    L.append("## 4. 口径")
    L.append("- macro WSR = 40 个验证回合 WSR 的等权平均；pooled WSR = 全部接纳工作流的成功比例。")
    L.append("- AMS/CDC 取官方 `summary.json` 的 completed 池化值。")
    L.append("- 差值按输入块（test_seed）配对；`seed_mean` 为四种子等权回合序列对同一条基线序列的配对差。")
    L.append("- 置信区间为双侧 95% Student-t（df=N−1，N=40）；不把 4 种子×40 回合当独立样本。")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Paired P15 vs P14 vs EFT-rule recompute on 22001-22020.

Development analysis only. Does not re-judge or rewrite P14/P15 historical
gates. Reads official P15 and EFT results plus new P14-on-22001 jobs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
P15 = DATA / "p15_eft_kl_20261113"
PAIR = DATA / "p15_p14_paired_20261116"
P14_EVAL = PAIR / "evals_p14_8k_22001"
P15_EVAL = P15 / "evals_8k_22001"
OUT = PAIR / "pairing"
DOCS_OUT = ROOT / "docs" / "p15_eft_kl"
SCENARIOS = ("C0", "slack3", "ratio20", "stress")
SEEDS = (1, 2, 3, 4)
TEST_SEEDS = list(range(22001, 22021))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def load_arm(root, name):
    d = root / name
    summ_p = d / "evaluation" / "summary.json"
    rec = {
        "name": name,
        "dir": str(d),
        "has_summary": summ_p.is_file(),
        "episodes": [],
        "WSR": None,
        "AMS": None,
        "CDC": None,
        "error": None,
    }
    if not summ_p.is_file():
        rec["error"] = "missing_summary"
        return rec
    s = json.loads(summ_p.read_text(encoding="utf-8"))
    rec["episodes"] = list(s.get("episodes") or [])
    rec["WSR"] = s.get("WSR")
    rec["AMS"] = s.get("AMS")
    rec["CDC"] = s.get("CDC")
    return rec


def wsr_frac(ep):
    return float(ep["WSR"]) / 100.0


def arm_stats(rec):
    if not rec["has_summary"]:
        return {"error": rec["error"]}
    fracs_a = [wsr_frac(e) for e in rec["episodes"]]
    fracs_b = []
    mismatches = []
    by_seed = {}
    for e in rec["episodes"]:
        ts = int(e.get("test_seed"))
        a = wsr_frac(e)
        adm = e.get("admitted")
        suc = e.get("success")
        b = (float(suc) / float(adm) if adm not in (None, 0) else float("nan")) if suc is not None and adm is not None else None
        if b is None:
            mismatches.append({"test_seed": ts, "reason": "missing admitted/success"})
        else:
            fracs_b.append(b)
            if abs(a - b) > 1e-12:
                mismatches.append({"test_seed": ts, "A": a, "B": b})
        by_seed[ts] = {
            "test_seed": ts,
            "WSR_A": a,
            "WSR_B": b,
            "success": suc,
            "admitted": adm,
            "AMS": e.get("AMS"),
            "CDC": e.get("CDC"),
        }
    ams = [e.get("AMS") for e in rec["episodes"] if e.get("AMS") is not None]
    cdc = [e.get("CDC") for e in rec["episodes"] if e.get("CDC") is not None]
    return {
        "n": len(fracs_a),
        "mean_ep_wsr_frac": mean(fracs_a),
        "mean_ep_wsr_pp": 100.0 * mean(fracs_a) if fracs_a else float("nan"),
        "mean_ep_B": mean(fracs_b) if fracs_b else None,
        "A_equals_B": (len(mismatches) == 0 and len(fracs_b) == len(fracs_a)),
        "A_B_mismatches": mismatches[:20],
        "official_summary_WSR_percent": rec["WSR"],
        "AMS_mean": mean(ams) if ams else rec["AMS"],
        "CDC_mean": mean(cdc) if cdc else rec["CDC"],
        "official_summary_AMS": rec["AMS"],
        "official_summary_CDC": rec["CDC"],
        "by_seed": by_seed,
    }


def wsr_w(per_sc):
    means = [per_sc[sc]["mean_ep_wsr_frac"] for sc in SCENARIOS]
    return 0.25 * sum(means)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    heft = {}
    p15 = {s: {} for s in SEEDS}
    p14 = {s: {} for s in SEEDS}
    missing = []
    for sc in SCENARIOS:
        heft[sc] = arm_stats(load_arm(P15_EVAL, "heft_%s" % sc))
        if heft[sc].get("error"):
            missing.append("heft_%s" % sc)
        for s in SEEDS:
            p15[s][sc] = arm_stats(load_arm(P15_EVAL, "p15_s%d_%s" % (s, sc)))
            p14[s][sc] = arm_stats(load_arm(P14_EVAL, "p14_s%d_%s" % (s, sc)))
            if p15[s][sc].get("error"):
                missing.append("p15_s%d_%s" % (s, sc))
            if p14[s][sc].get("error"):
                missing.append("p14_s%d_%s" % (s, sc))

    seed_rows = []
    episode_rows = []
    for s in SEEDS:
        if any(p14[s][sc].get("error") or p15[s][sc].get("error") or heft[sc].get("error") for sc in SCENARIOS):
            seed_rows.append({"seed": s, "error": "incomplete"})
            continue
        w15 = wsr_w(p15[s])
        w14 = wsr_w(p14[s])
        we = wsr_w(heft)
        per = {}
        for sc in SCENARIOS:
            a15 = p15[s][sc]["mean_ep_wsr_frac"]
            a14 = p14[s][sc]["mean_ep_wsr_frac"]
            ae = heft[sc]["mean_ep_wsr_frac"]
            per[sc] = {
                "P15": a15,
                "P14": a14,
                "EFT": ae,
                "P15_minus_P14_pp": 100.0 * (a15 - a14),
                "P14_minus_EFT_pp": 100.0 * (a14 - ae),
                "P15_minus_EFT_pp": 100.0 * (a15 - ae),
                "P15_AMS": p15[s][sc]["AMS_mean"],
                "P14_AMS": p14[s][sc]["AMS_mean"],
                "EFT_AMS": heft[sc]["AMS_mean"],
                "P15_CDC": p15[s][sc]["CDC_mean"],
                "P14_CDC": p14[s][sc]["CDC_mean"],
                "EFT_CDC": heft[sc]["CDC_mean"],
                "P15_A_equals_B": p15[s][sc]["A_equals_B"],
                "P14_A_equals_B": p14[s][sc]["A_equals_B"],
            }
            for ts in TEST_SEEDS:
                e15 = p15[s][sc]["by_seed"][ts]
                e14 = p14[s][sc]["by_seed"][ts]
                ee = heft[sc]["by_seed"][ts]
                episode_rows.append({
                    "train_seed": s,
                    "scenario": sc,
                    "test_seed": ts,
                    "P15_success": e15["success"],
                    "P15_admitted": e15["admitted"],
                    "P15_WSR_A": e15["WSR_A"],
                    "P14_success": e14["success"],
                    "P14_admitted": e14["admitted"],
                    "P14_WSR_A": e14["WSR_A"],
                    "EFT_success": ee["success"],
                    "EFT_admitted": ee["admitted"],
                    "EFT_WSR_A": ee["WSR_A"],
                    "P15_minus_P14": e15["WSR_A"] - e14["WSR_A"],
                    "P14_minus_EFT": e14["WSR_A"] - ee["WSR_A"],
                    "P15_minus_EFT": e15["WSR_A"] - ee["WSR_A"],
                    "P15_AMS": e15["AMS"],
                    "P14_AMS": e14["AMS"],
                    "EFT_AMS": ee["AMS"],
                    "P15_CDC": e15["CDC"],
                    "P14_CDC": e14["CDC"],
                    "EFT_CDC": ee["CDC"],
                })
        seed_rows.append({
            "seed": s,
            "P15_WSR_w": w15,
            "P14_WSR_w": w14,
            "EFT_WSR_w": we,
            "P15_minus_P14_pp": 100.0 * (w15 - w14),
            "P14_minus_EFT_pp": 100.0 * (w14 - we),
            "P15_minus_EFT_pp": 100.0 * (w15 - we),
            "P15_AMS_w": 0.25 * sum(p15[s][sc]["AMS_mean"] for sc in SCENARIOS),
            "P14_AMS_w": 0.25 * sum(p14[s][sc]["AMS_mean"] for sc in SCENARIOS),
            "EFT_AMS_w": 0.25 * sum(heft[sc]["AMS_mean"] for sc in SCENARIOS),
            "P15_CDC_w": 0.25 * sum(p15[s][sc]["CDC_mean"] for sc in SCENARIOS),
            "P14_CDC_w": 0.25 * sum(p14[s][sc]["CDC_mean"] for sc in SCENARIOS),
            "EFT_CDC_w": 0.25 * sum(heft[sc]["CDC_mean"] for sc in SCENARIOS),
            "per_scenario": per,
        })

    payload = {
        "missing": missing,
        "note": "Development analysis only. Does not rewrite P14 or P15 historical gates.",
        "WSR_w_definition": "0.25 * sum of four scenario means of per-episode WSR (WSR/100 or success/admitted)",
        "seeds": seed_rows,
        "n_episode_rows": len(episode_rows),
        "zone": "Asia/Shanghai",
    }
    (OUT / "pairing_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT / "per_episode.json").write_text(json.dumps(episode_rows, indent=2), encoding="utf-8")

    def fmt(x, nd=6):
        if x is None:
            return "NA"
        try:
            return "%.*f" % (nd, x)
        except Exception:
            return str(x)

    lines = [
        "# t157u P15–P14–EFT 同回放配对（开发分析，不改写历史门槛）",
        "",
        "口径：逐回合 WSR = success/admitted（与 summary 的 WSR/100 核验）；四场景等权 WSR_w。AMS/CDC 为回合等权均值再四场景等权。",
        "",
        "## 每种子 WSR_w 与差值（百分点）",
        "",
        "| 种子 | P15 WSR_w | P14 WSR_w | EFT WSR_w | P15−P14 (pp) | P14−EFT (pp) | P15−EFT (pp) | P15 AMS_w | P14 AMS_w | EFT AMS_w | P15 CDC_w | P14 CDC_w | EFT CDC_w |",
        "|------|-----------|-----------|-----------|--------------|--------------|--------------|-----------|-----------|-----------|-----------|-----------|-----------|",
    ]
    for r in seed_rows:
        if r.get("error"):
            lines.append("| %s | ERROR | | | | | | | | | | | |" % r["seed"])
            continue
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["seed"],
                fmt(r["P15_WSR_w"], 6), fmt(r["P14_WSR_w"], 6), fmt(r["EFT_WSR_w"], 6),
                fmt(r["P15_minus_P14_pp"], 3), fmt(r["P14_minus_EFT_pp"], 3), fmt(r["P15_minus_EFT_pp"], 3),
                fmt(r["P15_AMS_w"], 4), fmt(r["P14_AMS_w"], 4), fmt(r["EFT_AMS_w"], 4),
                fmt(r["P15_CDC_w"], 4), fmt(r["P14_CDC_w"], 4), fmt(r["EFT_CDC_w"], 4),
            )
        )
    lines += ["", "## 逐场景差值（百分点）与 AMS/CDC", ""]
    for r in seed_rows:
        if r.get("error"):
            continue
        lines.append("### 种子 %d" % r["seed"])
        lines.append("")
        lines.append("| 场景 | P15 | P14 | EFT | P15−P14 (pp) | P14−EFT (pp) | P15−EFT (pp) | P15 AMS | P14 AMS | EFT AMS | P15 CDC | P14 CDC | EFT CDC | A=B |")
        lines.append("|------|-----|-----|-----|--------------|--------------|--------------|---------|---------|---------|---------|---------|---------|-----|")
        for sc in SCENARIOS:
            p = r["per_scenario"][sc]
            ab = "Y" if p["P15_A_equals_B"] and p["P14_A_equals_B"] else "N"
            lines.append(
                "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    sc, fmt(p["P15"], 6), fmt(p["P14"], 6), fmt(p["EFT"], 6),
                    fmt(p["P15_minus_P14_pp"], 3), fmt(p["P14_minus_EFT_pp"], 3), fmt(p["P15_minus_EFT_pp"], 3),
                    fmt(p["P15_AMS"], 4), fmt(p["P14_AMS"], 4), fmt(p["EFT_AMS"], 4),
                    fmt(p["P15_CDC"], 4), fmt(p["P14_CDC"], 4), fmt(p["EFT_CDC"], 4), ab,
                )
            )
        lines.append("")
    if missing:
        lines += ["## 缺失", "", ", ".join(missing), ""]
    lines += [
        "本比较不重新判定 P14 20001 或 P15 22001 历史门槛。逐回合表见 `per_episode.json`。",
        "",
    ]
    md = "\n".join(lines)
    (OUT / "PAIRING_TABLES.md").write_text(md, encoding="utf-8")
    # also a copy staged for the later docs commit; writing into docs here is
    # deferred until results exist so the plan commit stays pre-measurement.
    print("pairing missing=%s n_episode=%d" % (missing, len(episode_rows)))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())

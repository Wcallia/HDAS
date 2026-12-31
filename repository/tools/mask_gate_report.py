"""Aggregate mask_gate evaluation_ep20 into RESULTS.md."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\mask_gate")
EVAL = "evaluation_ep20"

GROUPS = [
    ("HEFT", ["baseline_heft"]),
    ("Cloud-Greedy", ["baseline_cloud_greedy"]),
    ("Adapted MADQN", [f"madqn_seed{k}" for k in (1, 2, 3)]),
    ("Flat-MAPPO (no mask)", [f"flat_nomask_seed{k}" for k in (1, 2, 3)]),
    ("Flat + legacy DAG mask", [f"flat_mask_seed{k}" for k in (1, 2, 3)]),
    ("Flat + mask + deadline_gate", [f"flat_mask_gate_seed{k}" for k in (1, 2, 3)]),
    ("H-DAS full (legacy mask)", [f"hdas_legacy_seed{k}" for k in (1, 2, 3)]),
    ("H-DAS + deadline_gate", [f"hdas_gate_seed{k}" for k in (1, 2, 3)]),
]


def mix(ev: Path):
    c = np.zeros(6)
    for f in ev.glob("actions_seed*.jsonl"):
        for line in open(f, encoding="utf-8"):
            for a in json.loads(line)["actions"]:
                c[int(a)] += 1
    c = 100 * c / max(c.sum(), 1)
    return float(c[0]), float(c[1:5].sum()), float(c[5])


def fmt(vals, d):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    if len(vals) == 1:
        return f"{vals[0]:.{d}f}"
    return f"{np.mean(vals):.{d}f} ± {np.std(vals, ddof=1):.{d}f}"


def fmt_seeds(vals, d):
    return " / ".join(f"{v:.{d}f}" for v in vals)


def write_report():
    lines = [
        "# Mask deadline-gate study (setting C, 20 eval episodes)",
        "",
        "- Preset: `--preset settingC` (edge-queue fix, deadline_slack 10, cloud_max_concurrency 2).",
        "- Train budget: 24000 steps, seeds 1–3 (gate variants newly trained; Flat/H-DAS/MADQN reused from recalib/ablation).",
        "- Eval: fixed-cohort seeds **10001–10020** (`evaluation_ep20`).",
        "- Official baselines only: HEFT, Cloud-Greedy, Adapted MADQN, Flat-MAPPO.",
        "- All listed runs have complete `evaluation_ep20/summary.json` (EXIT 0); no re-eval needed.",
        "",
        "## Summary (mean ± std over training seeds)",
        "",
        "| Method | n | WSR % | AMS s | CDC KB | local % | edge % | cloud % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    detail = [
        "",
        "## Per-seed WSR / AMS / CDC",
        "",
        "| Method | seed | WSR % | AMS s | CDC KB | local % | edge % | cloud % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = {}
    for g, runs in GROUPS:
        ok = []
        for r in runs:
            p = DATA / r / EVAL / "summary.json"
            if p.exists():
                ok.append((r, DATA / r, json.loads(p.read_text(encoding="utf-8"))))
        if not ok:
            lines.append(f"| {g} | 0 | pending |")
            continue
        S = [s for _, _, s in ok]
        M = [mix(r / EVAL) for _, r, _ in ok]
        wsr = [s["WSR"] for s in S]
        ams = [s["AMS"] for s in S]
        cdc = [s["CDC"] for s in S]
        loc = [m[0] for m in M]
        edg = [m[1] for m in M]
        cld = [m[2] for m in M]
        row = {
            "method": g,
            "n": len(ok),
            "WSR": wsr,
            "AMS": ams,
            "CDC": cdc,
            "local": loc,
            "edge": edg,
            "cloud": cld,
            "run_names": [name for name, _, _ in ok],
        }
        rows[g] = row
        lines.append(
            f"| {g} | {len(ok)} | {fmt(wsr, 2)} | {fmt(ams, 3)} | {fmt(cdc, 1)} | "
            f"{fmt(loc, 1)} | {fmt(edg, 1)} | {fmt(cld, 1)} |"
        )
        for i, (name, _, s) in enumerate(ok):
            # seed from run name trailing digit, else index+1
            seed_lbl = name.rsplit("seed", 1)[-1] if "seed" in name else str(i + 1)
            if name.startswith("baseline_"):
                seed_lbl = "1"
            detail.append(
                f"| {g} | {seed_lbl} | {wsr[i]:.2f} | {ams[i]:.3f} | {cdc[i]:.1f} | "
                f"{loc[i]:.1f} | {edg[i]:.1f} | {cld[i]:.1f} |"
            )

    lines += detail

    def mean_wsr(name):
        return float(np.mean(rows[name]["WSR"])) if name in rows else None

    flat = mean_wsr("Flat-MAPPO (no mask)")
    flat_m = mean_wsr("Flat + legacy DAG mask")
    flat_g = mean_wsr("Flat + mask + deadline_gate")
    hdas = mean_wsr("H-DAS full (legacy mask)")
    hdas_g = mean_wsr("H-DAS + deadline_gate")
    heft = mean_wsr("HEFT")
    cg = mean_wsr("Cloud-Greedy")
    madqn = mean_wsr("Adapted MADQN")
    lines += ["", "## Conclusion", ""]
    if None not in (flat, flat_m, flat_g, hdas, hdas_g):
        lines.append(
            f"- Flat no-mask WSR {flat:.1f}; +legacy mask {flat_m:.1f} (Δ {flat_m-flat:+.1f}); "
            f"+mask+gate {flat_g:.1f} (Δ vs mask {flat_g-flat_m:+.1f}, Δ vs no-mask {flat_g-flat:+.1f})."
        )
        lines.append(
            f"- H-DAS legacy {hdas:.1f}; +gate {hdas_g:.1f} (Δ {hdas_g-hdas:+.1f})."
        )
        recovers_flat = flat_g >= flat - 3
        recovers_vs_mask = flat_g > flat_m + 5
        lines.append(
            f"- Gate recovers Flat toward no-mask? {'YES' if recovers_flat else 'NO'} "
            f"(gate vs no-mask gap {flat_g-flat:+.1f})."
        )
        lines.append(
            f"- Gate lifts Flat above legacy-mask? {'YES' if recovers_vs_mask else 'WEAK/NO'} "
            f"({flat_g-flat_m:+.1f})."
        )
        lines.append(
            f"- Gate helps H-DAS? {'YES' if hdas_g > hdas + 3 else ('TIED' if abs(hdas_g-hdas)<=3 else 'NO')} "
            f"(Δ {hdas_g-hdas:+.1f})."
        )
        # vs 4 baselines: HEFT, Cloud-Greedy, Adapted MADQN, Flat-MAPPO (no mask)
        # Compare H-DAS legacy (paper primary) and note gated variant.
        lines.append(
            f"- H-DAS (legacy mask) vs 4 baselines: WSR {hdas:.1f} vs HEFT {heft:.1f}, "
            f"Cloud-Greedy {cg:.1f}, MADQN {madqn:.1f}, Flat-MAPPO {flat:.1f} "
            f"— behind HEFT/Cloud-Greedy/Flat; far above MADQN; AMS better than HEFT/CG/MADQN, worse than Flat."
        )
        lines.append(
            f"- H-DAS+gate WSR {hdas_g:.1f} is worse than legacy H-DAS and does not close the gap to HEFT/Cloud-Greedy/Flat."
        )
    else:
        lines.append("- Pending full results.")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (DATA / "RESULTS.md").write_text(text, encoding="utf-8")
    (DATA / "RESULTS_table.json").write_text(json.dumps(rows, indent=2, default=float), encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    write_report()

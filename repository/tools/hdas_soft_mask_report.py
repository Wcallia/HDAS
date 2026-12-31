"""Aggregate hdas_soft_mask evaluation_ep20 into RESULTS.md; reuse mask_gate H-DAS/baseline numbers."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024")
OUT = DATA / "hdas_soft_mask"
MASK_GATE = DATA / "mask_gate"
EVAL = "evaluation_ep20"

# Local newly trained + reused comparison rows from mask_gate RESULTS
LOCAL_GROUPS = [
    ("H-DAS soft mask", [f"hdas_soft_seed{k}" for k in (1, 2, 3)]),
    ("H-DAS mask off", [f"hdas_off_seed{k}" for k in (1, 2, 3)]),
]
REUSED = [
    ("HEFT", MASK_GATE, ["baseline_heft"]),
    ("Cloud-Greedy", MASK_GATE, ["baseline_cloud_greedy"]),
    ("Flat-MAPPO (no mask)", MASK_GATE, [f"flat_nomask_seed{k}" for k in (1, 2, 3)]),
    ("H-DAS full (legacy hard mask)", MASK_GATE, [f"hdas_legacy_seed{k}" for k in (1, 2, 3)]),
    ("H-DAS + deadline_gate", MASK_GATE, [f"hdas_gate_seed{k}" for k in (1, 2, 3)]),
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


def load_group(root: Path, runs):
    ok = []
    for r in runs:
        p = root / r / EVAL / "summary.json"
        if p.exists():
            ok.append((r, root / r, json.loads(p.read_text(encoding="utf-8"))))
    return ok


def write_report():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# H-DAS soft DAG-mask study (setting C, 20 eval episodes)",
        "",
        "- Scope: **H-DAS only** (Flat was diagnostic; not retrained here).",
        "- Preset: `--preset settingC` + best H-DAS flags: learned modulation + relative_eft + eft_prior (no rich_obs).",
        "- Soft design: `--dag_mask_mode soft` keeps communication/fault base mask only; DAG overload / late-critical-cloud rules become per-action features (pred match, EFT slack, load, overload flag, late-cloud flag, critical) fed as a learnable logit bias (`soft_dag_head`). Soft mode never zeros DAG actions.",
        "- Control: `--dag_mask_mode off` (no hard DAG mask, no soft features).",
        "- Train budget: 24000 steps, seeds 1–3. Eval seeds **10001–10020**.",
        "- Comparison rows for HEFT / Cloud-Greedy / Flat no-mask / H-DAS legacy / H-DAS+gate **reused** from `mask_gate/RESULTS.md` (not retrained).",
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

    def add(g, ok):
        if not ok:
            lines.append(f"| {g} | 0 | pending |")
            return
        S = [s for _, _, s in ok]
        M = [mix(r / EVAL) for _, r, _ in ok]
        wsr = [s["WSR"] for s in S]
        ams = [s["AMS"] for s in S]
        cdc = [s["CDC"] for s in S]
        loc = [m[0] for m in M]
        edg = [m[1] for m in M]
        cld = [m[2] for m in M]
        rows[g] = {"WSR": wsr, "AMS": ams, "CDC": cdc, "local": loc, "edge": edg, "cloud": cld, "n": len(ok)}
        lines.append(
            f"| {g} | {len(ok)} | {fmt(wsr, 2)} | {fmt(ams, 3)} | {fmt(cdc, 1)} | "
            f"{fmt(loc, 1)} | {fmt(edg, 1)} | {fmt(cld, 1)} |"
        )
        for i, (name, _, s) in enumerate(ok):
            seed_lbl = name.rsplit("seed", 1)[-1] if "seed" in name else str(i + 1)
            if name.startswith("baseline_"):
                seed_lbl = "1"
            detail.append(
                f"| {g} | {seed_lbl} | {wsr[i]:.2f} | {ams[i]:.3f} | {cdc[i]:.1f} | "
                f"{loc[i]:.1f} | {edg[i]:.1f} | {cld[i]:.1f} |"
            )

    for g, runs in LOCAL_GROUPS:
        add(g, load_group(OUT, runs))
    for g, root, runs in REUSED:
        add(g, load_group(root, runs))

    lines += detail

    def mean(name):
        return float(np.mean(rows[name]["WSR"])) if name in rows and rows[name]["WSR"] else None

    soft = mean("H-DAS soft mask")
    off = mean("H-DAS mask off")
    legacy = mean("H-DAS full (legacy hard mask)")
    gate = mean("H-DAS + deadline_gate")
    heft = mean("HEFT")
    cg = mean("Cloud-Greedy")
    flat = mean("Flat-MAPPO (no mask)")

    lines += ["", "## Conclusion", ""]
    if soft is None and off is None:
        lines.append("- Soft/off evals not ready yet.")
    else:
        if soft is not None and legacy is not None:
            d = soft - legacy
            lines.append(f"- Soft vs legacy hard mask: WSR {soft:.2f} vs {legacy:.2f} (Δ {d:+.2f}). "
                         f"{'HELPS' if d > 2 else ('SIMILAR' if abs(d) <= 2 else 'HURTS')}.")
        if off is not None and legacy is not None:
            d = off - legacy
            lines.append(f"- Off vs legacy hard mask: WSR {off:.2f} vs {legacy:.2f} (Δ {d:+.2f}). "
                         f"{'HELPS' if d > 2 else ('SIMILAR' if abs(d) <= 2 else 'HURTS')}.")
        if soft is not None and off is not None:
            lines.append(f"- Soft vs off: WSR {soft:.2f} vs {off:.2f} (Δ {soft-off:+.2f}).")
        if soft is not None:
            lines.append(
                f"- Soft vs baselines: WSR {soft:.2f} vs HEFT {heft}, Cloud-Greedy {cg}, Flat {flat}."
            )
            behind = []
            if heft is not None and soft < heft:
                behind.append("HEFT")
            if cg is not None and soft < cg:
                behind.append("Cloud-Greedy")
            if flat is not None and soft < flat:
                behind.append("Flat")
            if behind:
                lines.append(f"- Soft still behind: {', '.join(behind)}." if behind else "- Soft matches/beats listed baselines.")
            else:
                lines.append("- Soft matches or beats HEFT / Cloud-Greedy / Flat on WSR.")
        if gate is not None and soft is not None:
            lines.append(f"- Soft vs prior deadline_gate attempt: {soft:.2f} vs {gate:.2f} (Δ {soft-gate:+.2f}).")

    lines += [
        "",
        "## Output paths",
        "",
        f"- `{OUT}`",
        f"- Mirror: `code\\current\\data\\revision_runs_20261024\\hdas_soft_mask\\`",
        "",
    ]

    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "RESULTS_table.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("wrote", OUT / "RESULTS.md")


if __name__ == "__main__":
    write_report()

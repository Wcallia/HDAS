"""Plot the complete paired diagnostic from its archived summary."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


CODES = ("A1", "A2", "A3", "A4", "A5")
NAMES = ("A1 EFT greedy", "A2 EFT sampled", "A3 Zero residual greedy",
         "A4 Trained sampled", "A5 Trained greedy")
COLORS = ("#40566B", "#AB6135", "#647B8E", "#AF3D42", "#287B83")
EFFECTS = (
    ("sample_eft", "A2 − A1 | Sampling, zero residual"),
    ("sample_trained", "A4 − A5 | Sampling, trained"),
    ("residual_when_sampling", "A4 − A2 | Residual, sampled"),
    ("residual_when_greedy", "A5 − A3 | Residual, greedy"),
)


def plot(root):
    result = json.loads((root / "diagnostic_key_results.json").read_text(encoding="utf-8"))
    if result["manifest"]["status"] != "complete":
        raise ValueError("Plot the complete cohort")
    folder = root / "figures"
    folder.mkdir(exist_ok=False)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(6.1, 3.1), layout="constrained")
    rates = [result["groups"][name]["windows"]["full"]["on_time_rate"] for name in CODES]
    bars = ax.barh(np.arange(len(CODES)), rates, color=COLORS, height=0.57)
    ax.set_yticks(np.arange(len(CODES)), NAMES)
    ax.invert_yaxis()
    ax.set_xlim(0, max(rates) * 1.26)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.bar_label(bars, [f"{100 * rate:.2f}%" for rate in rates], padding=4)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.set_xlabel("On-time delivery rate")
    fig.savefig(folder / "on_time.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3), layout="constrained")
    for i, (key, _) in enumerate(EFFECTS):
        row = result["contrasts"][key]["on_time_by_window"]["full"]
        low, high = (100 * value for value in row["ci95"])
        point = 100 * row["delta"]
        color = COLORS[1] if i < 2 else COLORS[4]
        ax.plot([low, high], [i, i], color=color, linewidth=2)
        ax.scatter(point, i, color=color, zorder=3)
    ax.axvline(0, linestyle="--", color="#66727F", linewidth=1)
    ax.set_yticks(np.arange(len(EFFECTS)), [label for _, label in EFFECTS])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.set_xlabel("Paired difference in on-time rate (pp)")
    ax.grid(axis="x", alpha=0.18)
    fig.savefig(folder / "paired_effects.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.1, 3.2), layout="constrained")
    for i, (name, label) in enumerate((("A2", "A2 EFT sampled"), ("A4", "A4 Trained sampled"))):
        data = result["groups"][name]["by_candidate_count"]
        positions = np.arange(len(data))
        observed = [np.nan if row["fastest_global"] is None else row["fastest_global"] for row in data.values()]
        ax.plot(positions, observed, marker=("o" if i == 0 else "s"), color=COLORS[1 + 2*i],
                linewidth=2, label=label)
    ax.set_xticks(positions, list(data))
    ax.set_xlabel("Legal task–node pairs at a dispatch")
    ax.set_ylabel("Selected a globally fastest EFT pair")
    ax.set_ylim(0, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(folder / "sampling_by_candidates.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)

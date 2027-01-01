"""Create compact report figures from an archived H-DAS run."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = ("Fixed EFT", "Frozen H-DAS", "State Update", "Online H-DAS")
COLORS = ("#586174", "#668740", "#267A9A", "#A44736")


def plot(output):
    means = json.loads((output / "summary.json").read_text(encoding="utf-8"))["all"]["means"]
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    windows = ("before", "early", "after")
    positions = np.arange(len(windows))
    fig, ax = plt.subplots(figsize=(6.0, 3.0), layout="constrained")
    for index, (method, color) in enumerate(zip(METHODS, COLORS)):
        rates = [means[method][window]["on_time_rate"]["mean"] for window in windows]
        ax.bar(positions + (index - 1.5) * 0.19, rates, width=0.18, label=method, color=color)
    ax.set_ylabel("On-time deliveries")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1.0)
    ax.set_xticks(positions, ["Before", "Early change", "After"])
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), ncols=2, frameon=False)
    fig.savefig(folder / "on_time_by_window.png", dpi=200)
    plt.close(fig)

    versions = ["Online H-DAS", "No EFT prior", "No DAG features", "No candidate screen",
                "Update every 128", "Update every 512", "LR 1e-5", "LR 3e-4"]
    rates = [means[name]["full"]["on_time_rate"]["mean"] for name in versions]
    fig, ax = plt.subplots(figsize=(6.0, 3.7), layout="constrained")
    bars = ax.barh(versions, rates, color=[COLORS[-1]] + ["#746B93"] * (len(versions) - 1))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("On-time deliveries")
    ax.bar_label(bars, [f"{rate:.1%}" for rate in rates], padding=3, fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(folder / "online_variants.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)

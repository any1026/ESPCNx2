"""Render the measured reconstruction losses and development selection curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def render(results, output):
    summary = json.loads((results / "formal_summary.json").read_bytes())
    seed = summary["configuration"]["seed"]
    window = 100
    fig, (loss_ax, dev_ax) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ("#17548C", "#C75B12", "#167E73", "#8B4D99")
    for (variant, training), color in zip(summary["training"].items(), colors, strict=True):
        folder = results / variant
        for path in training["train_logs"]:
            log = json.loads((folder / path).read_bytes())
            steps = np.arange(log["start_step"] + 1, log["end_step"] + 1)
            losses = np.asarray(log["l1_by_step"])
            complete = len(losses) // window * window
            loss_ax.plot(steps[window - 1:complete:window], losses[:complete].reshape(-1, window).mean(axis=1),
                         color=color, lw=1.5)
        with (folder / "dev_checkpoints.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        steps = [int(row["step"]) for row in rows]
        values = [float(row["macro_psnr_y"]) for row in rows]
        dev_ax.plot(steps, values, "o-", color=color, lw=1.45, markersize=3.3, label=variant)
        best = summary["development"][variant]["best"]
        dev_ax.scatter(best["step"], best["macro_psnr_y"], s=64, facecolors="white",
                       edgecolors=color, linewidths=1.6, zorder=5)

    loss_ax.set(title="Training reconstruction loss", xlabel="Optimizer update",
                ylabel="L1 (100-update mean)", yscale="log")
    dev_ax.set(title="Development checkpoint sweep", xlabel="Optimizer update",
               ylabel="Macro PSNR-Y (dB)")
    for ax in (loss_ax, dev_ax):
        ax.grid(axis="y", color="#DDDFE2", linewidth=0.7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.ticklabel_format(axis="x", style="plain")
    fig.suptitle(f"ESPCN ×2 on DIV2K  |  Seed {seed}", weight="bold", fontsize=15, x=0.085, ha="left")
    handles, labels = dev_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=4, frameon=False, bbox_to_anchor=(0.975, 0.984))
    fig.text(0.975, 0.015, "Open circles mark the selected checkpoints.", ha="right", fontsize=9, color="#454B52")
    fig.tight_layout(rect=(0, 0.04, 1, 0.91), w_pad=3.0)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.results, args.output)

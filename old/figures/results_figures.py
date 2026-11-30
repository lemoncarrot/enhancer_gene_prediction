"""Result figures for the final comparison (EXPERIMENTS.md), from runs/final/evaluation-s{0,1,2}/predictions.parquet.

headline_pr: precision-recall curves on covered pairs. Learned rows show the mean over seeds of interpolated precision
             (max precision at recall >= r); legend values are pooled AUPRC (average precision), mean over seeds.
distance_bins: AUPRC within distance bins on covered pairs; bar = mean over seeds, whisker = seed min-max,
               dashed line = the bin's positive rate (random ranking). All bins share a 0-1 y-axis.
Usage: python figures/results_figures.py [--runs runs/final] [--out-dir figures]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# (column, label, color, line style). Baselines are gray; learned rows take categorical slots 1-4 in fixed order.
MODELS = [("attention_distance_re2g", "5  Full model (walks + rE2G-like)", "#2a78d6", "-"),
          ("attention_distance", "4  Full model, no pair features", "#eda100", "-"),
          ("endpoints_distance_re2g", "3b rE2G-like + HyenaDNA (no walks)", "#eb6834", "-"),
          ("pairwise_distance_re2g", "3a rE2G-like", "#1baf7a", "-"),
          ("abc", "2  ABC", INK_2, (0, (4, 2))),
          ("distance", "1  Distance", MUTED, (0, (1, 2)))]
BINS = [("< 10 kb", 0, 10e3), ("10–100 kb", 10e3, 100e3), ("100 kb–1 Mb", 100e3, 1e6)]
BAR_MODELS = ["distance", "abc", "pairwise_distance_re2g", "endpoints_distance_re2g", "attention_distance_re2g"]
SHORT = {"distance": "Distance", "abc": "ABC", "pairwise_distance_re2g": "3a", "endpoints_distance_re2g": "3b",
         "attention_distance_re2g": "5 Full"}


def setup():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2})


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9, length=3)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def headline(frames, out):
    grid = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(9.6, 6.0), facecolor=SURFACE)
    style(ax)
    ax.grid(False)
    # Square PR axes; spines meet at the origin and stop at 1.
    for side in ["left", "bottom"]:
        ax.spines[side].set_bounds(0, 1)
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(direction="out", length=4, width=0.8, color=INK_2, labelsize=9.5)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    ax.set_yticklabels([f"{t:.1f}" for t in ticks])
    prevalence = frames[0].label.mean()
    for column, label, color, dash in reversed(MODELS):            # baselines underneath
        curves, scores = [], []
        for f in frames:
            precision, recall, _ = precision_recall_curve(f.label, f[column])
            order = np.argsort(recall)
            envelope = np.maximum.accumulate(precision[order][::-1])[::-1]   # max precision at recall >= r
            curves.append(np.interp(grid, recall[order], envelope))
            scores.append(average_precision_score(f.label, f[column]))
        spread = f" [{max(scores) - min(scores):.3f}]" if max(scores) > min(scores) else ""
        ax.plot(grid, np.mean(curves, 0), color=color, lw=2, ls=dash, solid_capstyle="round",
                label=f"{label}   {np.mean(scores):.3f}{spread}")
    ax.axhline(prevalence, color=AXIS, lw=1, ls=(0, (2, 2)))
    ax.text(0.01, prevalence + 0.012, f"Random ({prevalence:.3f})", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Recall", fontsize=10.5, color=INK, labelpad=6)
    ax.set_ylabel("Precision", fontsize=10.5, color=INK, labelpad=6)
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.04, 0.5), fontsize=9,
                       frameon=False, title="AUPRC, mean of 3 seeds [range]", title_fontsize=9, labelcolor=INK_2,
                       alignment="left", handlelength=2.4, labelspacing=0.9)
    legend.get_title().set_color(INK_2)
    fig.subplots_adjust(left=0.08, right=0.6, top=0.97, bottom=0.11)
    save(fig, out / "headline_pr")


def distance_bins(frames, out):
    fig, axes = plt.subplots(1, len(BINS), figsize=(9.5, 4.4), facecolor=SURFACE, sharey=True)
    colors = {column: color for column, _, color, _ in MODELS}
    for ax, (name, lo, hi) in zip(axes, BINS):
        style(ax)
        ax.grid(axis="x", visible=False)
        subsets = [f[(f.distanceToTSS.abs() >= lo) & (f.distanceToTSS.abs() < hi)] for f in frames]
        values = np.array([[average_precision_score(s.label, s[m]) for s in subsets] for m in BAR_MODELS])
        x = np.arange(len(BAR_MODELS))
        mean = values.mean(1)
        ax.bar(x, mean, width=0.68, color=[colors[m] for m in BAR_MODELS], edgecolor=SURFACE, lw=2, zorder=2)
        learned = values.max(1) > values.min(1)
        ax.vlines(x[learned], values.min(1)[learned], values.max(1)[learned], color=INK, lw=1.2, zorder=3)
        for xi, v, hi_ in zip(x, mean, values.max(1)):
            ax.text(xi, hi_ + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
        rate = subsets[0].label.mean()
        ax.axhline(rate, color=INK_2, lw=1, ls=(0, (3, 2)), zorder=4)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in BAR_MODELS], fontsize=8.5, rotation=0)
        positives, pairs = int(subsets[0].label.sum()), len(subsets[0])
        ax.set_title(name, loc="left", fontsize=11, color=INK, fontweight="semibold", pad=18)
        ax.text(0, 1.02, f"{positives} positives / {pairs:,} pairs", transform=ax.transAxes, fontsize=8.5, color=INK_2)
    axes[0].set_ylabel("AUPRC", fontsize=9.5)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.1, wspace=0.28)
    save(fig, out / "distance_bins")


def save(fig, stem):
    for suffix in [".png"]:
        fig.savefig(stem.with_suffix(suffix), dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    print(f"wrote {stem}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/final"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    setup()
    frames = []
    for seed in range(3):
        f = pd.read_parquet(args.runs / f"evaluation-s{seed}" / "predictions.parquet")
        frames.append(f[(f.elem_node >= 0) & (f.gene_node >= 0)])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    headline(frames, args.out_dir)
    distance_bins(frames, args.out_dir)


if __name__ == "__main__":
    main()

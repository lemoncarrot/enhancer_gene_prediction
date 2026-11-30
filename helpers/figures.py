"""Figures of the final comparison: precision-recall curves, AUPRC by distance, and the MYC case study.

Each function takes `frames`: one merged prediction table per seed (helpers.evaluate.merge_predictions, or
load_final_predictions below) restricted to covered pairs, and returns the matplotlib figure.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, precision_recall_curve

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FULL, NO_WALKS = "#2a78d6", "#eb6834"
# (column, label, color, line style): learned rows take categorical slots in fixed order; baselines are gray.
MODELS = [("attention_distance_re2g", "5  Full model (walks + rE2G-like)", FULL, "-"),
          ("attention_distance", "4  Full model, no pair features", "#eda100", "-"),
          ("endpoints_distance_re2g", "3b rE2G-like + HyenaDNA (no walks)", NO_WALKS, "-"),
          ("pairwise_distance_re2g", "3a rE2G-like", "#1baf7a", "-"),
          ("abc", "2  ABC", INK_2, (0, (4, 2))),
          ("distance", "1  Distance", MUTED, (0, (1, 2)))]
COLOR = {column: color for column, _, color, _ in MODELS}
BINS = [("< 10 kb", 0, 10e3), ("10–100 kb", 10e3, 100e3), ("100 kb–1 Mb", 100e3, 1e6)]
BAR_MODELS = {"distance": "Distance", "abc": "ABC", "pairwise_distance_re2g": "3a", "endpoints_distance_re2g": "3b",
              "attention_distance_re2g": "5 Full"}
LEARNED = ["pairwise_distance_re2g", "endpoints_distance_re2g", "attention_distance", "attention_distance_re2g"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})


def save_final_predictions(merged_by_seed, path="results/final_predictions.csv.gz"):
    """Store the per-pair scores of every seed in one small file, so the figures do not need runs/."""
    base = merged_by_seed[0].drop(columns=[c for c in LEARNED if c in merged_by_seed[0]])
    for seed, merged in enumerate(merged_by_seed):
        for column in LEARNED:
            base[f"{column}_s{seed}"] = merged[column].to_numpy()
    base.drop(columns=["sequence"], errors="ignore").to_csv(path, index=False)


def load_final_predictions(path="results/final_predictions.csv.gz", covered_only=True):
    table = pd.read_csv(path)
    if covered_only:
        table = table[(table.elem_node >= 0) & (table.gene_node >= 0)]
    seeds = sorted({int(c.rsplit("_s", 1)[1]) for c in table.columns if c.startswith(LEARNED[0] + "_s")})
    return [table.assign(**{c: table[f"{c}_s{s}"] for c in LEARNED}) for s in seeds]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(direction="out", length=4, width=0.8, color=INK_2, labelcolor=INK_2, labelsize=9)


def headline_pr(frames):
    """Precision-recall on covered pairs; learned curves are the seed mean of interpolated precision."""
    grid = np.linspace(0, 1, 501)
    fig, ax = plt.subplots(figsize=(9.6, 6.0), facecolor=SURFACE)
    _style(ax)
    for side in ["left", "bottom"]:
        ax.spines[side].set_bounds(0, 1)
    ticks = np.linspace(0, 1, 6)
    ax.set_xticks(ticks, [f"{t:.1f}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:.1f}" for t in ticks])
    for column, label, color, dash in reversed(MODELS):         # baselines underneath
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
    prevalence = frames[0].label.mean()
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
    return fig


def distance_bins(frames):
    """AUPRC within distance bins; bar = seed mean, whisker = seed range, dashed line = random ranking."""
    fig, axes = plt.subplots(1, len(BINS), figsize=(9.5, 4.4), facecolor=SURFACE, sharey=True)
    for ax, (name, lo, hi) in zip(axes, BINS):
        _style(ax)
        ax.spines["left"].set_color(AXIS)
        ax.spines["bottom"].set_color(AXIS)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        subsets = [f[(f.distanceToTSS.abs() >= lo) & (f.distanceToTSS.abs() < hi)] for f in frames]
        values = np.array([[average_precision_score(s.label, s[m]) for s in subsets] for m in BAR_MODELS])
        x, mean = np.arange(len(BAR_MODELS)), values.mean(1)
        ax.bar(x, mean, width=0.68, color=[COLOR[m] for m in BAR_MODELS], edgecolor=SURFACE, lw=2, zorder=2)
        varies = values.max(1) > values.min(1)
        ax.vlines(x[varies], values.min(1)[varies], values.max(1)[varies], color=INK, lw=1.2, zorder=3)
        for xi, v, top in zip(x, mean, values.max(1)):
            ax.text(xi, top + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK_2)
        ax.axhline(subsets[0].label.mean(), color=INK_2, lw=1, ls=(0, (3, 2)), zorder=4)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_xticks(x, list(BAR_MODELS.values()), fontsize=8.5)
        ax.set_title(name, loc="left", fontsize=11, color=INK, fontweight="semibold", pad=18)
        ax.text(0, 1.02, f"{int(subsets[0].label.sum())} positives / {len(subsets[0]):,} pairs",
                transform=ax.transAxes, fontsize=8.5, color=INK_2)
    axes[0].set_ylabel("AUPRC", fontsize=9.5, color=INK_2)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.1, wspace=0.28)
    return fig


def myc_case_study(frames, data_dir="data/processed", window=(127.60e6, 128.78e6), distance_bin=(100e3, 1e6)):
    """Top: the MYC promoter's Hi-C edges (width = raw contact; black = validated enhancers at 100 kb-1 Mb), an ATAC
    track and the CRISPR-tested elements. Bottom left: rank of MYC's validated enhancers among all pairs at
    100 kb-1 Mb for ABC, 3b and the full model. Bottom right: AUPRC at 100 kb-1 Mb with and without MYC."""
    data_dir = Path(data_dir)
    nodes = pd.read_parquet(data_dir / "nodes.parquet", columns=["chrom", "center", "log_atac"])
    contacts = pd.read_parquet(data_dir / "hic").set_index(["chrom", "bin1", "bin2"]).observed
    edges = pd.read_parquet(data_dir / "edges.parquet")
    center = nodes.center.to_numpy() / 1e6
    columns = {"full": "attention_distance_re2g", "no_walks": "endpoints_distance_re2g", "abc": "abc"}
    frames = [f.set_index("row_id") for f in frames]
    myc = frames[0][frames[0].gene == "MYC"]
    promoter, tss = int(myc.gene_node.iloc[0]), myc.tss.iloc[0] / 1e6
    bins = [f[(f.distanceToTSS.abs() >= distance_bin[0]) & (f.distanceToTSS.abs() < distance_bin[1])] for f in frames]
    targets = bins[0][(bins[0].gene == "MYC") & (bins[0].label == 1)].sort_values("distanceToTSS").index
    top = {k: np.mean([b[c].rank(ascending=False, pct=True).loc[targets] for b in bins], 0) * 100
           for k, c in columns.items()}

    fig = plt.figure(figsize=(11, 7.4), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.45, 1], hspace=0.42, wspace=0.32,
                            left=0.07, right=0.98, top=0.93, bottom=0.09)

    # Locus: arcs for the MYC promoter's Hi-C edges, an ATAC track and the tested elements.
    top_grid = grid[0, :].subgridspec(2, 1, height_ratios=[1, 0.34], hspace=0.06)
    ax = fig.add_subplot(top_grid[0])
    _style(ax)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelbottom=False)
    hic = edges[(edges.type == 1) & ((edges.u == promoter) | (edges.v == promoter))]
    partners = np.where(hic.u == promoter, hic.v, hic.u)
    partners = partners[(center[partners] >= window[0] / 1e6) & (center[partners] <= window[1] / 1e6)]
    tss_bin = int(tss * 1e6) // 5000 * 5000
    partner_bins = (nodes.center.to_numpy()[partners] // 5000 * 5000).astype(int)
    contact = np.log1p(contacts.reindex(pd.MultiIndex.from_arrays(
        [["chr8"] * len(partners), np.minimum(tss_bin, partner_bins), np.maximum(tss_bin, partner_bins)]))
        .fillna(0).to_numpy())
    targets_nodes = set(myc.loc[targets, "elem_node"])
    t = np.linspace(0, 1, 80)
    span_max = np.abs(center[partners] - tss).max()
    for node, c in sorted(zip(partners, contact), key=lambda nc: nc[0] in targets_nodes):   # validated arcs on top
        x1, hit = center[node], node in targets_nodes
        ax.plot(tss + (x1 - tss) * t, abs(x1 - tss) / span_max * np.sin(np.pi * t), color=INK if hit else AXIS,
                lw=0.5 + 3.0 * (c - contact.min()) / np.ptp(contact), zorder=3 if hit else 1, solid_capstyle="round")
    ax.axvspan(tss + distance_bin[0] / 1e6, tss + distance_bin[1] / 1e6, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(tss + 0.55, 1.06, "100 kb–1 Mb from MYC", ha="center", fontsize=9, color=INK_2)
    ax.plot([tss], [0], marker="v", color=INK, ms=8, zorder=6, clip_on=False)
    ax.text(tss - 0.02, 0.06, "MYC", ha="right", fontsize=10, color=INK, fontweight="semibold")
    ax.set_xlim(window[0] / 1e6, window[1] / 1e6)
    ax.set_ylim(0, 1.16)
    ax.set_title(f"The MYC promoter is a Hi-C hub ({len(hic)} edges, top 1% of nodes)", loc="left",
                 fontsize=11, color=INK, fontweight="semibold")
    ax.legend(handles=[Line2D([], [], color=AXIS, lw=0.8, label="weaker Hi-C contact"),
                       Line2D([], [], color=AXIS, lw=3.2, label="stronger Hi-C contact"),
                       Line2D([], [], color=INK, lw=2, label="to a validated enhancer"),
                       Line2D([], [], ls="", marker="o", ms=6, color=INK, label="CRISPR positive"),
                       Line2D([], [], ls="", marker="o", ms=5, markerfacecolor=SURFACE, markeredgecolor=MUTED,
                              label="CRISPR negative")],
              loc="upper right", bbox_to_anchor=(1.0, 1.04), frameon=False, fontsize=8.5, labelcolor=INK_2,
              title="Hi-C edges from MYC", title_fontsize=8.5, alignment="left")

    track = fig.add_subplot(top_grid[1], sharex=ax)
    _style(track)
    track.spines["left"].set_visible(False)
    on = ((nodes.chrom == "chr8") & (nodes.center >= window[0]) & (nodes.center <= window[1])).to_numpy()
    validated = np.isin(np.arange(len(nodes)), list(targets_nodes))
    atac = nodes.log_atac.to_numpy()
    track.vlines(center[on & ~validated], 0, atac[on & ~validated], color=AXIS, lw=0.8)
    track.vlines(center[on & validated], 0, atac[on & validated], color=INK, lw=1.8, zorder=3)
    tested = myc[(myc.elem_node >= 0) & (myc.center >= window[0]) & (myc.center <= window[1])]
    neg, pos = tested[tested.label == 0], tested[tested.label == 1]
    low = -0.32 * atac[on].max()
    track.scatter(neg.center / 1e6, np.full(len(neg), low), s=18, facecolor=SURFACE, edgecolor=MUTED, lw=1, zorder=4,
                  clip_on=False)
    track.scatter(pos.center / 1e6, np.full(len(pos), low), s=50, color=INK, edgecolor=SURFACE, lw=1.4, zorder=5,
                  clip_on=False)
    track.set_ylim(low * 1.6, atac[on].max() * 1.05)
    track.set_yticks([])
    track.text(window[0] / 1e6, atac[on].max() * 0.95, "ATAC", fontsize=8.5, color=INK_2, va="top")
    track.set_xlabel("chr8 position (Mb, hg38)", fontsize=9.5, color=INK_2)

    # Ranks of MYC's validated enhancers among all pairs in the bin.
    ax = fig.add_subplot(grid[1, 0])
    _style(ax)
    y = np.arange(len(targets))[::-1]
    for yi, a, b in zip(y, top["no_walks"], top["full"]):
        ax.plot([a, b], [yi, yi], color=AXIS, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(top["abc"], y, marker="|", s=160, color=INK_2, lw=1.5, zorder=2, label="ABC")
    ax.scatter(top["no_walks"], y, s=70, color=NO_WALKS, edgecolor=SURFACE, lw=2, zorder=3, label="3b  no walks")
    ax.scatter(top["full"], y, s=70, color=FULL, edgecolor=SURFACE, lw=2, zorder=4, label="5  full model")
    ax.set_xscale("log")
    ax.set_xlim(12, 0.15)
    ax.set_xticks([10, 5, 2, 1, 0.5, 0.2], ["10%", "5%", "2%", "1%", "0.5%", "0.2%"])
    ax.set_yticks(y, [f"+{d / 1e3:.0f} kb" for d in myc.loc[targets, "distanceToTSS"]])
    ax.set_ylim(-0.6, len(targets) + 0.5)
    ax.set_xlabel(f"Rank among {len(bins[0]):,} pairs at 100 kb–1 Mb (top %)", fontsize=9, color=INK_2)
    ax.set_title("MYC's validated enhancers: rank by model", loc="left", fontsize=11, color=INK,
                 fontweight="semibold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2, handletextpad=0.3, ncol=3,
              columnspacing=1.2)

    # AUPRC in the bin with and without MYC.
    ax = fig.add_subplot(grid[1, 1])
    _style(ax)
    groups = [("All genes", lambda b: b), ("Without MYC", lambda b: b[b.gene != "MYC"])]
    width = 0.26
    series = [("abc", INK_2, "ABC"), ("no_walks", NO_WALKS, "3b  no walks"), ("full", FULL, "5  full model")]
    for i, (_, select) in enumerate(groups):
        for j, (key, color, label) in enumerate(series):
            values = [average_precision_score(select(b).label, select(b)[columns[key]]) for b in bins]
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, np.mean(values), width, color=color, zorder=2, label=label if i == 0 else None)
            ax.vlines(x, min(values), max(values), color=INK, lw=1.2, zorder=3)
            ax.text(x, max(values) + 0.008, f"{np.mean(values):.3f}", ha="center", va="bottom", fontsize=8.5,
                    color=INK_2)
    ax.set_xticks([0, 1], [g[0] for g in groups], fontsize=9.5)
    ax.set_ylim(0, 0.45)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("AUPRC", fontsize=9.5, color=INK_2)
    ax.set_title("AUPRC at 100 kb–1 Mb, with and without MYC", loc="left", fontsize=11, color=INK,
                 fontweight="semibold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2, ncol=3, handlelength=1.2,
              columnspacing=1.0)
    return fig


def save(fig, path):
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)

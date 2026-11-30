"""Case study: MYC at long range (100 kb-1 Mb), full model (row 5) vs rE2G-like + HyenaDNA without walks (row 3b).

A: the MYC neighbourhood; arcs are the MYC promoter's Hi-C edges (width = raw Hi-C contact with the MYC TSS bin;
   black = validated enhancers in the bin), with an ATAC track below (tick height = element log RPM) and the
   CRISPR-tested elements (filled = positive). Contact and ATAC are the two factors ABC multiplies.
B: rank of each MYC positive in 100 kb-1 Mb among all covered pairs in that bin (seed mean), 3b -> full model (5); ABC tick.
C: AUPRC in the 100 kb-1 Mb bin for ABC, 3b and the full model (5), with all genes and with MYC's pairs removed
   (seed mean, whisker = seed range).
Usage: python figures/myc_case_study.py [--data-dir data/processed] [--runs runs/final] [--out figures/myc_case_study]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FULL, NO_WALKS = "#2a78d6", "#eb6834"          # same slots as figures/results_figures.py (rows 5 and 3b)
COLUMNS = {"full": "attention_distance_re2g", "no_walks": "endpoints_distance_re2g", "abc": "abc"}
WINDOW = (127.60e6, 128.78e6)   # MYC TSS (127.74 Mb) to just past 1 Mb downstream
BIN = (100e3, 1e6)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(direction="out", length=4, width=0.8, color=INK_2, labelcolor=INK_2, labelsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--runs", type=Path, default=Path("runs/final"))
    parser.add_argument("--out", type=Path, default=Path("figures/myc_case_study"))
    args = parser.parse_args()
    nodes = pd.read_parquet(args.data_dir / "nodes.parquet", columns=["chrom", "center", "log_atac"])
    contacts = pd.read_parquet(args.data_dir / "hic").set_index(["chrom", "bin1", "bin2"]).observed
    edges = pd.read_parquet(args.data_dir / "edges.parquet")
    center = nodes.center.to_numpy() / 1e6
    frames = []
    for seed in range(3):
        f = pd.read_parquet(args.runs / f"evaluation-s{seed}" / "predictions.parquet")
        frames.append(f[(f.elem_node >= 0) & (f.gene_node >= 0)].set_index("row_id"))
    myc = frames[0][frames[0].gene == "MYC"]
    promoter, tss = int(myc.gene_node.iloc[0]), myc.tss.iloc[0] / 1e6
    in_bin = lambda f: f[(f.distanceToTSS.abs() >= BIN[0]) & (f.distanceToTSS.abs() < BIN[1])]
    bins = [in_bin(f) for f in frames]
    targets = bins[0][(bins[0].gene == "MYC") & (bins[0].label == 1)].sort_values("distanceToTSS").index
    top = {k: np.mean([b[c].rank(ascending=False, pct=True).loc[targets] for b in bins], 0) * 100
           for k, c in COLUMNS.items()}

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})
    fig = plt.figure(figsize=(11, 7.4), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1.45, 1], hspace=0.42, wspace=0.32,
                            left=0.07, right=0.98, top=0.93, bottom=0.09)

    # A: MYC promoter's Hi-C edges as arcs over the locus, with an ATAC track and the tested elements below.
    top_grid = grid[0, :].subgridspec(2, 1, height_ratios=[1, 0.34], hspace=0.06)
    ax = fig.add_subplot(top_grid[0])
    style(ax)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, labelbottom=False)
    hic = edges[(edges.type == 1) & ((edges.u == promoter) | (edges.v == promoter))]
    partners = np.where(hic.u == promoter, hic.v, hic.u)
    partners = partners[(center[partners] >= WINDOW[0] / 1e6) & (center[partners] <= WINDOW[1] / 1e6)]
    # Raw contact between the MYC TSS bin and each partner's bin (what ABC uses).
    tss_bin = int(tss * 1e6) // 5000 * 5000
    partner_bins = (nodes.center.to_numpy()[partners] // 5000 * 5000).astype(int)
    contact = np.log1p(contacts.reindex(pd.MultiIndex.from_arrays(
        [["chr8"] * len(partners), np.minimum(tss_bin, partner_bins), np.maximum(tss_bin, partner_bins)])).fillna(0).to_numpy())
    targets_nodes = set(myc.loc[targets, "elem_node"])
    t = np.linspace(0, 1, 80)
    span_max = np.abs(center[partners] - tss).max()
    for node, c in sorted(zip(partners, contact), key=lambda nc: nc[0] in targets_nodes):   # validated arcs on top
        x1, hit = center[node], node in targets_nodes
        ax.plot(tss + (x1 - tss) * t, abs(x1 - tss) / span_max * np.sin(np.pi * t), color=INK if hit else AXIS,
                lw=0.5 + 3.0 * (c - contact.min()) / np.ptp(contact), zorder=3 if hit else 1, solid_capstyle="round")
    ax.axvspan(tss + BIN[0] / 1e6, tss + BIN[1] / 1e6, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(tss + 0.55, 1.06, "100 kb–1 Mb from MYC", ha="center", fontsize=9, color=INK_2)
    ax.plot([tss], [0], marker="v", color=INK, ms=8, zorder=6, clip_on=False)
    ax.text(tss - 0.02, 0.06, "MYC", ha="right", fontsize=10, color=INK, fontweight="semibold")
    ax.set_xlim(WINDOW[0] / 1e6, WINDOW[1] / 1e6)
    ax.set_ylim(0, 1.16)
    ax.set_title(f"The MYC promoter is a Hi-C hub ({len(hic)} edges, top 1% of nodes)", loc="left",
                 fontsize=11, color=INK, fontweight="semibold")
    ax.legend(handles=[Line2D([], [], color=AXIS, lw=0.8, label="weaker Hi-C contact"),
                       Line2D([], [], color=AXIS, lw=3.2, label="stronger Hi-C contact"),
                       Line2D([], [], color=INK, lw=2, label="to a validated enhancer"),
                       Line2D([], [], ls="", marker="o", ms=6, color=INK, label="CRISPR positive"),
                       Line2D([], [], ls="", marker="o", ms=5, markerfacecolor=SURFACE, markeredgecolor=MUTED,
                              label="CRISPR negative")],
              loc="upper right", bbox_to_anchor=(1.0, 1.04), frameon=False, fontsize=8.5, labelcolor=INK_2, ncol=1,
              title="Hi-C edges from MYC", title_fontsize=8.5, alignment="left")

    track = fig.add_subplot(top_grid[1], sharex=ax)
    style(track)
    track.spines["left"].set_visible(False)
    on = ((nodes.chrom == "chr8") & (nodes.center >= WINDOW[0]) & (nodes.center <= WINDOW[1])).to_numpy()
    validated = np.isin(np.arange(len(nodes)), list(targets_nodes))
    atac = nodes.log_atac.to_numpy()
    track.vlines(center[on & ~validated], 0, atac[on & ~validated], color=AXIS, lw=0.8)
    track.vlines(center[on & validated], 0, atac[on & validated], color=INK, lw=1.8, zorder=3)
    tested = myc[(myc.elem_node >= 0) & (myc.center >= WINDOW[0]) & (myc.center <= WINDOW[1])]
    neg, pos = tested[tested.label == 0], tested[tested.label == 1]
    low = -0.32 * atac[on].max()
    track.scatter(neg.center / 1e6, np.full(len(neg), low), s=18, facecolor=SURFACE, edgecolor=MUTED, lw=1, zorder=4,
                  clip_on=False)
    track.scatter(pos.center / 1e6, np.full(len(pos), low), s=50, color=INK, edgecolor=SURFACE, lw=1.4, zorder=5,
                  clip_on=False)
    track.set_ylim(low * 1.6, atac[on].max() * 1.05)
    track.set_yticks([])
    track.text(WINDOW[0] / 1e6, atac[on].max() * 0.95, "ATAC", fontsize=8.5, color=INK_2, va="top")
    track.set_xlabel("chr8 position (Mb, hg38)", fontsize=9.5, color=INK_2)

    # B: dumbbells of rank (top %) among all pairs in the bin.
    ax = fig.add_subplot(grid[1, 0])
    style(ax)
    labels = [f"+{d / 1e3:.0f} kb" for d in myc.loc[targets, "distanceToTSS"]]
    y = np.arange(len(targets))[::-1]
    for yi, a, b in zip(y, top["no_walks"], top["full"]):
        ax.plot([a, b], [yi, yi], color=AXIS, lw=2, zorder=1, solid_capstyle="round")
    ax.scatter(top["abc"], y, marker="|", s=160, color=INK_2, lw=1.5, zorder=2, label="ABC")
    ax.scatter(top["no_walks"], y, s=70, color=NO_WALKS, edgecolor=SURFACE, lw=2, zorder=3, label="3b  no walks")
    ax.scatter(top["full"], y, s=70, color=FULL, edgecolor=SURFACE, lw=2, zorder=4, label="5  full model")
    ax.set_xscale("log")
    ax.set_xlim(12, 0.15)
    ax.set_xticks([10, 5, 2, 1, 0.5, 0.2])
    ax.set_xticklabels(["10%", "5%", "2%", "1%", "0.5%", "0.2%"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(targets) + 0.5)
    ax.set_xlabel(f"Rank among {len(bins[0]):,} pairs at 100 kb–1 Mb (top %)",
                  fontsize=9, color=INK_2)
    ax.set_title("MYC's validated enhancers: rank by model", loc="left", fontsize=11, color=INK,
                 fontweight="semibold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2, handletextpad=0.3, ncol=3,
              columnspacing=1.2)

    # C: bin AUPRC with and without MYC.
    ax = fig.add_subplot(grid[1, 1])
    style(ax)
    groups = [("All genes", lambda b: b), ("Without MYC", lambda b: b[b.gene != "MYC"])]
    width = 0.26
    series = [("abc", INK_2, "ABC"), ("no_walks", NO_WALKS, "3b  no walks"), ("full", FULL, "5  full model")]
    for i, (name, select) in enumerate(groups):
        for j, (key, color, label) in enumerate(series):
            values = [average_precision_score(select(b).label, select(b)[COLUMNS[key]]) for b in bins]
            x = i + (j - 1) * (width + 0.03)
            ax.bar(x, np.mean(values), width, color=color, zorder=2, label=label if i == 0 else None)
            ax.vlines(x, min(values), max(values), color=INK, lw=1.2, zorder=3)
            ax.text(x, max(values) + 0.008, f"{np.mean(values):.3f}", ha="center", va="bottom", fontsize=8.5,
                    color=INK_2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
    ax.set_ylim(0, 0.4)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("AUPRC", fontsize=9.5, color=INK_2)
    ax.set_title("AUPRC at 100 kb–1 Mb, with and without MYC", loc="left", fontsize=11, color=INK,
                 fontweight="semibold")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2, ncol=3, handlelength=1.2,
              columnspacing=1.0)
    ax.set_ylim(0, 0.45)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".png"]:
        fig.savefig(args.out.with_suffix(suffix), dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.2)
    print(f"wrote {args.out}.png")
    print("top % (seed mean):", {k: np.round(v, 2).tolist() for k, v in top.items()})


if __name__ == "__main__":
    main()

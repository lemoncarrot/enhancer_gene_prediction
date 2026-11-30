"""Non-learned baselines: genomic distance (row 1) and an ABC-style score (row 2)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

BIN_SIZE = 5_000   # resolution of the cached Hi-C contacts


def raw_contact(pairs, contacts):
    """SCALE-normalized observed Hi-C contact between each pair's element bin and TSS bin (0 if no record)."""
    a, b = pairs.center // BIN_SIZE * BIN_SIZE, pairs.tss // BIN_SIZE * BIN_SIZE
    index = pd.MultiIndex.from_arrays([pairs.chrom, np.minimum(a, b), np.maximum(a, b)])
    return contacts.set_index(["chrom", "bin1", "bin2"]).observed.reindex(index).fillna(0).to_numpy()


def abc_score(pairs, nodes, hic):
    """ABC share: element activity x contact with the TSS, divided by the same product summed over every candidate
    element on the chromosome (activity = ATAC reads per million; contacts are cached within 5 Mb).
    Pairs whose element has no node score 0."""
    scores = np.zeros(len(pairs))
    activity = np.expm1(nodes.log_atac.to_numpy())
    node_bin = (nodes.center // BIN_SIZE).to_numpy()
    for chrom, group in pairs.groupby("chrom"):
        h = hic[hic.chrom == chrom]
        if h.empty:
            continue
        on = (nodes.chrom == chrom).to_numpy()
        size = int(max(h.bin2.max() // BIN_SIZE, group.tss.max() // BIN_SIZE, group.center.max() // BIN_SIZE,
                       node_bin[on].max())) + 1
        i, j = (h.bin1 // BIN_SIZE).to_numpy(), (h.bin2 // BIN_SIZE).to_numpy()
        off = i != j                                             # symmetrize without doubling the diagonal
        contact = coo_matrix((np.r_[h.observed, h.observed[off]], (np.r_[i, j[off]], np.r_[j, i[off]])),
                             shape=(size, size)).tocsr()
        unique, inverse = np.unique((group.tss // BIN_SIZE).to_numpy(), return_inverse=True)
        denominator = np.asarray(contact[unique][:, node_bin[on]] @ activity[on])[inverse]
        covered = (group.elem_node >= 0).to_numpy()
        numerator = np.zeros(len(group))
        numerator[covered] = activity[group.elem_node.to_numpy()[covered]] * group.hic_contact.to_numpy()[covered]
        scores[pairs.index.get_indexer(group.index)] = numerator / np.maximum(denominator, 1e-12)
    return scores


def baseline_scores(directory="data/processed"):
    """Benchmark rows (crispr.parquet order) with the two baseline scores: `distance` (closer = higher) and `abc`."""
    directory = Path(directory)
    pairs = pd.read_parquet(directory / "crispr.parquet").reset_index(drop=True)
    hic = pd.read_parquet(directory / "hic")
    nodes = pd.read_parquet(directory / "nodes.parquet", columns=["chrom", "center", "log_atac"])
    pairs["distance"] = -pairs.distanceToTSS.abs()
    pairs["hic_contact"] = raw_contact(pairs, hic)
    pairs["abc"] = abc_score(pairs, nodes, hic)
    return pairs

"""Non-learned baselines: genomic distance (row 1) and an ABC-style score (row 2).

ABC's denominator is one round of PyG message passing on the Hi-C contact graph, whose nodes are 5 kb bins (all
chromosomes at once) and whose edge weights are the observed contacts: every bin sends the summed ATAC activity of its
candidate elements, weighted by contact, to the bins it touches."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter, to_undirected

BIN_SIZE = 5_000   # resolution of the cached Hi-C contacts


def raw_contact(pairs, contacts):
    """SCALE-normalized observed Hi-C contact between each pair's element bin and TSS bin (0 if no record)."""
    a, b = pairs.center // BIN_SIZE * BIN_SIZE, pairs.tss // BIN_SIZE * BIN_SIZE
    index = pd.MultiIndex.from_arrays([pairs.chrom, np.minimum(a, b), np.maximum(a, b)])
    return contacts.set_index(["chrom", "bin1", "bin2"]).observed.reindex(index).fillna(0).to_numpy()


class ContactSum(MessagePassing):
    """out[b] = sum over bins b' in contact with b of contact(b, b') * x[b']   (sum aggregation, weighted messages)."""
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index, contact):
        return self.propagate(edge_index, x=x, contact=contact)

    def message(self, x_j, contact):
        return contact.unsqueeze(-1) * x_j


def contact_graph(hic, chrom_ids, n_bins):
    """Undirected Hi-C bin graph over all chromosomes: global bin id = chromosome index * n_bins + bin."""
    offset = hic.chrom.map(chrom_ids).to_numpy() * n_bins
    edge_index = torch.as_tensor(np.stack([offset + hic.bin1.to_numpy() // BIN_SIZE,
                                           offset + hic.bin2.to_numpy() // BIN_SIZE]))
    contact = torch.as_tensor(hic.observed.to_numpy(), dtype=torch.float64)
    # Records hold bin1 <= bin2; "mean" keeps diagonal contacts (added twice by to_undirected) from doubling.
    return to_undirected(edge_index, contact, num_nodes=len(chrom_ids) * n_bins, reduce="mean")


def abc_score(pairs, nodes, hic):
    """ABC share: element activity x contact with the TSS, divided by the same product summed over every candidate
    element on the chromosome (activity = ATAC reads per million; contacts are cached within 5 Mb).
    Pairs whose element has no node score 0."""
    chroms = pd.unique(pd.concat([nodes.chrom, pairs.chrom, hic.chrom]))
    chrom_ids = {c: i for i, c in enumerate(chroms)}
    n_bins = int(max(hic.bin2.max(), pairs.tss.max(), pairs.center.max(), nodes.center.max()) // BIN_SIZE) + 1
    global_bin = lambda chrom, position: chrom.map(chrom_ids).to_numpy() * n_bins + position.to_numpy() // BIN_SIZE
    activity = np.expm1(nodes.log_atac.to_numpy())
    bin_activity = scatter(torch.as_tensor(activity), torch.as_tensor(global_bin(nodes.chrom, nodes.center)),
                           dim_size=len(chroms) * n_bins, reduce="sum")      # summed activity of each bin's elements
    edge_index, contact = contact_graph(hic, chrom_ids, n_bins)
    denominator = ContactSum()(bin_activity.unsqueeze(-1), edge_index, contact).squeeze(-1).numpy()
    denominator = denominator[global_bin(pairs.chrom, pairs.tss)]
    covered = (pairs.elem_node >= 0).to_numpy()
    numerator = np.zeros(len(pairs))
    numerator[covered] = activity[pairs.elem_node.to_numpy()[covered]] * pairs.hic_contact.to_numpy()[covered]
    return numerator / np.maximum(denominator, 1e-12)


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

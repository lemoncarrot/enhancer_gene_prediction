"""Data loading (one PyG `Data` object) and the models of the final comparison.

The task is link prediction on the regulatory-element graph: each CRISPR-tested enhancer-gene pair is a candidate
link (data.edge_label_index = [element node, promoter node], data.edge_label = regulated or not). Rows 3-6 all use the
same link scorer (PairModel) and differ only in how each end of a pair is embedded:
    3  pairwise   no embedding, only the head scalars (distance + rE2G-like features)
    4  endpoints  each end's own node features (HyenaDNA + ATAC), no walks
    5  attention  random-walk attention embedding, distance only
    6  attention  random-walk attention embedding + distance + rE2G-like features   (full model)
GNN baselines skip the walks and embed nodes by GraphSAGE message passing over the whole graph: "sage" with the
head scalars uses PairModel (same head as the full model); "sage" without them is SAGELinkModel, a dot-product decoder.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GraphSAGE
from torch_geometric.nn.aggr import MeanAggregation
from torch_geometric.nn.encoding import PositionalEncoding

from .baselines import abc_score, raw_contact
from .graph import HIC, WALK_FILE, load_graph, walk_anchors

RE2G_FEATURES = ["log_contact", "atac_elem", "atac_gene", "log_abc", "log_elements_between", "log_tss_between",
                 "log_nearby_elements", "log_nearby_atac"]


def chromosome_folds(benchmark, count=5):
    """Assign whole chromosomes to folds, largest first, each to the fold with the fewest pairs so far."""
    load, fold_of = np.zeros(count), {}
    for chrom, size in benchmark.chrom.value_counts().items():
        fold_of[chrom] = int(load.argmin())
        load[fold_of[chrom]] += size
    return fold_of


# ---------------------------------------------------------------- rE2G-like pair features

def re2g_features(directory, benchmark, pairs, nodes, nearby=10_000):
    """Eight hand-crafted scalars per pair (column order RE2G_FEATURES): log raw contact, log ATAC at the element and
    at the promoter, log ABC score, the number of candidate elements and of promoter nodes strictly between element
    and TSS, and the count and summed ATAC of other candidate elements within +-10 kb of the element."""
    hic = pd.read_parquet(directory / "hic")
    benchmark = benchmark.assign(hic_contact=raw_contact(benchmark, hic))
    abc = abc_score(benchmark, nodes, hic)[pairs.row_id.to_numpy()]
    atac = nodes.log_atac.to_numpy()
    activity, centers_all, promoter_all = np.expm1(atac), nodes.center.to_numpy(), nodes.is_promoter.to_numpy()
    counts = np.zeros((len(pairs), 4))
    for chrom, index in pairs.groupby("chrom").indices.items():
        ids = np.flatnonzero((nodes.chrom == chrom).to_numpy())
        ids = ids[np.argsort(centers_all[ids], kind="stable")]
        centers = centers_all[ids]
        cum_promoter = np.r_[0, np.cumsum(promoter_all[ids].astype(float))]
        cum_activity = np.r_[0, np.cumsum(activity[ids])]
        group = pairs.iloc[index]
        e, g, c = group.elem_node.to_numpy(), group.gene_node.to_numpy(), group.center.to_numpy()
        tss = group.tss.to_numpy()
        lo, hi = np.minimum(c, tss), np.maximum(c, tss)
        left, right = np.searchsorted(centers, lo, "right"), np.searchsorted(centers, hi, "left")
        inside = lambda node: ((np.searchsorted(centers, centers_all[node]) >= left)
                               & (np.searchsorted(centers, centers_all[node]) < right))
        between = right - left - inside(e) - (inside(g) & (g != e))          # endpoints themselves excluded
        tss_between = (cum_promoter[right] - cum_promoter[left] - (inside(e) & promoter_all[e])
                       - (inside(g) & (g != e) & promoter_all[g]))
        a, b = np.searchsorted(centers, c - nearby, "left"), np.searchsorted(centers, c + nearby, "right")
        near_self = np.abs(centers_all[e] - c) <= nearby
        counts[index] = np.column_stack([np.maximum(between, 0), np.maximum(tss_between, 0), b - a - near_self,
                                         cum_activity[b] - cum_activity[a] - near_self * activity[e]])
    contact = benchmark.hic_contact.to_numpy()[pairs.row_id.to_numpy()]
    return np.column_stack([np.log1p(contact), atac[pairs.elem_node], atac[pairs.gene_node], np.log(abc + 1e-3),
                            np.log1p(np.maximum(counts, 0))])


# ---------------------------------------------------------------- the dataset as one PyG Data object

def load_dataset(directory="data/processed", re2g=False, device="cpu", walks=WALK_FILE):
    """The graph (helpers.graph.load_graph) plus the walk cache and the benchmark pairs as link-prediction targets.

    Added attributes:
        walks [resample, anchor, walk, 65]       node ids of each anchor's walks
        walk_edges [resample, anchor, walk, 64]  edge index (into data.edge_index) of every step
        anchor [num_nodes]                       row of each node in walks, -1 if it is not an anchor
        edge_label_index [2, pairs]              element node and promoter node of each covered benchmark pair
        edge_label [pairs]                       1 if CRISPR found the element regulates the gene
        pair_distance [pairs]                    log(1 + |distance to TSS| / 1 kb)
        pair_features [pairs, 8 or 0]            rE2G-like features (if re2g)
        benchmark, pairs                         DataFrames: every CRISPR pair (with row_id) and the covered ones
    """
    directory = Path(directory)
    data = load_graph(directory)
    benchmark = pd.read_parquet(directory / "crispr.parquet").reset_index(drop=True)
    benchmark.insert(0, "row_id", np.arange(len(benchmark)))
    pairs = benchmark[(benchmark.elem_node >= 0) & (benchmark.gene_node >= 0)].reset_index(drop=True)
    anchors = walk_anchors(benchmark)
    with np.load(directory / walks) as cache:
        W, E = cache["arr_0"], cache["arr_1"]
    if W.shape[1] != len(anchors) or not np.all(W[0, :, :, 0] == anchors[:, None]):
        raise ValueError("Walk cache does not match the benchmark anchors")
    if not np.array_equal(data.edge_index[0].numpy()[E[0]], W[0, ..., :-1]):
        raise ValueError("Walk cache does not match this graph's edges")
    data.walks, data.walk_edges = torch.as_tensor(W, dtype=torch.long), torch.as_tensor(E, dtype=torch.long)
    data.anchor = torch.full((data.num_nodes,), -1, dtype=torch.long)
    data.anchor[anchors] = torch.arange(len(anchors))
    data.edge_label_index = torch.as_tensor(np.stack([pairs.elem_node.to_numpy(), pairs.gene_node.to_numpy()]))
    data.edge_label = torch.as_tensor(pairs.label.to_numpy(), dtype=torch.float32)
    data.pair_distance = torch.as_tensor(np.log1p(pairs.distanceToTSS.abs().to_numpy() / 1000), dtype=torch.float32)
    if re2g:
        nodes = pd.read_parquet(directory / "nodes.parquet", columns=["chrom", "center", "is_promoter", "log_atac"])
        extra = re2g_features(directory, benchmark, pairs, nodes)
    else:
        extra = np.zeros((len(pairs), 0))
    data.pair_features = torch.as_tensor(extra, dtype=torch.float32)
    data = data.to(device)
    data.benchmark, data.pairs = benchmark, pairs
    return data


# ---------------------------------------------------------------- encoders: node -> embedding

class Fourier(nn.Module):
    """Sinusoidal features of a scalar (PyG PositionalEncoding with 16 frequencies, periods 1-100) followed by a
    linear layer to d dims."""
    def __init__(self, d, n_freq=16, max_period=100.0):
        super().__init__()
        self.pe = PositionalEncoding(2 * n_freq)
        self.pe.frequency.copy_(2 * math.pi / max_period ** torch.linspace(0, 1, n_freq))
        self.lin = nn.Linear(2 * n_freq, d)

    def forward(self, x):
        return self.lin(self.pe(x.reshape(-1)).view(*x.shape, -1))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "freq" in state_dict:          # checkpoints written before the PyG rework
            state_dict[prefix + "pe.frequency"] = state_dict.pop(prefix + "freq")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class AttentionBlock(nn.Module):
    """Pre-norm transformer encoder layer: multi-head self-attention + feed-forward, no dropout."""
    def __init__(self, d, n_heads=4):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=0.0, activation="gelu",
                                                batch_first=True, norm_first=True)

    def forward(self, x):
        return self.layer(x)


def signed_log_jump(delta):
    """Genomic jump of a walk step: sign(delta) * log(1 + |delta| / 1 kb)."""
    return delta.float().sign() * torch.log1p(delta.float().abs() / 1e3)


class WalkEncoder(nn.Module):
    """Embed an anchor node from its random walks.

    Each walk of 65 nodes becomes 65 tokens: the node's projected features (data.x) + an embedding of the edge that led
    to it (data.edge_type, signed log genomic jump from data.pos, data.edge_log_oe on Hi-C steps) + a learned step
    position. Two self-attention blocks run over each walk separately; the output at the walk's first token (the
    anchor) is aggregated over the anchor's walks with a PyG aggregation (mean)."""
    def __init__(self, in_channels, walk_length, d=128, n_layers=2):
        super().__init__()
        self.node = nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, d))
        self.etype = nn.Embedding(3, d)        # 0 chain, 1 Hi-C, 2 the walk's start (no incoming edge)
        self.rho = Fourier(d)                  # signed log genomic jump
        self.rho_oe = Fourier(d)               # log O/E, Hi-C steps only
        self.pos = nn.Embedding(walk_length, d)
        self.layers = nn.ModuleList(AttentionBlock(d) for _ in range(n_layers))
        self.out = nn.LayerNorm(d)
        self.aggr = MeanAggregation()

    def forward(self, data, W, E):             # W [anchors, walks, 65] node ids, E [anchors, walks, 64] edge ids
        n_anchors, n_walks, length = W.shape
        start = lambda x, value: torch.cat([torch.full_like(x[..., :1], value), x], -1)   # token 0 = the anchor
        typ = start(data.edge_type[E], 2)
        jump = start(signed_log_jump(data.pos[W[..., 1:]] - data.pos[W[..., :-1]]), 0)
        oe = start(data.edge_log_oe[E], 0)
        edge = self.etype(typ) + self.rho(jump) + self.rho_oe(oe) * (typ == HIC).unsqueeze(-1)
        tokens = self.node(data.x[W]) + edge + self.pos.weight[:length]     # [anchors, walks, 65, d]
        h = tokens.view(n_anchors * n_walks, length, -1)                     # every walk is its own sequence
        for layer in self.layers:
            h = layer(h)
        walk_of = torch.arange(n_anchors, device=h.device).repeat_interleave(n_walks)
        return self.aggr(self.out(h[:, 0]), walk_of, dim_size=n_anchors)     # anchor token, averaged over walks


class SAGEEncoder(nn.Module):
    """GNN baseline encoder: GraphSAGE message passing over the whole element graph (chain + Hi-C edges, node features
    only), with the same input and output LayerNorms as the other encoders. Embeds every node at once."""
    def __init__(self, in_channels, d=128, n_layers=2):
        super().__init__()
        self.node = nn.LayerNorm(in_channels)
        self.gnn = GraphSAGE(in_channels, d, n_layers, aggr="mean")      # n_layers SAGEConv layers, ReLU between
        self.out = nn.LayerNorm(d)

    def forward(self, data):
        return self.out(self.gnn(self.node(data.x), data.edge_index))   # [num_nodes, d]


class EndpointEncoder(nn.Module):
    """No-walk control: the same input projection and output norm applied to the anchor node's own features."""
    def __init__(self, in_channels, d=128):
        super().__init__()
        self.node = nn.Sequential(nn.LayerNorm(in_channels), nn.Linear(in_channels, d))
        self.out = nn.LayerNorm(d)

    def forward(self, data, W, E):
        return self.out(self.node(data.x[W[:, 0, 0]]))


# ---------------------------------------------------------------- link scorer

class PairModel(nn.Module):
    """Score enhancer-gene links from [z_e, z_g, z_e * z_g, standardized scalars] with a small MLP.

    kind: "attention" (walk encoder), "endpoints" (node's own features), "sage" (GraphSAGE message passing, no walks)
    or "pairwise" (no embeddings, scalars only).
    Scalars are log distance (if `distance`) followed by the pair features; they are standardized with the training
    fold's mean and standard deviation (set_scalar_stats). `data` (load_dataset) only sets the input sizes."""
    def __init__(self, data, kind, d=128, n_layers=2, distance=True):
        super().__init__()
        self.use_distance, self.kind = distance, kind
        scalars = int(distance) + data.pair_features.shape[1]
        if kind == "pairwise":
            self.enc, width = None, 0
        else:
            in_channels = data.x.shape[1]
            self.enc = {"endpoints": lambda: EndpointEncoder(in_channels, d),
                        "sage": lambda: SAGEEncoder(in_channels, d, n_layers),
                        "attention": lambda: WalkEncoder(in_channels, data.walks.shape[-1], d, n_layers)}[kind]()
            width = 3 * d
        self.mlp = nn.Sequential(nn.Linear(width + scalars, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))
        self.register_buffer("scalar_mean", torch.zeros(scalars))
        self.register_buffer("scalar_std", torch.ones(scalars))

    def scalars(self, data, index):
        parts = ([data.pair_distance[index].unsqueeze(-1)] if self.use_distance else []) + \
                ([data.pair_features[index]] if data.pair_features.shape[1] else [])
        return torch.cat(parts, -1) if parts else None

    @torch.no_grad()
    def set_scalar_stats(self, data, index):
        values = self.scalars(data, index)
        if values is not None:
            self.scalar_mean.copy_(values.mean(0))
            self.scalar_std.copy_(values.std(0).clamp_min(1e-6))

    def forward(self, data, index, resample=0):
        """Logits for the links data.edge_label_index[:, index], embedding each end from walk resample `resample`."""
        features = []
        if self.kind == "sage":                                 # message passing embeds every node at once
            z = self.enc(data)
            ze, zg = z[data.edge_label_index[0, index]], z[data.edge_label_index[1, index]]
            features += [ze, zg, ze * zg]
        elif self.enc is not None:
            ends = data.edge_label_index[:, index]
            anchors, inv = torch.unique(data.anchor[ends.reshape(-1)], return_inverse=True)  # encode each anchor once
            z = self.enc(data, data.walks[resample, anchors], data.walk_edges[resample, anchors])
            ze, zg = z[inv[:ends.shape[1]]], z[inv[ends.shape[1]:]]
            features += [ze, zg, ze * zg]
        scalars = self.scalars(data, index)
        if scalars is not None:
            features.append((scalars - self.scalar_mean) / self.scalar_std)
        return self.mlp(torch.cat(features, -1)).squeeze(-1)


# ---------------------------------------------------------------- GNN baseline: GraphSAGE + dot product, no walks

class SAGELinkModel(nn.Module):
    """GraphSAGE over the full element graph (chain + Hi-C edges, node features only), then a dot-product decoder:
    logit(e, g) = <z_e, z_g>. Message passing uses no labels, so test-chromosome nodes can be embedded transductively;
    edges never cross chromosomes."""
    def __init__(self, data, d=128, n_layers=2):
        super().__init__()
        self.norm = nn.LayerNorm(data.x.shape[1])                       # ATAC and HyenaDNA have different scales
        self.gnn = GraphSAGE(data.x.shape[1], d, n_layers, aggr="mean")  # mean-aggregation SAGEConv layers, ReLU

    def encode(self, data):
        return self.gnn(self.norm(data.x), data.edge_index)             # [num_nodes, d]

    def decode(self, z, edge_label_index):
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(-1)

    def forward(self, data, index, resample=0):                         # `resample` unused: no walks
        return self.decode(self.encode(data), data.edge_label_index[:, index])

    def set_scalar_stats(self, data, index):                            # no scalar inputs
        pass

"""Data loading and the models of the final comparison.

Rows 3a-5 all use the same prediction head (PairModel) and differ only in how each end of a pair is embedded:
    3a  pairwise   no embedding, only the head scalars (distance + rE2G-like features)
    3b  endpoints  each end's own node features (HyenaDNA + ATAC), no walks
    4   attention  random-walk attention embedding, distance only
    5   attention  random-walk attention embedding + distance + rE2G-like features   (full model)
"""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .baselines import abc_score, raw_contact
from .preprocess import WALK_FILE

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


# ---------------------------------------------------------------- cached graph data

@dataclass
class GraphData:
    benchmark: pd.DataFrame    # every CRISPR pair, with row_id
    pairs: pd.DataFrame        # covered pairs: element and gene TSS both map to graph nodes
    X: torch.Tensor            # node features [nodes, 129] = [log ATAC, HyenaDNA embedding]
    CENTER: torch.Tensor       # node centers (bp)
    ETYPE: torch.Tensor        # type of each directed edge in sorted CSR order (0 chain, 1 Hi-C)
    LOGOE: torch.Tensor        # log O/E of each directed edge (0 for chain edges)
    walks: torch.Tensor        # [resample, anchor, walk, 65] node ids
    eidx: torch.Tensor         # [resample, anchor, walk, 64] CSR edge ids
    pe: torch.Tensor           # anchor index of each pair's enhancer
    pg: torch.Tensor           # anchor index of each pair's promoter
    distance: torch.Tensor     # log(1 + |distance to TSS| / 1 kb)
    labels: torch.Tensor
    pair_features: torch.Tensor   # [pairs, 8] rE2G-like features, or [pairs, 0]

    @classmethod
    def load(cls, directory="data/processed", re2g=False, device="cpu", walks=WALK_FILE):
        directory = Path(directory)
        nodes = pd.read_parquet(directory / "nodes.parquet")
        edges = pd.read_parquet(directory / "edges.parquet")
        benchmark = pd.read_parquet(directory / "crispr.parquet").reset_index(drop=True)
        benchmark.insert(0, "row_id", np.arange(len(benchmark)))
        pairs = benchmark[(benchmark.elem_node >= 0) & (benchmark.gene_node >= 0)].reset_index(drop=True)
        anchors = np.unique(np.r_[pairs.elem_node, pairs.gene_node])
        src, dst = np.r_[edges.u, edges.v], np.r_[edges.v, edges.u]
        order = np.lexsort((dst, src))                           # same CSR ordering the walk sampler used
        with np.load(directory / walks) as cache:
            W, E = cache["arr_0"], cache["arr_1"]
        if W.shape[1] != len(anchors) or not np.all(W[0, :, :, 0] == anchors[:, None]):
            raise ValueError("Walk cache does not match the benchmark anchors")
        if not np.array_equal(src[order][E[0]], W[0, ..., :-1]):
            raise ValueError("Walk cache does not match this graph's edges")
        X = np.column_stack([nodes.log_atac, np.stack(nodes.seq_emb.values)])
        distance = np.log1p(pairs.distanceToTSS.abs().to_numpy() / 1000)
        extra = re2g_features(directory, benchmark, pairs, nodes) if re2g else np.zeros((len(pairs), 0))
        t = lambda a, dtype=None: torch.as_tensor(a, dtype=dtype, device=device)
        return cls(benchmark, pairs, t(X, torch.float32), t(nodes.center.values),
                   t(np.r_[edges.type, edges.type][order], torch.long),
                   t(np.nan_to_num(np.log(np.r_[edges.oe, edges.oe][order])), torch.float32),
                   t(W, torch.long), t(E, torch.long),
                   t(np.searchsorted(anchors, pairs.elem_node), torch.long),
                   t(np.searchsorted(anchors, pairs.gene_node), torch.long),
                   t(distance, torch.float32), t(pairs.label.values, torch.float32), t(extra, torch.float32))


# ---------------------------------------------------------------- encoders

class Fourier(nn.Module):
    """Sinusoidal features of a scalar (16 frequencies, periods 1-100) followed by a linear layer to d dims."""
    def __init__(self, d, n_freq=16, max_period=100.0):
        super().__init__()
        self.register_buffer("freq", 2 * math.pi / max_period ** torch.linspace(0, 1, n_freq))
        self.lin = nn.Linear(2 * n_freq, d)

    def forward(self, x):
        angle = x.unsqueeze(-1) * self.freq
        return self.lin(torch.cat([angle.sin(), angle.cos()], -1))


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

    Each walk of 65 nodes becomes 65 tokens: the node's projected features + an embedding of the edge that led to it
    (edge type, signed log jump, log O/E on Hi-C steps) + a learned step position. Two self-attention blocks run over
    each walk separately; the output at the walk's first token (the anchor) is averaged over the anchor's walks."""
    def __init__(self, data, d=128, n_layers=2):
        super().__init__()
        self.data = data
        self.node = nn.Sequential(nn.LayerNorm(data.X.shape[1]), nn.Linear(data.X.shape[1], d))
        self.etype = nn.Embedding(3, d)        # 0 chain, 1 Hi-C, 2 the walk's start (no incoming edge)
        self.rho = Fourier(d)                  # signed log genomic jump
        self.rho_oe = Fourier(d)               # log O/E, Hi-C steps only
        self.pos = nn.Embedding(data.walks.shape[-1], d)
        self.layers = nn.ModuleList(AttentionBlock(d) for _ in range(n_layers))
        self.out = nn.LayerNorm(d)

    def forward(self, W, E):                   # W [anchors, walks, 65] node ids, E [anchors, walks, 64] edge ids
        X, center, etype, logoe = self.data.X, self.data.CENTER, self.data.ETYPE, self.data.LOGOE
        n_anchors, n_walks, length = W.shape
        start = lambda x, value: torch.cat([torch.full_like(x[..., :1], value), x], -1)   # token 0 = the anchor
        typ = start(etype[E], 2)
        jump = start(signed_log_jump(center[W[..., 1:]] - center[W[..., :-1]]), 0)
        oe = start(logoe[E], 0)
        edge = self.etype(typ) + self.rho(jump) + self.rho_oe(oe) * (typ == 1).unsqueeze(-1)
        tokens = self.node(X[W]) + edge + self.pos.weight[:length]          # [anchors, walks, 65, d]
        h = tokens.view(n_anchors * n_walks, length, -1)                     # every walk is its own sequence
        for layer in self.layers:
            h = layer(h)
        return self.out(h[:, 0]).view(n_anchors, n_walks, -1).mean(1)        # anchor token, averaged over walks


class EndpointEncoder(nn.Module):
    """No-walk control: the same input projection and output norm applied to the anchor node's own features."""
    def __init__(self, data, d=128):
        super().__init__()
        self.data = data
        self.node = nn.Sequential(nn.LayerNorm(data.X.shape[1]), nn.Linear(data.X.shape[1], d))
        self.out = nn.LayerNorm(d)

    def forward(self, W, E):
        return self.out(self.node(self.data.X[W[:, 0, 0]]))


class PairModel(nn.Module):
    """Score an enhancer-gene pair from [z_e, z_g, z_e * z_g, standardized scalars] with a small MLP.

    kind: "attention" (walk encoder), "endpoints" (node's own features) or "pairwise" (no embeddings, scalars only).
    Scalars are log distance (if `distance`) followed by the pair features; they are standardized with the training
    fold's mean and standard deviation (set_scalar_stats)."""
    def __init__(self, data, kind, d=128, n_layers=2, distance=True):
        super().__init__()
        self.use_distance = distance
        scalars = int(distance) + data.pair_features.shape[1]
        if kind == "pairwise":
            self.enc, width = None, 0
        else:
            self.enc = EndpointEncoder(data, d) if kind == "endpoints" else WalkEncoder(data, d, n_layers)
            width = 3 * d
        self.mlp = nn.Sequential(nn.Linear(width + scalars, d), nn.GELU(), nn.Dropout(0.1), nn.Linear(d, 1))
        self.register_buffer("scalar_mean", torch.zeros(scalars))
        self.register_buffer("scalar_std", torch.ones(scalars))

    def scalars(self, distance, pair_features):
        parts = ([distance.unsqueeze(-1)] if self.use_distance else []) + \
                ([pair_features] if pair_features.shape[1] else [])
        return torch.cat(parts, -1) if parts else None

    @torch.no_grad()
    def set_scalar_stats(self, distance, pair_features):
        values = self.scalars(distance, pair_features)
        if values is not None:
            self.scalar_mean.copy_(values.mean(0))
            self.scalar_std.copy_(values.std(0).clamp_min(1e-6))

    def forward(self, W, E, pe, pg, distance, pair_features):
        features = []
        if self.enc is not None:
            anchors, inv = torch.unique(torch.cat([pe, pg]), return_inverse=True)   # encode each anchor once
            z = self.enc(W[anchors], E[anchors])
            ze, zg = z[inv[:len(pe)]], z[inv[len(pe):]]
            features += [ze, zg, ze * zg]
        scalars = self.scalars(distance, pair_features)
        if scalars is not None:
            features.append((scalars - self.scalar_mean) / self.scalar_std)
        return self.mlp(torch.cat(features, -1)).squeeze(-1)

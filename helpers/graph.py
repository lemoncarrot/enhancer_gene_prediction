"""The regulatory-element graph as a PyTorch Geometric `Data` object, and node2vec walks over it.

    nodes  = candidate regulatory elements (nodes.parquet), node features x = [log ATAC, HyenaDNA embedding]
    edges  = chain edges between genomic neighbours + Hi-C edges between non-adjacent nodes in strong contact

`build_edges` writes the undirected edge list (edges.parquet, one row per edge). `to_pyg` turns it into a `Data`
object whose `edge_index` holds both directions of every edge, sorted by (source, target) by `to_undirected`; the
walk cache stores positions in this edge order, so `data.edge_type[walk_edges]` gives the type of every step.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

BIN_SIZE = 5_000                                 # Hi-C resolution (bp)
TAU, MIN_OBS, OE_CAP = 3.0, 5.0, 100.0           # Hi-C edge: O/E >= 3 and >= 5 observed contacts; O/E capped at 100
CHAIN, HIC = 0, 1                                # edge types
WALK = dict(L=64, p=4.0, q=1.0, beta=5.0)        # 64 steps, node2vec return p / in-out q, chain-edge weight beta
N_WALKS, N_RESAMPLE = 8, 10                      # 8 walks per anchor, 10 independent resamples
N_CHUNKS = 64                                    # fixed work split, so walks do not depend on the CPU count
WALK_FILE = "walks_L64_p4.0_q1.0_b5.0_N8_R10.npz"


# ---------------------------------------------------------------- graph construction

def build_edges(nodes, hic):
    """Chain edges between neighbouring nodes; Hi-C edges between non-adjacent nodes whose bins have O/E >= 3 and
    >= 5 observed contacts. One row per undirected edge (u < v)."""
    node_bins = nodes[["chrom", "node_id"]].assign(bin=nodes.center // BIN_SIZE * BIN_SIZE)
    same_chrom = nodes.chrom.to_numpy()[1:] == nodes.chrom.to_numpy()[:-1]
    chain = pd.DataFrame({"u": nodes.node_id.to_numpy()[:-1][same_chrom], "v": nodes.node_id.to_numpy()[1:][same_chrom],
                          "type": CHAIN, "oe": np.nan})
    strong = hic[(hic.bin2 > hic.bin1) & (hic.oe >= TAU) & (hic.observed >= MIN_OBS)]
    pairs = (strong.merge(node_bins.rename(columns={"bin": "bin1", "node_id": "u"}))
                   .merge(node_bins.rename(columns={"bin": "bin2", "node_id": "v"})))
    pairs = pairs[pairs.v - pairs.u > 1]
    edges = pd.concat([chain, pd.DataFrame({"u": pairs.u, "v": pairs.v, "type": HIC, "oe": pairs.oe.clip(upper=OE_CAP)})],
                      ignore_index=True)
    centers = nodes.center.to_numpy()
    edges["dist"] = centers[edges.v] - centers[edges.u]
    return edges


def to_pyg(nodes, edges):
    """PyG graph of the candidate elements.

    Node attributes: pos (center, bp), is_promoter, chrom (index into CHROMS order of nodes.parquet) and, once the
    HyenaDNA embeddings exist, x = [log ATAC, 128-dim embedding]. Edge attributes, one per directed edge:
    edge_type (0 chain, 1 Hi-C), edge_oe (O/E, NaN on chain edges) and edge_log_oe (log O/E, 0 on chain edges)."""
    edge_index = torch.as_tensor(np.stack([edges.u.to_numpy(), edges.v.to_numpy()]), dtype=torch.long)
    attrs = [torch.as_tensor(edges.type.to_numpy(), dtype=torch.long),
             torch.as_tensor(edges.oe.to_numpy(), dtype=torch.float64)]
    edge_index, (edge_type, edge_oe) = to_undirected(edge_index, attrs, num_nodes=len(nodes))
    if edge_index.shape[1] != 2 * len(edges):
        raise ValueError("edges.parquet has duplicate edges")
    data = Data(num_nodes=len(nodes), edge_index=edge_index, edge_type=edge_type, edge_oe=edge_oe,
                edge_log_oe=torch.where(edge_type == HIC, edge_oe.log(), 0.0).float(),
                pos=torch.as_tensor(nodes.center.to_numpy()),
                is_promoter=torch.as_tensor(nodes.is_promoter.to_numpy()),
                chrom=torch.as_tensor(pd.factorize(nodes.chrom)[0]))
    if "seq_emb" in nodes:
        data.x = torch.as_tensor(node_features(nodes.log_atac, nodes.seq_emb), dtype=torch.float32)
    return data


def node_features(log_atac_values, sequence_embeddings):
    """The 129 features of each node: [log ATAC, 128-dim HyenaDNA embedding]."""
    return np.column_stack([log_atac_values, np.stack(sequence_embeddings)])


def load_graph(directory):
    """`to_pyg` on the cached nodes.parquet and edges.parquet (without reading the DNA sequences)."""
    names = pq.read_schema(directory / "nodes.parquet").names
    columns = [c for c in ["chrom", "center", "is_promoter", "log_atac", "seq_emb"] if c in names]
    nodes = pd.read_parquet(directory / "nodes.parquet", columns=columns)
    return to_pyg(nodes, pd.read_parquet(directory / "edges.parquet"))


# ---------------------------------------------------------------- node2vec walks

class WalkGraph:
    """CSR view of a PyG graph for the walk sampler: row pointers, neighbours and the unnormalized step weight of each
    directed edge (beta on chain edges, O/E on Hi-C edges), all in `data.edge_index` order."""
    def __init__(self, data, beta=WALK["beta"]):
        (rowptr, col), _ = EdgeIndex(data.edge_index, sparse_size=(data.num_nodes, data.num_nodes),
                                     sort_order="row").get_csr()
        self.rowptr, self.col = rowptr.numpy(), col.numpy()
        self.weight = np.where(data.edge_type.numpy() == CHAIN, beta, data.edge_oe.numpy())


def random_walk(graph, start, L=64, p=4.0, q=1.0, rng=None):
    """node2vec walk: step weight = the edge's weight (beta for chain edges, O/E for Hi-C edges), times 1/p to go
    back, 1 to a neighbour of the previous node, 1/q otherwise. Returns the visited nodes and the index (into
    data.edge_index) of each edge taken."""
    walk, edge_indices = [start], []
    for step in range(L):
        lo, hi = graph.rowptr[walk[-1]], graph.rowptr[walk[-1] + 1]
        neighbors, weights = graph.col[lo:hi], graph.weight[lo:hi]
        if step > 0:
            previous = walk[-2]
            previous_neighbors = graph.col[graph.rowptr[previous]:graph.rowptr[previous + 1]]
            weights = weights * np.where(neighbors == previous, 1 / p,
                                         np.where(np.isin(neighbors, previous_neighbors), 1.0, 1 / q))
        choice = lo + np.searchsorted(np.cumsum(weights), rng.random() * weights.sum(), side="right")
        walk.append(graph.col[choice])
        edge_indices.append(choice)
    return np.array(walk), np.array(edge_indices)


def _walk_chunk(task):
    graph, anchors, seed = task
    rng = np.random.default_rng(seed)
    settings = {k: v for k, v in WALK.items() if k != "beta"}
    return [[random_walk(graph, a, rng=rng, **settings) for _ in range(N_WALKS)] for a in anchors]


def sample_walks(data, anchors, seed=0, workers=None):
    """N_WALKS walks per anchor, resampled N_RESAMPLE times: node ids and edge indices, each of shape
    (resample, anchor, walk, step)."""
    graph = WalkGraph(data)
    chunks = np.array_split(np.tile(anchors, N_RESAMPLE), N_CHUNKS)
    seeds = np.random.SeedSequence(seed).spawn(N_CHUNKS)
    workers = workers or len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        results = [w for chunk in pool.map(_walk_chunk, [(graph, c, s) for c, s in zip(chunks, seeds)]) for w in chunk]
    shape = (N_RESAMPLE, len(anchors), N_WALKS, -1)
    node_walks = np.stack([[w for w, _ in walks] for walks in results]).astype(np.int32).reshape(shape)
    edge_walks = np.stack([[e for _, e in walks] for walks in results]).astype(np.int32).reshape(shape)
    return node_walks, edge_walks


def walk_anchors(crispr):
    """Every enhancer or promoter node of a covered benchmark pair, sorted."""
    pairs = crispr[(crispr.elem_node >= 0) & (crispr.gene_node >= 0)]
    return np.unique(np.r_[pairs.elem_node, pairs.gene_node])


def build_graph(out):
    """edges.parquet and the walk cache in `out` (each skipped if it exists)."""
    nodes, crispr = pd.read_parquet(out / "nodes.parquet"), pd.read_parquet(out / "crispr.parquet")
    if not (out / "edges.parquet").exists():
        build_edges(nodes, pd.read_parquet(out / "hic")).to_parquet(out / "edges.parquet")
    if not (out / WALK_FILE).exists():
        data = to_pyg(nodes, pd.read_parquet(out / "edges.parquet"))
        np.savez(out / WALK_FILE, *sample_walks(data, walk_anchors(crispr)))

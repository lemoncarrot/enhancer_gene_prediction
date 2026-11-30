"""Build the cached inputs in data/processed from the raw downloads (python -m helpers.download_data).

    python -m helpers.preprocess tables   # crispr.parquet, nodes.parquet (regions, ATAC, sequence)      CPU
    python -m helpers.preprocess hic      # hic/<chrom>.parquet, streamed from the remote ENCODE .hic     CPU + network
    python -m helpers.preprocess graph    # edges.parquet and the random-walk cache                       CPU
    python -m helpers.preprocess embed    # HyenaDNA sequence embeddings -> nodes.parquet seq_emb         GPU

Every stage skips outputs that already exist.
"""
import argparse
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

from .data_sources import HIC_URL, data_directory, processed_dir, raw_dir, raw_path

CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
BIN_SIZE = 5_000          # Hi-C resolution (bp)
MAX_DIST = 5_000_000      # keep Hi-C contacts within 5 Mb
WINDOW = 250              # candidate elements: ATAC summit +-250 bp, TSS +-250 bp

TAU, MIN_OBS, OE_CAP = 3.0, 5.0, 100.0           # Hi-C edge: O/E >= 3 and >= 5 observed contacts; O/E capped at 100
WALK = dict(L=64, p=4.0, q=1.0, beta=5.0)        # 64 steps, node2vec return p / in-out q, chain-edge weight beta
N_WALKS, N_RESAMPLE = 8, 10                      # 8 walks per anchor, 10 independent resamples
N_CHUNKS = 64                                    # fixed work split, so walks do not depend on the CPU count
WALK_FILE = "walks_L64_p4.0_q1.0_b5.0_N8_R10.npz"

HYENA = "LongSafari/hyenadna-tiny-1k-seqlen-hf"
HYENA_REVISION = "e8c1effa8673814e257e627d2e1eda9ea5a373f6"
MAX_BASES = 1024                                 # HyenaDNA-tiny context; longer nodes are center-cropped
BASE_TOKEN = {"A": 7, "C": 8, "G": 9, "T": 10, "N": 11}   # HyenaDNA character tokens (6 = unknown)


# ---------------------------------------------------------------- tables: genes, CRISPR pairs, candidate elements

def ranges(frame):
    import pyranges as pr
    return pr.PyRanges(frame.rename(columns={"chrom": "Chromosome", "start": "Start", "end": "End"}))


def frame(ranges_):
    return ranges_.df.rename(columns={"Chromosome": "chrom", "Start": "start", "End": "end"})


def load_genes(raw):
    genes = pd.read_csv(raw_path(raw, "genes"), sep="\t").rename(columns={"#chr": "chrom", "name": "gene"})
    genes = genes[genes.chrom.isin(CHROMS)].copy()
    genes["tss"] = np.where(genes.strand == "+", genes.start, genes.end - 1)
    return genes


def load_crispr(raw, genes):
    crispr = pd.read_csv(raw_path(raw, "crispr"), sep="\t").rename(columns={
        "chromStart": "start", "chromEnd": "end", "measuredGeneSymbol": "gene", "Regulated": "label"})
    crispr["tss"] = crispr.gene.map(genes.set_index("gene").tss)
    crispr["center"] = (crispr.start + crispr.end) // 2
    return crispr[["chrom", "start", "end", "center", "gene", "tss", "distanceToTSS", "label", "Dataset"]]


def candidate_elements(raw, genes):
    """ATAC summits +-250 bp and TSSs +-250 bp, merged, minus the ABC blocklist; sorted, with node ids."""
    import pyranges as pr
    blocklist = pd.read_csv(raw_path(raw, "blocklist"), sep="\t", header=None, usecols=[0, 1, 2],
                            names=["chrom", "start", "end"])
    peaks = pd.read_csv(raw_path(raw, "atac_peaks"), sep="\t", header=None, usecols=[0, 1, 9],
                        names=["chrom", "start", "summit"])
    peaks = peaks[peaks.chrom.isin(CHROMS)].copy()
    peaks["start"] = (peaks.start + peaks.summit - WINDOW).clip(lower=0)
    peaks["end"] = peaks.start + 2 * WINDOW
    peaks = peaks.drop_duplicates(["chrom", "start"])
    promoters = genes[["chrom", "tss"]].assign(start=genes.tss - WINDOW, end=genes.tss + WINDOW)
    promoter_ranges = ranges(promoters[["chrom", "start", "end"]])
    merged = pr.concat([ranges(peaks[["chrom", "start", "end"]]), promoter_ranges]).merge()
    nodes = frame(merged.overlap(ranges(blocklist), invert=True))

    nodes["chrom"] = pd.Categorical(nodes.chrom, categories=CHROMS, ordered=True)
    nodes = nodes.sort_values(["chrom", "start"], ignore_index=True)
    nodes["chrom"] = nodes.chrom.astype(str)
    nodes["node_id"] = nodes.index
    nodes["center"] = (nodes.start + nodes.end) // 2
    on_promoter = frame(ranges(nodes[["chrom", "start", "end", "node_id"]]).overlap(promoter_ranges)).node_id
    nodes["is_promoter"] = nodes.node_id.isin(on_promoter)
    return nodes


def log_atac(read_counts, total_reads):
    """Chromatin accessibility of each node: log(1 + ATAC reads per million mapped reads)."""
    return np.log1p(read_counts / total_reads * 1e6)


def count_atac(nodes, bam_paths):
    import pysam
    read_counts, total_reads = np.zeros(len(nodes), dtype=np.int64), 0
    for path in bam_paths:
        with pysam.AlignmentFile(str(path)) as bam:
            total_reads += sum(s.mapped for s in bam.get_index_statistics() if s.contig in CHROMS)
            for i, (chrom, start, end) in enumerate(zip(nodes.chrom, nodes.start, nodes.end)):
                read_counts[i] += bam.count(chrom, start, end)
    return log_atac(read_counts, total_reads)


def map_to_nodes(regions, nodes, largest_overlap=False):
    """One node id per region (the node with the largest overlap if requested), or -1 if no node overlaps."""
    hits = frame(ranges(regions.reset_index(names="pair_id")).join(
        ranges(nodes[["chrom", "start", "end", "node_id"]]), report_overlap=largest_overlap))
    if largest_overlap:
        hits = hits.sort_values("Overlap").drop_duplicates("pair_id", keep="last")
    return hits.set_index("pair_id").node_id.reindex(regions.index).fillna(-1).astype(int)


def build_tables(raw, out):
    import pyfaidx
    genes = load_genes(raw)
    crispr = load_crispr(raw, genes)
    nodes = candidate_elements(raw, genes)
    nodes["log_atac"] = count_atac(nodes, [raw_path(raw, "atac_bam_1"), raw_path(raw, "atac_bam_2")])
    genome = pyfaidx.Fasta(str(raw_path(raw, "genome_fasta")), as_raw=True, sequence_always_upper=True)
    nodes["sequence"] = [genome[c][s:e] for c, s, e in zip(nodes.chrom, nodes.start, nodes.end)]
    crispr["elem_node"] = map_to_nodes(crispr[["chrom", "start", "end"]], nodes, largest_overlap=True)
    crispr["gene_node"] = map_to_nodes(crispr[["chrom", "tss"]].rename(columns={"tss": "start"})
                                       .assign(end=lambda t: t.start + 1), nodes)
    crispr.to_parquet(out / "crispr.parquet")
    nodes.to_parquet(out / "nodes.parquet")
    print(f"{len(crispr):,} pairs ({int(crispr.label.sum())} positive), {len(nodes):,} nodes", flush=True)


# ---------------------------------------------------------------- Hi-C: SCALE-normalized contacts within 5 Mb

def fetch_chromosome(task):
    """Observed contacts and O/E for one chromosome, restricted to bins holding a node, element or TSS."""
    import hicstraw
    chrom, length, keep_bins, path = task
    hic = hicstraw.HiCFile(HIC_URL)
    observed = hic.getMatrixZoomData(chrom, chrom, "observed", "SCALE", "BP", BIN_SIZE)
    oe = hic.getMatrixZoomData(chrom, chrom, "oe", "SCALE", "BP", BIN_SIZE)
    oe.getRecords(0, BIN_SIZE, 0, BIN_SIZE)                      # initialize before asking for expected values
    expected = np.asarray(oe.getExpectedValues())                # E(d): mean contact at each distance d (in bins)
    if expected.size == 0:
        raise RuntimeError(f"{chrom}: incomplete remote read")
    blocks = []
    for start in range(0, length, MAX_DIST):
        records = observed.getRecords(start, min(start + MAX_DIST, length) - 1,
                                      start, min(start + 2 * MAX_DIST, length) - 1)
        v = np.array([(r.binX, r.binY, r.counts) for r in records], dtype=float).reshape(-1, 3)
        bin1, bin2 = np.minimum(v[:, 0], v[:, 1]).astype(int), np.maximum(v[:, 0], v[:, 1]).astype(int)
        keep = ((bin1 >= start) & (bin1 < start + MAX_DIST) & (bin2 - bin1 <= MAX_DIST)
                & np.isin(bin1, keep_bins) & np.isin(bin2, keep_bins))
        blocks.append(pd.DataFrame({"chrom": chrom, "bin1": bin1[keep], "bin2": bin2[keep], "observed": v[keep, 2]}))
    contacts = pd.concat(blocks, ignore_index=True).drop_duplicates(["bin1", "bin2"])
    contacts["oe"] = contacts.observed / expected[(contacts.bin2 - contacts.bin1) // BIN_SIZE]
    contacts.dropna().to_parquet(path, index=False)
    return chrom


def fetch_with_retry(task, tries=3):
    for attempt in range(1, tries + 1):
        try:
            return fetch_chromosome(task)
        except Exception as error:                                # transient remote failures
            print(f"{task[0]} attempt {attempt} failed: {error}", flush=True)
    raise RuntimeError(f"{task[0]}: failed after {tries} attempts")


def build_hic(out, workers=4):
    import hicstraw
    nodes, crispr = pd.read_parquet(out / "nodes.parquet"), pd.read_parquet(out / "crispr.parquet")
    positions = pd.concat([nodes[["chrom", "center"]].rename(columns={"center": "position"}),
                           crispr[["chrom", "center"]].rename(columns={"center": "position"}),
                           crispr[["chrom", "tss"]].rename(columns={"tss": "position"})], ignore_index=True)
    bins = (positions.position // BIN_SIZE * BIN_SIZE).groupby(positions.chrom).unique()
    lengths = {c.name: c.length for c in hicstraw.HiCFile(HIC_URL).getChromosomes()}
    (out / "hic").mkdir(exist_ok=True)
    for _ in range(5):                                            # a worker can die on a network error; retry the rest
        todo = [(c, lengths[c], bins[c], out / "hic" / f"{c}.parquet") for c in sorted(CHROMS, key=lengths.get,
                reverse=True) if not (out / "hic" / f"{c}.parquet").exists()]
        if not todo:
            return
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
                list(pool.map(fetch_with_retry, todo))
        except BrokenProcessPool:
            print("Hi-C worker crashed; restarting", flush=True)
    raise RuntimeError("Hi-C contacts still missing after 5 attempts")


# ---------------------------------------------------------------- graph: chain + Hi-C edges, node2vec walks

def build_edges(nodes, hic):
    """Chain edges between neighbouring nodes; Hi-C edges between non-adjacent nodes whose bins have O/E >= 3 and
    >= 5 observed contacts."""
    node_bins = nodes[["chrom", "node_id"]].assign(bin=nodes.center // BIN_SIZE * BIN_SIZE)
    same_chrom = nodes.chrom.to_numpy()[1:] == nodes.chrom.to_numpy()[:-1]
    chain = pd.DataFrame({"u": nodes.node_id.to_numpy()[:-1][same_chrom], "v": nodes.node_id.to_numpy()[1:][same_chrom],
                          "type": 0, "oe": np.nan})
    strong = hic[(hic.bin2 > hic.bin1) & (hic.oe >= TAU) & (hic.observed >= MIN_OBS)]
    pairs = (strong.merge(node_bins.rename(columns={"bin": "bin1", "node_id": "u"}))
                   .merge(node_bins.rename(columns={"bin": "bin2", "node_id": "v"})))
    pairs = pairs[pairs.v - pairs.u > 1]
    edges = pd.concat([chain, pd.DataFrame({"u": pairs.u, "v": pairs.v, "type": 1, "oe": pairs.oe.clip(upper=OE_CAP)})],
                      ignore_index=True)
    centers = nodes.center.to_numpy()
    edges["dist"] = centers[edges.v] - centers[edges.u]
    return edges


class Graph:
    """Undirected graph as sorted CSR adjacency arrays (both directions of every edge)."""
    def __init__(self, edges, n_nodes):
        source, target = np.r_[edges.u, edges.v], np.r_[edges.v, edges.u]
        order = np.lexsort((target, source))
        self.indptr = np.r_[0, np.cumsum(np.bincount(source, minlength=n_nodes))]
        self.nbr = target[order]
        self.type = np.r_[edges.type, edges.type][order]
        self.oe = np.r_[edges.oe, edges.oe][order]


def random_walk(graph, start, L=64, p=4.0, q=1.0, beta=5.0, rng=None):
    """node2vec walk: step weight = beta for chain edges, O/E for Hi-C edges, times 1/p to go back, 1 to a neighbour
    of the previous node, 1/q otherwise. Returns the visited nodes and the CSR index of each edge taken."""
    walk, edge_indices = [start], []
    for step in range(L):
        lo, hi = graph.indptr[walk[-1]], graph.indptr[walk[-1] + 1]
        neighbors = graph.nbr[lo:hi]
        weights = np.where(graph.type[lo:hi] == 0, beta, graph.oe[lo:hi])
        if step > 0:
            previous = walk[-2]
            previous_neighbors = graph.nbr[graph.indptr[previous]:graph.indptr[previous + 1]]
            weights = weights * np.where(neighbors == previous, 1 / p,
                                         np.where(np.isin(neighbors, previous_neighbors), 1.0, 1 / q))
        choice = lo + np.searchsorted(np.cumsum(weights), rng.random() * weights.sum(), side="right")
        walk.append(graph.nbr[choice])
        edge_indices.append(choice)
    return np.array(walk), np.array(edge_indices)


def _walk_chunk(task):
    graph, anchors, seed = task
    rng = np.random.default_rng(seed)
    return [[random_walk(graph, a, rng=rng, **WALK) for _ in range(N_WALKS)] for a in anchors]


def sample_walks(graph, anchors, seed=0, workers=None):
    """N_WALKS walks per anchor, resampled N_RESAMPLE times: arrays of shape (resample, anchor, walk, step)."""
    chunks = np.array_split(np.tile(anchors, N_RESAMPLE), N_CHUNKS)
    seeds = np.random.SeedSequence(seed).spawn(N_CHUNKS)
    workers = workers or len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        results = [w for chunk in pool.map(_walk_chunk, [(graph, c, s) for c, s in zip(chunks, seeds)]) for w in chunk]
    shape = (N_RESAMPLE, len(anchors), N_WALKS, -1)
    node_walks = np.stack([[w for w, _ in walks] for walks in results]).astype(np.int32).reshape(shape)
    edge_walks = np.stack([[e for _, e in walks] for walks in results]).astype(np.int32).reshape(shape)
    return node_walks, edge_walks


def build_graph(out):
    nodes, crispr = pd.read_parquet(out / "nodes.parquet"), pd.read_parquet(out / "crispr.parquet")
    if not (out / "edges.parquet").exists():
        build_edges(nodes, pd.read_parquet(out / "hic")).to_parquet(out / "edges.parquet")
    if not (out / WALK_FILE).exists():
        edges = pd.read_parquet(out / "edges.parquet")
        pairs = crispr[(crispr.elem_node >= 0) & (crispr.gene_node >= 0)]
        anchors = np.unique(np.r_[pairs.elem_node, pairs.gene_node])  # every enhancer or promoter of a covered pair
        np.savez(out / WALK_FILE, *sample_walks(Graph(edges, len(nodes)), anchors))


# ---------------------------------------------------------------- node features: HyenaDNA + ATAC

def load_hyena(device="cpu"):
    from transformers import AutoModel
    return AutoModel.from_pretrained(HYENA, revision=HYENA_REVISION, trust_remote_code=True).to(device).eval()


def embed_sequence(hyena, sequence):
    """One node's DNA -> a 128-dim embedding: HyenaDNA's output for every base, averaged over the sequence."""
    import torch
    start = max(0, (len(sequence) - MAX_BASES) // 2)
    sequence = sequence[start:start + MAX_BASES]                                # center-crop to 1,024 bp
    tokens = torch.tensor([[BASE_TOKEN.get(base, 6) for base in sequence]])     # [1, length]
    per_base = hyena(tokens.to(hyena.device)).last_hidden_state[0]              # [length, 128]
    return per_base.mean(dim=0)                                                 # [128]


def node_features(log_atac_values, sequence_embeddings):
    """The 129 features of each node: [log ATAC, 128-dim HyenaDNA embedding]."""
    return np.column_stack([log_atac_values, np.stack(sequence_embeddings)])


def build_embeddings(out):
    import torch
    nodes = pd.read_parquet(out / "nodes.parquet")
    if "seq_emb" in nodes:
        return
    hyena = load_hyena("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        nodes["seq_emb"] = [embed_sequence(hyena, s).float().cpu().numpy() for s in nodes.sequence]
    nodes.to_parquet(out / "nodes.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["tables", "hic", "graph", "embed"])
    parser.add_argument("--data-dir", type=Path, default=data_directory())
    args = parser.parse_args()
    raw, out = raw_dir(args.data_dir), processed_dir(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "tables" and not (out / "nodes.parquet").exists():
        build_tables(raw, out)
    elif args.stage == "hic":
        build_hic(out)
    elif args.stage == "graph":
        build_graph(out)
    elif args.stage == "embed":
        build_embeddings(out)


if __name__ == "__main__":
    sys.exit(main())

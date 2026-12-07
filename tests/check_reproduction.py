"""Check that helpers/ reproduces the cached data and the final results (needs data/ and runs/final; CPU, ~15 min).

    python -m tests.check_reproduction [--rebuild-dir DIR]
"""
import argparse
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from helpers import graph, preprocess
from helpers.data_sources import raw_dir
from helpers.evaluate import evaluate, merge_predictions
from helpers.model import PairModel, chromosome_folds, load_dataset

DATA = Path("data/processed")
RUNS = {"full": ("attention", True, True), "full-no-pairfeat": ("attention", True, False),
        "re2g-hyenadna": ("endpoints", True, True), "re2g": ("pairwise", True, True)}


def old_pair_model():
    """PairModel from the experiment code in old/code, which trained the final runs."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("old_models", "old/code/models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PairModel


def check_models(seed=0):
    """Final checkpoints (trained by the pre-PyG code), loaded into helpers.model, give the same logits as the old code
    on the same hardware, and the logits saved after GPU training up to GPU/CPU rounding."""
    OldPairModel = old_pair_model()
    for re2g in (True, False):
        data = load_dataset(DATA, re2g=re2g)
        legacy = SimpleNamespace(X=data.x, CENTER=data.pos, ETYPE=data.edge_type, LOGOE=data.edge_log_oe,
                                 walks=data.walks, pair_features=data.pair_features)   # old GraphData field names
        fold = data.pairs.chrom.map(chromosome_folds(data.benchmark)).to_numpy()
        for run, (kind, distance, uses_re2g) in RUNS.items():
            if uses_re2g != re2g:
                continue
            worst, worst_old = 0.0, 0.0
            for k in range(5):
                saved = torch.load(f"runs/final/{run}-s{seed}/fold{k}.pt", weights_only=True, map_location="cpu")
                model = PairModel(data, kind, 128, 2, distance)
                model.load_state_dict(saved["state_dict"])
                model.eval()
                test = torch.as_tensor(np.flatnonzero(fold == k))
                assert np.array_equal(data.pairs.row_id.to_numpy()[fold == k], saved["row_id"].numpy())
                previous = OldPairModel(legacy, kind, 128, 2, distance, "none", True)
                previous.load_state_dict(saved["state_dict"])
                previous.eval()
                pe, pg = data.anchor[data.edge_label_index[:, test]]
                inputs = lambda r: (data.walks[r], data.walk_edges[r], pe, pg, data.pair_distance[test],
                                    data.pair_features[test])
                with torch.no_grad():
                    pred = torch.stack([model(data, test, r) for r in range(4)]).mean(0)
                    pred_old = torch.stack([previous(*inputs(r)) for r in range(4)]).mean(0)
                worst = max(worst, float((pred - saved["logits"]).abs().max()))
                worst_old = max(worst_old, float((pred - pred_old).abs().max()))
            print(f"model {run}: max |logit difference| vs old code (same CPU) = {worst_old:.1e}, "
                  f"vs saved GPU logits = {worst:.1e}", flush=True)
            assert worst_old < 1e-6 and worst < 1e-2


def check_evaluation(seed=0):
    paths = [f"runs/final/{r}-s{seed}/predictions.parquet" for r in RUNS]
    results, _ = evaluate(merge_predictions(paths, DATA))
    old = pd.read_csv(f"results/final_s{seed}.csv")
    both = results.merge(old, on=["scope", "dataset", "model"], suffixes=("", "_old"))
    diff = (both.AUPRC - both.AUPRC_old).abs().max()
    print(f"evaluation: {len(both)} AUPRC values, max difference from results/final_s{seed}.csv = {diff:.2e}", flush=True)
    assert len(both) == len(old) and diff < 1e-9


def check_preprocessing(out):
    """Rebuild tables, edges and walks from the raw files (reusing the cached Hi-C) and compare with data/processed."""
    out.mkdir(parents=True, exist_ok=True)
    preprocess.build_tables(raw_dir(), out)
    nodes = pd.read_parquet(out / "nodes.parquet")
    pd.testing.assert_frame_equal(nodes, pd.read_parquet(DATA / "nodes.parquet")[nodes.columns])
    print(f"preprocess: nodes.parquet identical ({len(nodes):,} rows)", flush=True)
    # 21 tested elements overlap two nodes by exactly the same number of bases; the original (unstable) sort picked
    # either node, so for those pairs only require one of the tied nodes.
    new, old = pd.read_parquet(out / "crispr.parquet"), pd.read_parquet(DATA / "crispr.parquet")
    pd.testing.assert_frame_equal(new.drop(columns="elem_node"), old[new.columns].drop(columns="elem_node"))
    hits = preprocess.frame(preprocess.ranges(new[["chrom", "start", "end"]].reset_index(names="pair_id")).join(
        preprocess.ranges(nodes[["chrom", "start", "end", "node_id"]]), report_overlap=True))
    best = hits[hits.Overlap == hits.groupby("pair_id").Overlap.transform("max")].groupby("pair_id").node_id.agg(set)
    tied = best[best.map(len) > 1]
    differ = np.flatnonzero(new.elem_node.to_numpy() != old.elem_node.to_numpy())
    assert set(differ) <= set(tied.index)
    assert all(old.elem_node[i] in tied[i] and new.elem_node[i] in tied[i] for i in tied.index)
    print(f"preprocess: crispr.parquet identical except {len(differ)} of {len(tied)} tied element mappings", flush=True)
    (out / "hic").symlink_to((DATA / "hic").resolve())
    edges = graph.build_edges(nodes, pd.read_parquet(out / "hic"))
    pd.testing.assert_frame_equal(edges, pd.read_parquet(DATA / "edges.parquet"))
    print("preprocess: edges.parquet identical", flush=True)
    # Walks start from the cached benchmark's anchors: the tied element mappings above change the anchor set, and
    # every walk after the first changed anchor would then draw from a shifted random stream.
    W, E = graph.sample_walks(graph.to_pyg(nodes, edges), graph.walk_anchors(old))
    with np.load(DATA / graph.WALK_FILE) as cache:
        assert np.array_equal(W, cache["arr_0"]) and np.array_equal(E, cache["arr_1"])
    print("preprocess: walk cache identical", flush=True)


def check_embeddings(n=300):
    """The readable one-node-at-a-time HyenaDNA embedding matches the stored (batched) embeddings."""
    nodes = pd.read_parquet(DATA / "nodes.parquet", columns=["sequence", "seq_emb"])
    long = np.flatnonzero(nodes.sequence.str.len() > preprocess.MAX_BASES)[:50]       # include center-cropped nodes
    sample = np.r_[long, np.random.default_rng(0).choice(len(nodes), n - len(long), replace=False)]
    hyena = preprocess.load_hyena("cpu")
    with torch.no_grad():
        new = np.stack([preprocess.embed_sequence(hyena, nodes.sequence[i]).numpy() for i in sample])
    old = np.stack(nodes.seq_emb.values[sample])
    print(f"embeddings: {n} nodes ({len(long)} longer than 1,024 bp), max |difference| = {np.abs(new - old).max():.2e}, "
          f"max relative = {(np.abs(new - old).max(1) / np.abs(old).max(1)).max():.2e}", flush=True)
    assert np.abs(new - old).max() < 1e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-dir", type=Path, default=Path(os.environ.get("L_SCRATCH_JOB", "/tmp")) / "rebuild")
    args = parser.parse_args()
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    check_models()
    check_evaluation()
    check_embeddings()
    check_preprocessing(args.rebuild_dir)
    shutil.rmtree(args.rebuild_dir, ignore_errors=True)
    print("all reproduction checks passed", flush=True)


if __name__ == "__main__":
    main()

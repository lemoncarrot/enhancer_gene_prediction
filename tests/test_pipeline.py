"""Small CPU tests of helpers/ on a synthetic 8-node graph:  python -m unittest discover -s tests -t ."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from helpers import graph, preprocess
from helpers.baselines import baseline_scores
from helpers.evaluate import evaluate, merge_predictions
from helpers.model import RE2G_FEATURES, PairModel, SAGELinkModel, chromosome_folds, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def fixture(path):
    """Four chromosomes, each with an element node (even id) and a promoter node (odd id) joined by an edge."""
    path.mkdir()
    pd.DataFrame(dict(node_id=np.arange(8), chrom=np.repeat(["chr1", "chr2", "chr3", "chr4"], 2),
                      center=np.arange(8) * 100, is_promoter=np.arange(8) % 2 == 1, log_atac=np.arange(8) / 8,
                      seq_emb=[np.array([i / 8, 1.0]) for i in range(8)])).to_parquet(path / "nodes.parquet")
    pd.DataFrame(dict(u=[0, 2, 4, 6], v=[1, 3, 5, 7], type=[0, 1, 0, 1], oe=[np.nan, 4., np.nan, 5.])
                 ).to_parquet(path / "edges.parquet")
    (path / "hic").mkdir()
    pd.DataFrame(dict(chrom=["chr1", "chr2"], bin1=[0, 0], bin2=[0, 0], observed=[3., 7.], oe=[1., 1.])
                 ).to_parquet(path / "hic" / "all.parquet")
    pd.DataFrame(dict(chrom=np.repeat(["chr1", "chr2", "chr3", "chr4"], 2), center=[50, 60] * 4, tss=[150, 260] * 4,
                      elem_node=np.repeat([0, 2, 4, 6], 2), gene_node=np.repeat([1, 3, 5, 7], 2), gene="G",
                      label=[0, 1] * 4, distanceToTSS=[100, 200] * 4, Dataset=["synthetic"] * 8)
                 ).to_parquet(path / "crispr.parquet")
    W = np.array([[[[i, i ^ 1, i]] for i in range(8)]], dtype=np.int32)    # one resample, one 2-step walk per anchor
    E = np.array([[[[i, i ^ 1]] for i in range(8)]], dtype=np.int32)
    np.savez(path / graph.WALK_FILE, W, E)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        fixture(self.data)

    def tearDown(self):
        self.temp.cleanup()

    def train(self, name, *flags, success=True):
        command = [sys.executable, "-m", "helpers.train", "--data-dir", str(self.data), "--run-dir",
                   str(self.root / name), "--device", "cpu", "--d", "4", "--layers", "1", "--epochs", "1",
                   "--batch", "4", "--folds", "2", "--threads", "1", *flags]
        result = subprocess.run(command, text=True, capture_output=True, cwd=ROOT)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_final_rows_train_resume_and_evaluate(self):
        runs = {"full": ["--model", "attention", "--distance", "--re2g-features"],
                "no-pairfeat": ["--model", "attention", "--distance"],
                "endpoints": ["--model", "endpoints", "--distance", "--re2g-features"],
                "pairwise": ["--model", "pairwise", "--distance", "--re2g-features"],
                "sage-re2g": ["--model", "sage", "--distance", "--re2g-features"],
                "sage": ["--model", "sage"]}
        for name, flags in runs.items():
            self.train(name, *flags)
        before = (self.root / "full" / "fold0.pt").read_bytes()
        self.assertIn("reusing checkpoint", self.train("full", *runs["full"], "--resume").stdout)
        self.assertEqual(before, (self.root / "full" / "fold0.pt").read_bytes())
        self.assertIn("already holds a run", self.train("full", *runs["full"], success=False).stderr)
        merged = merge_predictions([self.root / n / "predictions.parquet" for n in runs], self.data)
        results, folds = evaluate(merged)
        self.assertEqual(set(results.model), {"distance", "abc", "attention_distance_re2g", "attention_distance",
                                              "endpoints_distance_re2g", "pairwise_distance_re2g", "sage_distance_re2g", "sage"})
        self.assertTrue(np.isfinite(results.AUPRC).all() and np.isfinite(folds.AUPRC).all())

    def test_sage_with_head_uses_message_passing_embeddings(self):
        data = load_dataset(self.data, re2g=True)
        model = PairModel(data, "sage", d=4, n_layers=2).eval()
        index = torch.arange(len(data.edge_label))
        with torch.no_grad():
            z = model.enc(data)
            e, g = data.edge_label_index
            expected = model.mlp(torch.cat([z[e], z[g], z[e] * z[g],
                                            (model.scalars(data, index) - model.scalar_mean) / model.scalar_std], -1))
            torch.testing.assert_close(model(data, index), expected.squeeze(-1))

    def test_sage_dot_product_decoder(self):
        data = load_dataset(self.data)
        model = SAGELinkModel(data, d=4, n_layers=2).eval()
        with torch.no_grad():
            z = model.encode(data)
            e, g = data.edge_label_index
            torch.testing.assert_close(model(data, torch.arange(len(e))), (z[e] * z[g]).sum(-1))

    def test_head_scalars_standardized_on_training_fold(self):
        self.train("pairwise", "--model", "pairwise", "--distance", "--re2g-features")
        data = load_dataset(self.data, re2g=True)
        fold = data.pairs.chrom.map(chromosome_folds(data.benchmark, 2)).to_numpy()
        state = torch.load(self.root / "pairwise" / "fold0.pt", weights_only=True)["state_dict"]
        train = torch.as_tensor(np.flatnonzero(fold != 0))
        values = torch.cat([data.pair_distance[train, None], data.pair_features[train]], -1)
        torch.testing.assert_close(state["scalar_mean"], values.mean(0))
        torch.testing.assert_close(state["scalar_std"], values.std(0).clamp_min(1e-6))

    def test_re2g_features(self):
        data = load_dataset(self.data, re2g=True)
        features = data.pair_features.numpy()
        self.assertEqual(features.shape, (8, len(RE2G_FEATURES)))
        np.testing.assert_allclose(features[:4, 0], np.log1p([3., 3., 7., 7.]))       # chr3/chr4 have no contact
        abc = baseline_scores(self.data).abc.to_numpy()
        np.testing.assert_allclose(features[:, 3], np.log(abc[data.pairs.row_id] + 1e-3), rtol=1e-5)
        np.testing.assert_array_equal(features[:, 4:6], 0)        # nothing lies between each element and its TSS
        np.testing.assert_allclose(features[:, 6], np.log1p(1))   # the promoter node is the only other node nearby

    def test_walk_cache_guard(self):
        with np.load(self.data / graph.WALK_FILE) as cache:
            W, E = cache["arr_0"], cache["arr_1"]
        E[0, 0, 0, 0] = 2
        np.savez(self.data / graph.WALK_FILE, W, E)
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_dataset(self.data)

    def test_walks_are_valid_and_independent_of_worker_count(self):
        data = self.ten_node_graph()
        anchors = np.array([0, 3, 7])
        one, _ = graph.sample_walks(data, anchors, workers=1)
        two, edge_ids = graph.sample_walks(data, anchors, workers=2)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(one.shape, (graph.N_RESAMPLE, 3, graph.N_WALKS, graph.WALK["L"] + 1))
        source, target = data.edge_index.numpy()
        np.testing.assert_array_equal(source[edge_ids], two[..., :-1])              # every step follows an edge
        np.testing.assert_array_equal(target[edge_ids], two[..., 1:])
        np.testing.assert_array_equal(two[..., 0], np.broadcast_to(anchors[None, :, None], two[..., 0].shape))

    @staticmethod
    def ten_node_graph():
        """A 10-node chain with two Hi-C edges (0-5 and 2-9)."""
        nodes = pd.DataFrame(dict(chrom="chr1", center=np.arange(10) * 1000, is_promoter=False))
        edges = pd.DataFrame(dict(u=np.r_[np.arange(9), 0, 2], v=np.r_[np.arange(1, 10), 5, 9],
                                  type=np.r_[np.zeros(9, int), 1, 1], oe=np.r_[np.full(9, np.nan), 4., 10.]))
        return graph.to_pyg(nodes, edges)

    def test_pyg_graph(self):
        data = self.ten_node_graph()
        data.validate()
        self.assertTrue(data.is_undirected())
        self.assertEqual(data.num_edges, 22)
        source, target = data.edge_index
        self.assertTrue(torch.all(source[1:] * 10 + target[1:] > source[:-1] * 10 + target[:-1]))   # CSR order
        hic = data.edge_type == graph.HIC
        self.assertEqual(sorted(zip(source[hic].tolist(), target[hic].tolist())), [(0, 5), (2, 9), (5, 0), (9, 2)])
        np.testing.assert_allclose(data.edge_log_oe[hic], np.log([4., 10., 4., 10.]))
        self.assertTrue(torch.all(data.edge_log_oe[~hic] == 0))
        weights = graph.WalkGraph(data).weight
        np.testing.assert_array_equal(weights[~hic.numpy()], graph.WALK["beta"])

    def test_old_checkpoint_keys_load(self):
        data = load_dataset(self.data)
        model = PairModel(data, "attention", d=4, n_layers=1)
        state = model.state_dict()
        for prefix in ("enc.rho.", "enc.rho_oe."):                 # checkpoints from before the PyG rework
            state[prefix + "freq"] = state.pop(prefix + "pe.frequency")
        PairModel(data, "attention", d=4, n_layers=1).load_state_dict(state)

    def test_node_features(self):
        X = graph.node_features(preprocess.log_atac(np.array([0, 9]), 10), [np.zeros(128), np.ones(128)])
        self.assertEqual(X.shape, (2, 129))
        np.testing.assert_allclose(X[:, 0], np.log1p([0, 9e5]))


if __name__ == "__main__":
    unittest.main()

# Enhancer–gene prediction from random walks on a Hi-C graph

CS224W final project. We predict which genes a CRISPR-tested enhancer regulates in K562 cells by embedding each
enhancer and promoter from random walks over a graph of candidate regulatory elements (chain edges along the genome,
Hi-C edges for 3-D contact) with self-attention, and compare against distance, ABC and rE2G-style feature models on the
ENCODE K562 CRISPR benchmark. The graph, dataset and models are built on PyTorch Geometric (PyG): the element graph is
a `torch_geometric.data.Data` object and enhancer–gene pairs are scored as candidate links (`edge_label_index`).

**Start with [`main.ipynb`](main.ipynb)**: it walks through the data, graph, walks and model with the key code, and builds
the results table and every figure. [`EXPERIMENTS.md`](EXPERIMENTS.md) has the full numbers and robustness checks.

## Layout

| Path | Contents |
| --- | --- |
| `main.ipynb` | narrative, key code, results and figures (rows 1–6 and the MYC case study) |
| `helpers/data_sources.py`, `download_data.py` | source URLs and raw downloads |
| `helpers/preprocess.py` | candidate elements, ATAC, sequences, CRISPR mapping, Hi-C contacts, HyenaDNA embeddings |
| `helpers/graph.py` | chain + Hi-C edges, the PyG `Data` graph (`to_undirected`, edge attributes), weighted node2vec walks on its CSR |
| `helpers/baselines.py` | distance and ABC (denominator as one PyG `MessagePassing` step over the Hi-C bin graph) |
| `helpers/model.py` | PyG dataset (graph + walks + `edge_label_index` pairs), rE2G-like features, walk encoder (self-attention, PyG `PositionalEncoding` and `MeanAggregation`), endpoint encoder, link scorer, GraphSAGE GNN baselines (with the full model's head, or dot product only) |
| `helpers/train.py`, `evaluate.py` | chromosome-held-out training and evaluation |
| `helpers/figures.py` | precision–recall, distance bins, MYC case study |
| `results/` | final metrics per seed and per-pair predictions (`final_predictions.csv.gz`) used by the figures |
| `figures/` | figures produced by the notebook |
| `sherlock/` | Slurm scripts: environment, preprocessing, embeddings, final training, reproduction check |
| `tests/` | unit tests and a reproduction check against the cached data and final runs |
| `old/` | exploratory experiments not in the final write-up (Mamba and GNN encoders, ablations, earlier notebook) |

## Rows

| Row | Model | Command |
| --- | --- | --- |
| 1 | Distance | baseline in `helpers/baselines.py` |
| 2 | ABC | baseline in `helpers/baselines.py` |
| 3 | rE2G-like | `python -m helpers.train --model pairwise --distance --re2g-features` |
| 4 | rE2G-like + HyenaDNA (no walks) | `python -m helpers.train --model endpoints --distance --re2g-features` |
| 5 | Full model, no pair features | `python -m helpers.train --model attention --distance` |
| 6 | Full model | `python -m helpers.train --model attention --distance --re2g-features` |
| GNN | GraphSAGE (4 layers) + distance + rE2G-like, no walks | `python -m helpers.train --model sage --layers 4 --distance --re2g-features` |
| GNN | GraphSAGE (2 layers), dot product only | `python -m helpers.train --model sage` |

Each training command also takes `--seed` and `--run-dir`; `sherlock/final.sbatch` runs all six for seeds 0–2 and
evaluates them with `python -m helpers.evaluate` (`sherlock/sage.sbatch` adds only the GNN baselines to existing runs).

## Reproducing

```bash
# environment (Sherlock): sbatch sherlock/build_env.sbatch       local: mamba env create -f environment.yml
python -m helpers.download_data              # raw inputs -> data/raw            (sherlock/prepare.sbatch)
python -m helpers.preprocess tables          # nodes, ATAC, sequences, CRISPR pairs
python -m helpers.preprocess hic             # Hi-C contacts streamed from ENCODE
python -m helpers.preprocess graph           # edges + walk cache
python -m helpers.preprocess embed           # HyenaDNA embeddings, GPU          (sherlock/embed.sbatch)
sbatch sherlock/final.sbatch                 # rows 3-6, seeds 0-2, + evaluation
jupyter execute --inplace main.ipynb         # notebook (nbclient)
python -m unittest discover -s tests -t .    # unit tests (CPU, ~30 s)
```

`data/` and `runs/` are not in Git. The figures need only `results/final_predictions.csv.gz` plus `data/processed`
(for the MYC locus panel). `sbatch sherlock/check_reproduction.sbatch` verifies that `helpers/` rebuilds the cached
tables, edges and walks and reproduces the final checkpoints' predictions.

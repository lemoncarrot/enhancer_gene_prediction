# old/

Material from exploratory experiments that is not part of the final write-up (rows 1, 2, 3a, 3b, 4, 5 and the MYC
case study). Kept for reference; nothing in the main notebook or `helpers/` depends on it.

- `main_original.ipynb`: the original course notebook (data preparation, graph, walks, Mamba/GNN encoders).
- `code/`: the full experiment code (`models.py`, `train.py`, `evaluate.py`, `baselines.py`, `prepare_data.py`,
  tests) with every encoder that was tried (bidirectional Mamba, two-hop GNN, induced-subgraph GNN with a virtual
  node, combined Mamba+GNN) and the ablation flags (`--no-atac`, `--no-seq`, `--pair-features`, `--raw-scalars`,
  `--no-pair-product`). Run from inside `old/code/`; it reads the same `data/processed` cache.
- `figures/`: earlier figure scripts and the MYC random-walk figure.
- `results/`: metrics from non-final experiments (Mamba vs GNN, pair-product and walk-length ablations,
  pairwise controls, ATAC ablation, first pair-feature runs).
- `sherlock/`: Slurm scripts for those experiments.
- `RESULTS.md`, `derive_walk_ablation.py`, `graph_variants.py`, `pairwise_control.py`: write-ups and scripts for the
  early A100 runs, walk ablations, Hi-C graph variants and the pairwise control.

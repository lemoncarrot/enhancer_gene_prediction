# Experiments

These are the final experiments: one comparison of seven scores on the K562 CRISPR benchmark, plus a dot-product GraphSAGE baseline (last section before the caveats). Each row adds or swaps one ingredient relative to the row it is compared with, so each step works as an ablation. Earlier exploratory experiments (Mamba vs GNN, walk length, pairwise controls, the first ATAC ablation) are in the Git history: their code, scripts and result files up to commit `07d2c7b`, and earlier versions of this file at commit `d942726` and before.

## Setup shared by every row

- **Benchmark.** `EPCrisprBenchmark_combined_data.training_K562`: 10,356 tested element–gene pairs with 471 positives (Gasperini2019, Nasser2021 and Schraivogel2020). "Covered" pairs are the 8,199 pairs (418 positives) whose element and gene TSS both map to graph nodes. Learned models score uncovered pairs last; distance and ABC score every pair. **Covered pairs are the fair scope for comparing rows**, and the headline numbers below use them.
- **Folds.** 5-fold chromosome-held-out cross-validation (`chromosome_folds` in `helpers/model.py`). Chromosomes are assigned greedily, largest first, to balance pair counts: fold 0 = chr19 alone; 1 = chr9, 11, 13, 16, 17; 2 = chr6, 7, X, 20, 21, 22; 3 = chr1, 2, 4, 12, 14, 15; 4 = chr3, 5, 8, 10, 18. Every pair is predicted exactly once by a model that never saw its chromosome. There is no validation set; every model trains for 30 epochs.
- **Inputs.**
  - Graph nodes: 111,311 candidate elements, i.e. ATAC summits ±250 bp plus TSS ±250 bp, merged, with blocklisted regions removed.
  - Node features: 129 per node, log ATAC (1) and a mean-pooled HyenaDNA-tiny sequence embedding (128).
  - Edges: chain edges between neighbouring elements, plus Hi-C edges where observed/expected ≥ 3 and the observed count ≥ 5 (ENCODE ENCFF621AIY, 5 kb resolution, SCALE-normalized).
  - Walks: per anchor node, 8 node2vec walks of 64 steps, resampled 10 times (p = 4, q = 1, chain weight β = 5; Hi-C steps weighted by O/E).
  - Everything is rebuilt from scratch by `python -m helpers.download_data` and `python -m helpers.preprocess {tables,hic,graph,embed}` (see the README).
- **Head.** Every learned row uses the same prediction head, `Linear → GELU → Dropout(0.1) → Linear`. Its input is:
  - whatever embeddings the row has: enhancer, gene and their elementwise product, 128 values each;
  - log distance;
  - when used, the 8 rE2G-like scalars.

  The scalars are standardized with each fold's training-pair mean and standard deviation.
- **rE2G-like scalars** (`--re2g-features`, `re2g_features` in `helpers/model.py`):
  - log raw Hi-C contact between the element and TSS bins;
  - log ATAC at the element;
  - log ATAC at the promoter;
  - log ABC score;
  - log number of candidate elements strictly between element and TSS;
  - log number of promoter nodes in that interval;
  - log number of other candidate elements within ±10 kb of the element;
  - log summed ATAC of those elements.
- **Training.** Class-weighted binary cross-entropy, AdamW (lr 1e-3, weight decay 1e-2), batch 64, model width 128, 2 encoder layers. Test logits are averaged over 4 walk resamples.
- **Seeds.** 0, 1 and 2. Distance and ABC are deterministic.
- **Metric.** AUPRC (average precision) over pooled out-of-fold predictions, plus precision at 70% recall.
- **Environment.** Sherlock: torch 2.6.0+cu124, mixed A100/H100/H200/L40S/RTX 3090 GPUs. The env is at `/home/groups/hanleeji/Virtual_envs/e2g`, with lockfiles inside.

## The runs and what each one ablates

| # | Row | What it adds over the row it is compared with | Ablation it answers |
| --- | --- | --- | --- |
| 1 | **Distance** | — | Baseline: rank by genomic distance only |
| 2 | **ABC** | ATAC activity × raw Hi-C contact, normalized over all elements around the gene (fixed formula) | Does a fixed formula for "context" beat distance? (2 vs 1) |
| 3 | **rE2G-like** | Learned head over distance + the 8 rE2G-like scalars, including the ABC score itself | Does a learned combination of hand-crafted context features beat the fixed formula? (3 vs 2) |
| 4 | **rE2G-like + HyenaDNA** | Each end's own node features (HyenaDNA embedding + ATAC) through the same input projection as the walk models, plus their product | What does the foundation-model representation of the two endpoints add? (4 vs 3). Also the **matched no-walk control** for row 7 |
| 5 | **GraphSAGE + rE2G-like** | Each end embedded by 4 GraphSAGE message-passing layers over the original graph (no walks), same head and scalars as row 7 | Does standard message passing add neighbourhood context? (5 vs 4). Is it a substitute for the walks? (5 vs 7) |
| 6 | **Full model without pair features** | Walk embeddings + distance only; no rE2G-like scalars in the head | What do the hand-crafted pair features add to the full model? (7 vs 6). Also: do walks alone beat ABC? (6 vs 2) |
| 7 | **Full model** | Attention over each anchor's walks, with the readout taken at the anchor token, plus distance and the rE2G-like scalars | Does learned neighbourhood context from random walks add anything? (7 vs 4: identical except for the walks) |

Rows 3–7 share the head, the optimizer, the epochs, the folds and the standardization. Rows 7 and 4 differ **only** in whether each end is embedded from its walks (attention over 8 × 65 tokens) or from its own node features alone. Row 4's HyenaDNA comparison is "not a perfect ablation": it also adds endpoint ATAC through the embedding, and the ATAC is already among the scalars.

### How to run

```bash
# one array task per seed (0-2); see sherlock/final.sbatch
python -m helpers.train --model attention --distance --re2g-features --seed $seed --run-dir runs/final/full-s$seed              # row 7
python -m helpers.train --model attention --distance                 --seed $seed --run-dir runs/final/full-no-pairfeat-s$seed  # row 6
python -m helpers.train --model sage --layers 4 --distance --re2g-features --seed $seed --run-dir runs/final/sage-re2g-s$seed  # row 5
python -m helpers.train --model endpoints --distance --re2g-features --seed $seed --run-dir runs/final/re2g-hyenadna-s$seed     # row 4
python -m helpers.train --model pairwise  --distance --re2g-features --seed $seed --run-dir runs/final/re2g-s$seed              # row 3
python -m helpers.evaluate runs/final/{full,full-no-pairfeat,re2g-hyenadna,re2g,sage-re2g,sage}-s$seed/predictions.parquet --output-dir runs/final/evaluation-s$seed
```

`helpers.evaluate` adds rows 1 (distance) and 2 (ABC) from `--data-dir` (default `data/processed`). In the output, the model columns are:

| Column | Row |
| --- | --- |
| `distance` | 1 |
| `abc` | 2 |
| `pairwise_distance_re2g` | 3 |
| `endpoints_distance_re2g` | 4 |
| `sage_distance_re2g` | 5 |
| `attention_distance` | 6 |
| `attention_distance_re2g` | 7 |
| `sage` | dot-product GNN (unnumbered) |

## Results

> **Figures are drafts.** All figures here are rough and will be reworked before publication. They are made by `helpers/figures.py` from `results/final_predictions.csv.gz` (see `main.ipynb`).

![Precision-recall, covered pairs](figures/headline_pr.png)

Pooled AUPRC, mean over seeds 0–2, with the range across seeds in brackets. Files: `results/final_s{0,1,2}.csv` and `results/final_folds_s{0,1,2}.csv`.

| # | Row | Covered | All pairs | Precision at 70% recall (covered) |
| --- | --- | ---: | ---: | ---: |
| 1 | Distance | 0.465 | 0.438 | 0.332 |
| 2 | ABC | 0.550 | 0.491 | 0.480 |
| 3 | rE2G-like | 0.627 [0.011] | 0.562 [0.010] | 0.560 |
| 4 | rE2G-like + HyenaDNA | **0.644** [0.050] | **0.577** [0.045] | 0.588 |
| 5 | GraphSAGE + rE2G-like | 0.640 [0.024] | 0.573 [0.022] | 0.593 |
| 6 | Full model without pair features | 0.575 [0.036] | 0.515 [0.032] | 0.462 |
| 7 | Full model | 0.643 [0.029] | 0.576 [0.025] | **0.596** |

Covered AUPRC by seed:

| Seed | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.635 | 0.664 | 0.650 | 0.594 | 0.646 |
| 1 | 0.624 | 0.656 | 0.644 | 0.573 | 0.656 |
| 2 | 0.623 | 0.613 | 0.626 | 0.557 | 0.627 |

Covered AUPRC by dataset, mean of seeds:

| Row | Gasperini2019 | Nasser2021 | Schraivogel2020 (23 positives) |
| --- | ---: | ---: | ---: |
| Distance | 0.525 | 0.409 | 0.236 |
| ABC | 0.618 | 0.395 | **0.401** |
| 3 | 0.670 | 0.488 | 0.276 |
| 4 | **0.695** | 0.483 | 0.230 |
| 5 | 0.688 | 0.485 | 0.251 |
| 6 | 0.619 | **0.523** | 0.078 |
| 7 | 0.689 | 0.505 | 0.212 |

All-pairs AUPRC by fold, mean of seeds:

| Row | Fold 0 (chr19) | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance | **0.407** | 0.509 | 0.485 | 0.466 | 0.425 |
| ABC | 0.242 | 0.551 | 0.526 | 0.602 | 0.516 |
| 3 | 0.283 | 0.606 | 0.597 | 0.645 | 0.547 |
| 4 | 0.377 | 0.642 | 0.598 | **0.661** | 0.530 |
| 5 | 0.348 | **0.655** | **0.635** | 0.645 | 0.526 |
| 6 | 0.333 | 0.616 | 0.539 | 0.568 | 0.475 |
| 7 | 0.344 | 0.641 | 0.589 | 0.649 | **0.563** |

### What each ablation shows

- **ABC beats distance (2 vs 1): +0.085 covered.** It wins on Gasperini2019 and Schraivogel2020. It loses on Nasser2021 and badly on fold 0 (chr19, 0.242 vs 0.407).
- **rE2G-like beats ABC (3 vs 2): +0.073 to +0.084 at every seed.** This is the most robust gain in the table.
- **HyenaDNA/ATAC endpoints (4 vs 3): +0.017 on average, not consistent.** Per seed: +0.029, +0.032, −0.010. Row 4 also has the largest seed range (0.050).
- **Message passing (5 vs 4): no measurable gain.** Per seed: −0.014, −0.012, +0.012. Over the scalars alone (5 vs 3): +0.016, +0.020, +0.003.
- **Walks vs message passing (7 vs 5): a tie.** Per seed: −0.004, +0.011, +0.001.
- **Walks (7 vs 4): no measurable gain.** Per seed: −0.018, +0.000, +0.014. The walk model wins 7 of 15 fold-and-seed combinations, with a mean difference of −0.005. Its only small edge is precision at 70% recall (0.596 vs 0.588).
- **Pair features in the full model's head (7 vs 6): +0.052 to +0.082 at every seed.**
- **Walks alone vs ABC (6 vs 2):** walks plus distance beat ABC at every seed (0.557–0.594 vs 0.550), but stay well below the rE2G-like row.
- **Where everything is weak.**
  - Fold 0 (chr19, 43 positives, mostly Nasser2021): no learned row reaches distance.
  - Schraivogel2020: ABC is best, and the walk model without pair features collapses (0.078).

### By distance (covered pairs)

AUPRC within distance bins, mean of seeds. "Random" is each bin's positive rate.

| Bin | Pairs | Positives | Random | Distance | ABC | 3 | 4 | 5 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 10 kb | 156 | 103 | 0.660 | 0.799 | 0.813 | 0.846 | 0.849 | 0.840 | 0.849 |
| 10–50 kb | 641 | 173 | 0.270 | 0.336 | 0.480 | 0.604 | 0.619 | 0.613 | 0.608 |
| 50–200 kb | 1,825 | 98 | 0.054 | 0.135 | 0.439 | 0.626 | 0.652 | 0.637 | 0.668 |
| 200 kb–1 Mb | 5,241 | 38 | 0.007 | 0.012 | 0.090 | 0.089 | 0.131 | 0.145 | 0.165 |
| 100 kb–1 Mb | 6,387 | 69 | 0.011 | — | 0.125 | 0.230 | 0.258 | 0.284 | 0.298 |

![AUPRC by distance bin](figures/distance_bins.png)

- **Under 50 kb** (276 of the 418 covered positives) neither walks nor message passing adds anything. Pooled AUPRC is dominated by these pairs.
- **From 100 kb to 1 Mb** the full model leads: +15.6% over row 4 and +29.6% over row 3, both relative.
- **From 200 kb to 1 Mb:** +26% over row 4 and +84% over row 3. These gains rest on few positives.
- **GraphSAGE (row 5) sits between rows 4 and 7 at long range**: 0.284 at 100 kb–1 Mb (+10% over row 4, −5% vs row 7; per seed vs row 7: −0.005, −0.039, +0.001). Without MYC it is the best of the three: 0.291 vs 0.280 (row 7) and 0.266 (row 4) at 100 kb–1 Mb, and 0.146 vs 0.126 and 0.135 at 200 kb–1 Mb.

### Leave-one-gene-out robustness (100 kb–1 Mb, covered pairs)

For each of the 1,699 genes in the bin, drop all of that gene's pairs and recompute AUPRC, per seed.

| Gap | All genes (mean; per seed) | Smallest after one removal | Removals that close it |
| --- | --- | --- | --- |
| 7 − 3 | +0.068 (+0.071, +0.088, +0.046) | +0.054 (NDUFV3) | none, at any seed |
| 7 − 4 (walks) | +0.040 (+0.041, +0.063, +0.018) | **+0.014 (MYC)** | none on the seed mean; at seed 2, MYC (−0.026) |

The gain over the rE2G-like row is not one locus. The walk-specific gain survives any single removal on the seed mean, but MYC alone accounts for about two-thirds of it. The same test on the narrower 200 kb–1 Mb bin is starker: without MYC, the walk gap goes negative on the seed mean (−0.009).

![MYC case study](figures/myc_case_study.png)

The MYC promoter is a Hi-C hub (49 Hi-C edges, top 1% of nodes). At 100 kb–1 Mb, ABC ranks MYC's four validated enhancers (+163 to +226 kb) in the top 0.2–1.0% of pairs, the full model (row 7) in the top 0.5–1.2%, GraphSAGE (row 5) in the top 3–7% and row 4 in the top 5–10%. Without MYC, ABC falls to 0.099 AUPRC in that bin while rows 4 and 7 stay at 0.266 and 0.280. The full model is therefore close to the better alternative in both regimes; with four positives at one locus this is an illustration, not an established effect.

## GraphSAGE details and the dot-product GNN baseline

Both use the same class-weighted BCE, folds, optimizer, batch size and 30 epochs as rows 3–7 (`--model sage`, `SAGEEncoder` / `SAGELinkModel` in `helpers/model.py`, PyG `torch_geometric.nn.GraphSAGE`). Message passing runs over the whole graph (transductive), with chain and Hi-C edges treated alike (GraphSAGE takes no edge features), but it uses no labels, and no edge crosses chromosomes.

- **Row 5, GraphSAGE + distance + rE2G-like** (`--model sage --layers 4 --distance --re2g-features`).
  - Encoder: LayerNorm on the 129 node features, then **4 GraphSAGE layers** (4-hop neighbourhood, mean aggregation, width 128, ReLU between layers), then LayerNorm.
  - Head: the **same head and features as row 7**, `[z_e, z_g, z_e * z_g, log distance, 8 rE2G-like scalars] → MLP`, so rows 5 and 7 differ only in message passing versus walks + attention.
- **Unnumbered: GraphSAGE, dot product only** (`--model sage`).
  - Encoder: LayerNorm, then 2 GraphSAGE layers.
  - Decoder: logit = ⟨z_e, z_g⟩, with no distance and no rE2G-like features.
  - Covered AUPRC 0.181 [0.020] (0.193, 0.177, 0.173); all pairs 0.166 [0.018]; precision at 70% recall 0.103.

**What this shows.**
- With the same head and features, message passing matches both the walk encoder and the no-walk control (see the ablation list above): neither form of graph context adds measurably over the endpoints' own features plus the hand-crafted pair features on the pooled metric.
- Without features, the dot-product GNN reaches only about 3.5× the 5.1% base rate, far below distance alone (0.465). Its scores barely track distance (Spearman ρ = 0.13 with −|distance| on fold 0), because a symmetric dot product of node embeddings has no direct way to represent how far apart the two ends are. Beyond 50 kb it is near random (0.037 AUPRC at 100 kb–1 Mb). This matches the earlier exploratory GNN without distance (about 0.25, `old/RESULTS.md` at commit `07d2c7b`).

## Caveats

- **Single benchmark, one cell type.** The long-range comparisons rest on 38–69 positives, mostly from Gasperini2019.
- **No hyperparameter tuning.** All learned rows use one fixed configuration.
- **Not comparable with the A100 runs in the Git history.** Those used a different walk cache, embeddings and software versions. The distance and ABC numbers reproduce exactly (0.438/0.465 and 0.491/0.550), so the Hi-C and ATAC inputs match.
- **Pooled AUPRC mixes five fold models' scores in one ranking.** Per-fold numbers are in `results/final_folds_s*.csv`.
- **Published ENCODE-rE2G predictions are not included.** Held-out-chromosome predictions for this benchmark are on Synapse (syn53018671) but need an account to download.

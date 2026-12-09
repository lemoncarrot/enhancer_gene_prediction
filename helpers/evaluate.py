"""Merge out-of-fold predictions with the distance and ABC baselines and compute AUPRC.

    python -m helpers.evaluate runs/final/{full,full-no-pairfeat,re2g-hyenadna,re2g}-s0/predictions.parquet \
        --output-dir runs/final/evaluation-s0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .baselines import baseline_scores

# Prediction column -> row name in the write-up.
ROWS = {"distance": "1 Distance", "abc": "2 ABC", "pairwise_distance_re2g": "3 rE2G-like",
        "endpoints_distance_re2g": "4 rE2G-like + HyenaDNA", "attention_distance": "5 Full model, no pair features",
        "attention_distance_re2g": "6 Full model",
        "sage_distance_re2g": "GNN: 4-layer GraphSAGE + distance + rE2G-like (no walks)", "sage": "GNN: 2-layer GraphSAGE, dot product only"}


def merge_predictions(paths, data_dir="data/processed"):
    """One row per benchmark pair: metadata, fold, the two baseline scores and each model's out-of-fold logit."""
    merged = baseline_scores(data_dir)
    merged.insert(0, "row_id", range(len(merged)))
    for path in paths:
        frame = pd.read_parquet(path)
        if not np.array_equal(frame.label.to_numpy(), merged.label.to_numpy()):
            raise ValueError(f"{path}: benchmark rows do not match")
        merged["fold"] = frame.fold.to_numpy()
        for column in frame.columns.intersection(list(ROWS)):
            merged[column] = frame[column].to_numpy()
    return merged


def metrics(frame, models, **group):
    rows = []
    for model in models:
        precision, recall, _ = precision_recall_curve(frame.label, frame[model])
        rows.append(dict(**group, model=model, n=len(frame), positives=int(frame.label.sum()),
                         AUPRC=average_precision_score(frame.label, frame[model]),
                         precision_at_70_recall=float(precision[recall >= 0.7].max())))
    return rows


def evaluate(merged):
    """AUPRC for every model, on all pairs and on covered pairs, pooled and per dataset; and per fold."""
    models = [m for m in ROWS if m in merged]
    covered = merged[(merged.elem_node >= 0) & (merged.gene_node >= 0)]
    rows = [row for scope, data in [("All benchmark pairs", merged), ("Covered pairs only", covered)]
            for dataset, group in [("Pooled", data), *data.groupby("Dataset")]
            for row in metrics(group, models, scope=scope, dataset=dataset)]
    folds = [row for fold, group in merged.groupby("fold") for row in metrics(group, models, fold=fold)]
    return pd.DataFrame(rows), pd.DataFrame(folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    merged = merge_predictions(args.predictions, args.data_dir)
    results, folds = evaluate(merged)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.output_dir / "predictions.parquet", index=False)
    results.to_csv(args.output_dir / "results.csv", index=False)
    folds.to_csv(args.output_dir / "fold-results.csv", index=False)
    print(results[results.dataset == "Pooled"].to_string(index=False))


if __name__ == "__main__":
    main()

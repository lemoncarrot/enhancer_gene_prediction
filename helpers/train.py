"""Train one model with 5-fold chromosome-held-out cross-validation.

    python -m helpers.train --model attention --distance --re2g-features --seed 0 --run-dir runs/final/full-s0   # row 7
    python -m helpers.train --model attention --distance                 --seed 0 --run-dir runs/final/full-no-pairfeat-s0  # 6
    python -m helpers.train --model endpoints --distance --re2g-features --seed 0 --run-dir runs/final/re2g-hyenadna-s0  # 4
    python -m helpers.train --model pairwise  --distance --re2g-features --seed 0 --run-dir runs/final/re2g-s0  # 3
    python -m helpers.train --model sage --layers 4 --distance --re2g-features --seed 0 --run-dir runs/final/sage-re2g-s0  # row 5
    python -m helpers.train --model sage                                 --seed 0 --run-dir runs/final/sage-s0  # dot product

Writes one checkpoint per fold and predictions.parquet (one out-of-fold logit per benchmark pair; pairs outside the
graph get -1e9). Re-running with --resume reuses finished folds, e.g. after a preempted Slurm job.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .model import PairModel, SAGELinkModel, chromosome_folds, load_dataset

UNCOVERED_SCORE = -1e9   # pairs whose element or TSS is not a graph node rank last


def fit_predict(data, cfg, train, test):
    """Train on the links data.edge_label_index[:, train] and return the model and averaged test logits."""
    torch.manual_seed(cfg["seed"])
    device = data.edge_label.device
    if cfg["model"] == "sage" and not (cfg["distance"] or cfg["re2g"]):    # pure dot-product decoder
        model = SAGELinkModel(data, cfg["d"], cfg["layers"]).to(device)
    else:
        model = PairModel(data, cfg["model"], cfg["d"], cfg["layers"], cfg["distance"]).to(device)
    model.set_scalar_stats(data, train)                                             # training-fold statistics only
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    labels = data.edge_label
    pos_weight = (1 - labels[train]).sum() / labels[train].sum()                     # class-weighted BCE

    for epoch in range(cfg["epochs"]):
        model.train()
        r = epoch % len(data.walks)                                    # a different walk resample each epoch
        for batch in torch.randperm(len(train), device=device).split(cfg["batch"]):
            i = train[batch]
            loss = F.binary_cross_entropy_with_logits(model(data, i, r), labels[i], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch + 1}/{cfg['epochs']} loss={loss.item():.4f}", flush=True)
    model.eval()
    with torch.no_grad():                                              # average over 4 walk resamples
        pred = torch.stack([torch.cat([model(data, i, r) for i in test.split(512)])
                            for r in range(min(4, len(data.walks)))]).mean(0).cpu().numpy()
    return model, pred


def run(args):
    cfg = dict(model=args.model, distance=args.distance, re2g=args.re2g_features, d=args.d, layers=args.layers,
               epochs=args.epochs, batch=args.batch, lr=args.lr, wd=args.wd, folds=args.folds, seed=args.seed)
    tag = args.model + ("_distance" if args.distance else "") + ("_re2g" if args.re2g_features else "")
    identity = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_file = args.run_dir / "config.json"
    if config_file.exists() and (not args.resume or json.loads(config_file.read_text()) != cfg):
        raise ValueError(f"{args.run_dir} already holds a run; use --resume with the same settings or a new --run-dir")
    config_file.write_text(json.dumps(cfg, indent=2) + "\n")

    data = load_dataset(args.data_dir, re2g=args.re2g_features, device=args.device)
    fold_of = chromosome_folds(data.benchmark, args.folds)
    fold = data.pairs.chrom.map(fold_of).to_numpy()
    predictions = data.benchmark.copy()
    predictions["fold"] = predictions.chrom.map(fold_of)
    predictions[tag] = UNCOVERED_SCORE
    for k in range(args.folds):
        test_rows = data.pairs.row_id.to_numpy()[fold == k]
        checkpoint = args.run_dir / f"fold{k}.pt"
        if args.resume and checkpoint.exists() and torch.load(checkpoint, weights_only=True)["run"] == identity:
            pred = torch.load(checkpoint, weights_only=True)["logits"].numpy()
            print(f"fold {k}: reusing checkpoint", flush=True)
        else:
            print(f"{tag} fold {k}", flush=True)
            train, test = (torch.as_tensor(np.flatnonzero(m), device=args.device) for m in (fold != k, fold == k))
            model, pred = fit_predict(data, cfg, train, test)
            torch.save(dict(state_dict=model.state_dict(), config=cfg, fold=k, run=identity,
                            row_id=torch.from_numpy(test_rows), logits=torch.from_numpy(pred)),
                       checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        predictions.loc[test_rows, tag] = pred
    predictions.to_parquet(args.run_dir / "predictions.parquet", index=False)
    print(f"Saved {args.run_dir / 'predictions.parquet'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["attention", "endpoints", "pairwise", "sage"], required=True)
    parser.add_argument("--distance", action="store_true", help="Give the head log distance")
    parser.add_argument("--re2g-features", action="store_true", help="Give the head the 8 rE2G-like pair features")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name, default in [("d", 128), ("layers", 2), ("epochs", 30), ("batch", 64), ("folds", 5), ("seed", 0),
                          ("threads", 8)]:
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--resume", action="store_true", help="Reuse finished folds of a run with the same settings")
    args = parser.parse_args()
    if args.model == "pairwise" and not (args.distance or args.re2g_features):
        parser.error("pairwise has no encoder; give it --distance and/or --re2g-features")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()

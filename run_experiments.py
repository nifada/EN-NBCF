"""Five-fold experiments on MovieLens-100K (Method validation section).

For each fold:
  1. fit on the fitting part and compute the errors on the validation part
     (used later to choose K),
  2. refit on the whole training part (fitting + validation) and compute
     the errors on the test fold.
The errors of every similarity measure, variant, K and prediction rule are
saved, so the tables and figures can be made without running this again.

Usage: python run_experiments.py --data data/ml-100k/u.data
"""
import argparse
import json
import os
import time

import numpy as np

from ennbcf.data import load_ratings, read_splits
from ennbcf.evaluate import evaluate, RULES
from ennbcf.similarity import MEASURES

K_LIST = [1, 2, 3, 5, 10, 20, 30, 40, 50, 75, 100, 150, None]   # None = all neighbors (NBCF)

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="path to u.data")
parser.add_argument("--splits", default="splits/ml100k_folds.csv")
parser.add_argument("--out", default="results")
parser.add_argument("--alpha", type=float, default=0.01)
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)
users, items, ratings, n_users, n_items = load_ratings(args.data)
splits = read_splits(args.splits)

info = {"K": [k if k else "all" for k in K_LIST], "measures": list(MEASURES), "rules": list(RULES),
        "metrics": ["MAE", "RMSE"], "folds": len(splits), "alpha": args.alpha}
with open(os.path.join(args.out, "info.json"), "w") as f:
    json.dump(info, f, indent=1)

for fold, (fit_idx, val_idx, test_idx) in enumerate(splits):
    start = time.time()
    train_idx = np.concatenate([fit_idx, val_idx])
    part = lambda idx: (users[idx], items[idx], ratings[idx])

    val_err = evaluate(part(fit_idx), part(val_idx), n_users, n_items, K_LIST, alpha=args.alpha)
    test_err = evaluate(part(train_idx), part(test_idx), n_users, n_items, K_LIST, alpha=args.alpha)

    np.savez(os.path.join(args.out, f"fold{fold + 1}.npz"),
             **{f"val_{v}": e for v, e in val_err.items()},
             **{f"test_{v}": e for v, e in test_err.items()})
    print(f"fold {fold + 1} done in {time.time() - start:.0f} s")

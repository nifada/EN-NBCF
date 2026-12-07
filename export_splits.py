"""Rebuild splits/ml100k_folds.csv from the seed.

The repository already contains this file; this script only shows how it was made.

Usage: python export_splits.py --data data/ml-100k/u.data
"""
import argparse

from ennbcf.data import load_ratings, make_splits, save_splits

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--out", default="splits/ml100k_folds.csv")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

users, items, ratings, n_users, n_items = load_ratings(args.data)
save_splits(make_splits(len(ratings), seed=args.seed), args.out)
print("saved", args.out)

"""Reading MovieLens-100K and the cross-validation splits."""
import numpy as np


def load_ratings(path):
    """Read u.data. Returns user ids, item ids (both starting at 0), ratings,
    the number of users and the number of items."""
    data = np.loadtxt(path, dtype=int)
    users = data[:, 0] - 1
    items = data[:, 1] - 1
    ratings = data[:, 2]
    return users, items, ratings, users.max() + 1, items.max() + 1


def make_splits(n_ratings, n_folds=5, seed=42, val_fraction=0.1):
    """Shuffle the ratings once and cut them into folds.

    For each fold we return three index arrays: fit, validation and test.
    The validation set is 10% of the training part (fit + validation),
    drawn with seed + fold number.
    """
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n_ratings), n_folds)
    splits = []
    for f in range(n_folds):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(n_folds) if g != f])
        train = np.random.default_rng(seed + f).permutation(train)
        n_val = int(round(len(train) * val_fraction))
        val, fit = train[:n_val], train[n_val:]
        splits.append((np.sort(fit), np.sort(val), np.sort(test)))
    return splits


def save_splits(splits, path):
    """Save the splits as a CSV file with one row per line of u.data.

    Columns: line number, the fold in which the rating is a test rating,
    and for each fold a 0/1 flag telling whether it is a validation rating.
    """
    n_folds = len(splits)
    n = sum(len(test) for _, _, test in splits)
    test_fold = np.zeros(n, dtype=int)
    is_val = np.zeros((n, n_folds), dtype=int)
    for f, (fit, val, test) in enumerate(splits):
        test_fold[test] = f + 1
        is_val[val, f] = 1
    header = "line,test_fold," + ",".join(f"val_fold{f + 1}" for f in range(n_folds))
    table = np.column_stack([np.arange(1, n + 1), test_fold, is_val])
    np.savetxt(path, table, fmt="%d", delimiter=",", header=header, comments="")


def read_splits(path):
    """Read the CSV written by save_splits. Returns a list of (fit, validation, test)."""
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
    line = table[:, 0] - 1
    test_fold = table[:, 1]
    is_val = table[:, 2:]
    splits = []
    for f in range(is_val.shape[1]):
        test = line[test_fold == f + 1]
        val = line[is_val[:, f] == 1]
        fit = line[(test_fold != f + 1) & (is_val[:, f] == 0)]
        splits.append((fit, val, test))
    return splits

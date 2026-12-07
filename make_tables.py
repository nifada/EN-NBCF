"""Tables 5 and 6 of the article and the paired t-tests, from the saved results.

K is chosen on validation RMSE separately in every fold, for every similarity
measure and prediction rule; the table reports the test errors at that K
(mean and SD over the five folds).

Usage: python make_tables.py --res results
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument("--res", default="results")
args = parser.parse_args()

info = json.load(open(os.path.join(args.res, "info.json")))
measures, K = info["measures"], info["K"]
folds = [np.load(os.path.join(args.res, f"fold{f + 1}.npz")) for f in range(info["folds"])]
ALL = len(K) - 1                    # index of K = all
M, E = 0, 1                         # prediction rules
MAE, RMSE = 0, 1


def test_errors(variant, s, rule):
    """Test MAE and RMSE in each fold, at the K chosen on validation RMSE.
    s = None means NBCF (all neighbors). Returns (errors per fold, chosen K per fold)."""
    errors, chosen = [], []
    for fold in folds:
        val, test = fold["val_" + variant], fold["test_" + variant]
        if s is None:
            k = (ALL,) * (test.ndim - 3)
            s_ = 0
        else:
            s_ = s
            grid = val[s, ..., rule, RMSE]
            k = np.unravel_index(np.argmin(grid), grid.shape)
        errors.append(test[(s_,) + tuple(k) + (rule,)])
        names = [str(K[x]) for x in k]
        chosen.append(names[0] if len(names) == 1 else f"({names[0]}, {names[1]})")
    return np.array(errors), chosen


def rows():
    """(method name, neighbors, rule, similarity index or None) in the order of Tables 5 and 6."""
    yield "NBCF", "All", M, None
    yield "NBCF + E", "All", E, None
    for name in ("PCC", "ACos"):
        yield f"N-NBCF + {name}", name, M, measures.index(name)
        yield f"N-NBCF + {name} + E", name, E, measures.index(name)
    for name in ("ITR", "IPWR"):
        yield f"N-NBCF + {name}", name, M, measures.index(name)
    for name in ("ITR", "IPWR"):
        yield f"EN-NBCF + {name}", name, E, measures.index(name)


def fmt(x):
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"


out = []
for variant, title in (("Hybrid", "Table 5. Hybrid variant"), ("UB", "Table 6. UB variant"),
                       ("IB", "Table 6. IB variant")):
    out += [f"## {title}", "",
            "| Method | Neighbors | Rule | MAE | RMSE | K chosen per fold |",
            "| --- | --- | --- | --- | --- | --- |"]
    for method, neighbors, rule, s in rows():
        err, chosen = test_errors(variant, s, rule)
        out.append(f"| {method} | {neighbors} | {'ME'[rule]} | {fmt(err[:, MAE])} | {fmt(err[:, RMSE])} "
                   f"| {', '.join(chosen)} |")
    out.append("")

# Paired t-tests over the five folds, Hybrid variant
best, _ = test_errors("Hybrid", measures.index("ITR"), E)
out += ["## Paired t-tests: EN-NBCF + ITR against the other methods (Hybrid)", "",
        "| Compared with | MAE p | RMSE p |", "| --- | --- | --- |"]
for method, _, rule, s in rows():
    if method == "EN-NBCF + ITR":
        continue
    other, _ = test_errors("Hybrid", s, rule)
    p = [stats.ttest_rel(best[:, m], other[:, m]).pvalue for m in (MAE, RMSE)]
    out.append(f"| {method} | {p[0]:.2e} | {p[1]:.2e} |")

out += ["", "## Paired t-tests: expected value (E) against maximum posterior (M), Hybrid", "",
        "| Neighbors | MAE p | RMSE p |", "| --- | --- | --- |"]
for name, s in [("All (NBCF)", None)] + [(n, measures.index(n)) for n in measures]:
    e, _ = test_errors("Hybrid", s, E)
    m, _ = test_errors("Hybrid", s, M)
    p = [stats.ttest_rel(e[:, x], m[:, x]).pvalue for x in (MAE, RMSE)]
    out.append(f"| {name} | {p[0]:.2e} | {p[1]:.2e} |")

text = "\n".join(out) + "\n"
open(os.path.join(args.res, "tables.md"), "w").write(text)
print(text)

"""Compare the fast matrix code with slow, direct loops on a small random matrix.

Run: python tests/test_reference.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ennbcf.model import ENNBCF, Y
from ennbcf import similarity

ALPHA = 0.01


def mean(x):
    return x[x > 0].mean()


def loop_pcc(R, a, b, center_on_row):
    both = (R[:, a] > 0) & (R[:, b] > 0)
    if center_on_row:
        row_means = np.array([mean(R[x]) if (R[x] > 0).any() else 0 for x in range(len(R))])
        da, db = R[both, a] - row_means[both], R[both, b] - row_means[both]
    else:
        da, db = R[both, a] - mean(R[:, a]), R[both, b] - mean(R[:, b])
    den = np.sqrt((da ** 2).sum()) * np.sqrt((db ** 2).sum())
    return 0.0 if den == 0 else (da * db).sum() / den


def loop_itr_ipwr(R, a, b):
    ra, rb = R[:, a], R[:, b]
    either = (ra > 0) | (rb > 0)
    triangle = 1 - np.sqrt(((ra[either] - rb[either]) ** 2).sum()) / (
        np.sqrt((ra[either] ** 2).sum()) + np.sqrt((rb[either] ** 2).sum()))
    sd = lambda c: R[R[:, c] > 0, c].std()
    x = abs(mean(ra) - mean(rb)) * abs(sd(a) - sd(b))
    itr = triangle * (1 - 1 / (1 + np.exp(-x)))
    row_means = np.array([mean(R[k]) for k in range(len(R))])
    ta = np.where(ra > 0, ra * mean(ra) - ra * row_means, 0)
    tb = np.where(rb > 0, rb * mean(rb) - rb * row_means, 0)
    both = (ra > 0) & (rb > 0)
    ipcc = (ta[both] * tb[both]).sum() / (np.sqrt((ta ** 2).sum()) * np.sqrt((tb ** 2).sum()))
    return itr, 0.5 * np.cos(x) + 0.5 * ipcc


def loop_ub(R, u, i, K, sim):
    rated = [j for j in range(R.shape[1]) if R[u, j] > 0]
    neighbors = sorted(rated, key=lambda j: -sim[i, j])[:K]
    post = []
    for y in Y:
        lp = np.log(((R[:, i] == y).sum() + ALPHA) / ((R[:, i] > 0).sum() + 5 * ALPHA))
        for j in neighbors:
            num = ((R[:, j] == R[u, j]) & (R[:, i] == y)).sum() + ALPHA
            den = ((R[:, j] > 0) & (R[:, i] == y)).sum() + 5 * ALPHA
            lp += np.log(num / den)
        post.append(lp)
    return np.array(post)


def loop_ib(R, u, i, K, sim):
    raters = [v for v in range(R.shape[0]) if R[v, i] > 0]
    neighbors = sorted(raters, key=lambda v: -sim[u, v])[:K]
    post = []
    for y in Y:
        lp = np.log(((R[u] == y).sum() + ALPHA) / ((R[u] > 0).sum() + 5 * ALPHA))
        for v in neighbors:
            num = ((R[v] == R[v, i]) & (R[u] == y)).sum() + ALPHA
            den = ((R[v] > 0) & (R[u] == y)).sum() + 5 * ALPHA
            lp += np.log(num / den)
        post.append(lp)
    return np.array(post)


rng = np.random.default_rng(0)
R = np.where(rng.random((15, 12)) < 0.5, rng.integers(1, 6, (15, 12)), 0).astype(float)

for a in range(12):
    for b in range(12):
        assert abs(similarity.Sim_PCC(R)[a, b] - loop_pcc(R, a, b, False)) < 1e-9
        assert abs(similarity.Sim_ACos(R)[a, b] - loop_pcc(R, a, b, True)) < 1e-9
        itr, ipwr = loop_itr_ipwr(R, a, b)
        assert abs(similarity.Sim_ITR(R)[a, b] - itr) < 1e-9
        assert abs(similarity.Sim_IPWR(R)[a, b] - ipwr) < 1e-9
print("similarity measures: ok")

users, items = np.nonzero(R)
model = ENNBCF(15, 12, ALPHA).fit(users, items, R[users, items].astype(int))
Sim_Item = similarity.Sim_ITR(R)
Sim_User = similarity.Sim_ITR(R.T)
for u in range(15):
    for i in range(12):
        for K in (1, 3, None):
            ub, _ = model.P_UB(u, i, Sim_Item, [K])
            ib, _ = model.P_IB(u, i, Sim_User, [K])
            assert np.allclose(ub[0], loop_ub(R, u, i, K, Sim_Item), atol=1e-4)
            assert np.allclose(ib[0], loop_ib(R, u, i, K, Sim_User), atol=1e-4)
print("posteriors: ok")

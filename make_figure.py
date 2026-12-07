"""Fig. 2 of the article: test RMSE of the Hybrid variant over the K^User x K^Item grid.

Usage: python make_figure.py --res results
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--res", default="results")
args = parser.parse_args()

info = json.load(open(os.path.join(args.res, "info.json")))
measures, K = info["measures"], [str(k) for k in info["K"]]
RMSE = 1
# mean test RMSE over the folds: (measure, K^User, K^Item, rule)
grid = np.mean([np.load(os.path.join(args.res, f"fold{f + 1}.npz"))["test_Hybrid"][..., RMSE]
                for f in range(info["folds"])], axis=0)

fig, axes = plt.subplots(2, len(measures), figsize=(13, 7.2), gridspec_kw={"wspace": 0.12, "hspace": 0.28})
for rule, row_title in enumerate(("Maximum posterior (M)", "Expected value (E)")):
    values = grid[..., rule]
    # one color scale per row, so the pattern inside each panel is visible
    vmin, vmax = values.min(), np.percentile(values, 95)
    for s, name in enumerate(measures):
        ax = axes[rule, s]
        g = values[s]
        im = ax.imshow(g, cmap="viridis_r", vmin=vmin, vmax=vmax)
        ku, ki = np.unravel_index(np.argmin(g), g.shape)
        ax.add_patch(plt.Rectangle((ki - 0.5, ku - 0.5), 1, 1, fill=False, ec="red", lw=2.5))
        ax.text(0.5, 1.03, f"lowest: {g[ku, ki]:.4f}  ({K[ku]}, {K[ki]})", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=10.5)
        ax.set_xticks(range(len(K)), K, fontsize=9, rotation=90)
        ax.set_yticks(range(len(K)), K if s == 0 else [], fontsize=9)
        ax.tick_params(length=0)
        ax.set_xlabel(r"$K^{Item}$", fontsize=11)
        if s == 0:
            ax.set_ylabel(r"$K^{User}$", fontsize=11)
            ax.text(-0.42, 0.5, row_title, transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=13, fontweight="bold")
        if rule == 0:
            ax.set_title(name, fontsize=14, fontweight="bold", pad=24)
    bar = fig.colorbar(im, ax=axes[rule], shrink=0.9, pad=0.015, aspect=18)
    bar.set_label("RMSE", fontsize=11)
    bar.ax.tick_params(labelsize=9)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(args.res, f"fig2_heatmap_rmse.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")

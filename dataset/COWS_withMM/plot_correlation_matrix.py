"""
Plot the Gaussian-copula correlation matrix of the fitted Osprey parameters
for the joint (OCC + PAR + PFC) dataset.

The matrix is the one findParamDist.py --findCorr saved and that
sim_COWS.py sampled from: the Pearson correlation of the normal-score
transformed fitted parameters (30 subjects, 95 variables).

Colormap: +1 = blue, 0 = white, -1 = red.

Usage (from the repository root):
    python dataset/COWS_withMM/plot_correlation_matrix.py
    python dataset/COWS_withMM/plot_correlation_matrix.py --region OCC
    python dataset/COWS_withMM/plot_correlation_matrix.py --only ampl   # amplitudes only
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.io import loadmat

HERE = os.path.dirname(os.path.abspath(__file__))

# Red (-1) -> white (0) -> blue (+1)
CMAP = LinearSegmentedColormap.from_list("red_white_blue", ["#c62828", "#ffffff", "#1565c0"])


def load_corr(path):
    mat = loadmat(path, simplify_cells=True)
    corr = np.asarray(mat["corr"], dtype=float)
    labels = [str(l).strip() for l in np.atleast_1d(mat["labels"])]
    assert corr.shape == (len(labels), len(labels)), (corr.shape, len(labels))
    return corr, labels


def plot_corr(corr, labels, title, out_base):
    n = len(labels)
    size = max(8, 0.17 * n + 3)
    fs = 6 if n > 50 else 10
    fig, ax = plt.subplots(figsize=(size, size))

    im = ax.imshow(corr, cmap=CMAP, vmin=-1, vmax=1, interpolation="nearest")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fs)
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_title(title, fontsize=12, pad=12)

    # Thin separators between parameter families (ampl | ph0/ph1/gaussLB | lorentzLB | freqShift | globals)
    family = [l.rsplit("_", 1)[-1] if "_" in l and l.rsplit("_", 1)[-1] in
              ("ampl", "lorentzLB", "freqShift") else "global" for l in labels]
    for i in range(1, n):
        if family[i] != family[i - 1]:
            ax.axhline(i - 0.5, color="0.4", lw=0.6)
            ax.axvline(i - 0.5, color="0.4", lw=0.6)

    # colorbar axis appended to the heatmap axis, so it has exactly the heatmap height
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.15)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Correlation (normal-score / Gaussian copula)")
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{out_base}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        print(f"Saved {out_base}.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="ALL", choices=["ALL", "OCC", "PAR", "PFC"])
    parser.add_argument("--only", default=None, choices=["ampl", "lorentzLB", "freqShift"],
                        help="Plot only one parameter family, e.g. the amplitudes.")
    args = parser.parse_args()

    corr_path = os.path.join(HERE, "fits", args.region, "correlation_matrix.mat")
    corr, labels = load_corr(corr_path)
    name = "OCC + PAR + PFC" if args.region == "ALL" else args.region
    out_base = os.path.join(HERE, f"correlation_matrix_{args.region}")
    what = "fitted parameters"
    if args.only:
        keep = [i for i, l in enumerate(labels) if l.endswith("_" + args.only)]
        corr = corr[np.ix_(keep, keep)]
        labels = [labels[i].rsplit("_", 1)[0] for i in keep]  # e.g. "NAA_ampl" -> "NAA"
        out_base += f"_{args.only}"
        what = {"ampl": "fitted amplitudes", "lorentzLB": "fitted Lorentzian linewidths",
                "freqShift": "fitted frequency shifts"}[args.only]
    plot_corr(corr, labels,
              title=f"Correlation matrix of {what} ({name}, {len(labels)} variables)",
              out_base=out_base)

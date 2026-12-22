"""
Plot the correlation matrix of the parameters sampled for the foundations dataset
(10 000 spectra from the joint OCC + PAR + PFC fits, with SNRs and CRLBs).

The sampled MRS-Sim parameters are mapped back to the 95 Osprey variables in the
same order as fits/ALL/correlation_matrix.mat, and their correlation is computed
the same way as the fitted matrix: Pearson correlation of normal scores
(Gaussian copula). The figures can therefore be compared directly with
../correlation_matrix_ALL*.png.

Mapping (Osprey -> MRS-Sim params):
    <M>_ampl -> params[<m>]          <M>_lorentzLB -> params['d'][:, i]
    <M>_freqShift -> params['f_shifts'][:, i]
    ph0 -> phi0   ph1 -> phi1   gaussLB -> g[:, 0] (shared by all lines)
    global_freqShift -> f_shift      Cr_SNR -> snr
Note: sim_COWS.py overwrites snr with uniform(5, 30) after sampling, so the
Cr_SNR row/column is expected to be ~0.

Colormap: +1 = blue, 0 = white, -1 = red.

Usage (from the repository root):
    python dataset/COWS_withMM/foundations/plot_correlation_matrix.py
    python dataset/COWS_withMM/foundations/plot_correlation_matrix.py --only ampl
"""
import argparse
import os
import sys

import numpy as np
from scipy.io import loadmat
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from plot_correlation_matrix import load_corr, plot_corr  # noqa: E402

PER_LINE = {"ampl": None, "lorentzLB": "d", "freqShift": "f_shifts"}
GLOBAL = {"ph0": "phi0", "ph1": "phi1", "global_freqShift": "f_shift", "Cr_SNR": "snr"}


def sampled_matrix(params, labels):
    metabs = [l[:-len("_ampl")] for l in labels if l.endswith("_ampl")]
    # The per-line arrays (d, f_shifts) follow the basis-set order, i.e. the order of the
    # amplitude keys in params (alphabetical), which differs from the Osprey order.
    basis_order = [k for k in params if np.ndim(params[k]) == 1 and k.lower() in
                   {m.lower() for m in metabs}]
    assert sorted(basis_order) == sorted(m.lower() for m in metabs), (metabs, basis_order)
    col = {m: basis_order.index(m.lower()) for m in metabs}

    X = np.empty((np.asarray(params["snr"]).shape[0], len(labels)))
    for j, lab in enumerate(labels):
        if lab == "gaussLB":
            X[:, j] = np.asarray(params["g"])[:, 0]
        elif lab in GLOBAL:
            X[:, j] = np.asarray(params[GLOBAL[lab]])
        else:
            m, fam = lab.rsplit("_", 1)
            if PER_LINE[fam] is None:
                X[:, j] = np.asarray(params[m.lower()])
            else:
                X[:, j] = np.asarray(params[PER_LINE[fam]])[:, col[m]]
    return X


def normal_score_corr(X):
    n = X.shape[0]
    Z = norm.ppf(np.apply_along_axis(rankdata, 0, X) / (n + 1))
    return np.corrcoef(Z, rowvar=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, choices=["ampl", "lorentzLB", "freqShift"])
    args = parser.parse_args()

    _, labels = load_corr(os.path.join(os.path.dirname(HERE), "fits", "ALL", "correlation_matrix.mat"))
    fitted, _ = load_corr(os.path.join(os.path.dirname(HERE), "fits", "ALL", "correlation_matrix.mat"))
    params = loadmat(os.path.join(HERE, "dataset_spectra_0.mat"), simplify_cells=True,
                     variable_names=["params"])["params"]
    X = sampled_matrix(params, labels)
    corr = normal_score_corr(X)

    off = ~np.eye(len(labels), dtype=bool)
    keep_cmp = [i for i, l in enumerate(labels) if l != "Cr_SNR"]
    d = np.abs(corr - fitted)[np.ix_(keep_cmp, keep_cmp)][off[np.ix_(keep_cmp, keep_cmp)]]
    print(f"Sampled vs fitted correlation (excluding Cr_SNR): "
          f"mean |diff| {d.mean():.3f}, max |diff| {d.max():.3f}")

    out_base = os.path.join(HERE, "correlation_matrix_foundations")
    what = "sampled parameters"
    if args.only:
        keep = [i for i, l in enumerate(labels) if l.endswith("_" + args.only)]
        corr = corr[np.ix_(keep, keep)]
        labels = [labels[i].rsplit("_", 1)[0] for i in keep]
        out_base += f"_{args.only}"
        what = {"ampl": "sampled amplitudes", "lorentzLB": "sampled Lorentzian linewidths",
                "freqShift": "sampled frequency shifts"}[args.only]
    plot_corr(corr, labels,
              title=f"Correlation matrix of {what} (foundations, n = {X.shape[0]}, "
                    f"{len(labels)} variables)",
              out_base=out_base)

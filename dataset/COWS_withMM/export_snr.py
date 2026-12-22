"""
Export the metabolite-level SNRs (and target SNR) from a simulated dataset into a small .mat/.csv.

    python dataset/COWS_withMM/export_snr.py dataset/COWS_withMM/spectra_ALL_SNR/dataset_spectra_0.mat

SNR definitions (both linear, signal / one standard deviation of the noise):
    spectral: max(real(spectrum of the metabolite)) / std of the frequency-domain noise
    power:    |FID[0]| of the metabolite / std of the time-domain noise
target_snr is the sampled SNR of the snr_metab (Cr), defined like 'spectral'.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

path = sys.argv[1]
m = loadmat(path, simplify_cells=True, variable_names=["SNR", "params", "quantities"])
names = list(m["params"].keys())[:np.asarray(m["SNR"]["spectral"]).shape[1]]  # metabolite columns come first
spectral = np.asarray(m["SNR"]["spectral"], dtype=float)
power = np.asarray(m["SNR"]["power"], dtype=float)
target = np.asarray(m["params"]["snr"], dtype=float).ravel()

base = os.path.splitext(path)[0] + "_SNR"
savemat(base + ".mat", {"metabolites": np.array(names, dtype=object), "spectral_SNR": spectral,
                        "power_SNR": power, "target_SNR": target}, do_compression=True)
df = pd.concat([pd.DataFrame({"target_SNR": target}),
                pd.DataFrame(spectral, columns=[f"{n}_spectralSNR" for n in names]),
                pd.DataFrame(power, columns=[f"{n}_powerSNR" for n in names])], axis=1)
df.to_csv(base + ".csv", index_label="spectrum")
print(f"Saved {base}.mat and {base}.csv  ({len(target)} spectra, {len(names)} metabolites)")

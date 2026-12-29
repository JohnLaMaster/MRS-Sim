"""Numerical checks of the coil drifts, first-order coil phase, frequency shift and zero filling."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from src import engine  # noqa: E402

CFG = json.load(open(REPO / 'src' / 'config' / 'cows_withMM_ALL.json'))
CFG.update(num_coils=2, coil_fshift=True, coil_phi0=True, coil_phi1=True)
BUILT = engine.build(CFG)
PM, IND = BUILT[3], BUILT[5]
T = PM.t.squeeze().double().numpy()
L, DT = T.size, T[1] - T[0]


def fid(n=1):
    f = torch.zeros(1, n, 2, L)
    f[..., 0, :] = torch.exp(-torch.as_tensor(T, dtype=torch.float32) / 0.2)
    return f


def peak_hz(f):
    z = (f[..., 0, :] + 1j * f[..., 1, :]).reshape(-1, L).numpy()
    fr = np.fft.fftshift(np.fft.fftfreq(L, DT))
    return fr[np.abs(np.fft.fftshift(np.fft.fft(z, axis=-1), axes=-1)).argmax(-1)]


def test_coil_freq_drift_is_in_hz():
    assert abs(peak_hz(PM.coil_freq_drift(fid(), torch.tensor([[10.]])))[0] - 10) <= 1 / (L * DT)


def test_coil_phi0_drift_is_in_degrees():
    one = torch.zeros(1, 1, 2, L)
    one[..., 0, :] = 1
    a = PM.coil_phi0_drift(one, torch.tensor([[10.]]))
    b = PM.zero_order_phase(one, torch.tensor([[10.]]))
    assert torch.allclose(a, b, atol=1e-6)


def test_coil_phi1_drift_matches_first_order_phase():
    a = PM.coil_phi1_drift(fid(2), torch.tensor([[3., -3.]]))
    assert torch.allclose(a[:, 0], PM.first_order_phase(fid(), torch.tensor([[3.]]))[:, 0], atol=1e-5)
    assert torch.allclose(a[:, 1], PM.first_order_phase(fid(), torch.tensor([[-3.]]))[:, 0], atol=1e-5)


def test_frequency_shift_keeps_the_parameters():
    params = torch.zeros(1, IND['overall'][-1] + 1)
    params[:, IND['f_shift']] = 0.1
    out = PM.frequency_shift(fid(), param=params[:, IND['f_shift']])
    assert float(params[0, IND['f_shift']]) == np.float32(0.1)
    assert abs(peak_hz(out)[0] - 0.1 * float(PM.carrier_frequency)) <= 1 / (L * DT)


def test_zero_fill():
    assert PM.zero_fill(fid=fid(), fill=2 * L).shape[-1] == 2 * L


def test_snr_reference_options():
    base = {k: v for k, v in CFG.items() if k not in ('param_distributions', 'corr_matrix')}   # no copula SNR
    base.update(num_coils=1, totalEntries=2)
    out = {}
    for metab, part in (('Cr', 'real'), ('Cr', 'magnitude'), ('all', 'real')):
        b = engine.build(dict(base, snr_metab=metab, snr_part=part))
        pm = b[3]
        fid = pm.modulate(fids=pm.syn_basis_fids, params=torch.ones(1, len(b[5]['metabolites'])))
        out[(metab, part)] = float(pm.line_summing(fid=fid, params=None, mm=pm.MM)[2].squeeze())
    assert out[('Cr', 'magnitude')] >= out[('Cr', 'real')] > 0
    assert out[('all', 'real')] > out[('Cr', 'real')]


def test_copula_snr_sets_the_definition():
    rc = engine.runtime_config(dict(CFG, snr_metab='all', snr_part='magnitude'))
    assert (rc['snr_metab'], rc['snr_part']) == ('Cr', 'real')    # the COWS copula samples Cr_SNR

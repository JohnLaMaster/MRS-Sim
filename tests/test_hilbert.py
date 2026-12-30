"""HilbertTransform gives the complex spectrum of a causal FID in this code's FFT convention."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aux.aux import Fourier_Transform, HilbertTransform, inv_Fourier_Transform  # noqa: E402

N, SW = 1024, 2000.


def _spectrum(n, decay):
    t = torch.arange(n, dtype=torch.float64) / SW
    z = torch.exp((2j * np.pi * 100 - decay) * t)
    return Fourier_Transform(torch.stack([z.real, z.imag]).reshape(1, 2, n))


def test_short_fid_is_recovered():
    s = _spectrum(N, 60.)                                   # decays well within N/2 points
    h = HilbertTransform(s[:, :1])
    assert torch.allclose(h[:, 0], s[:, 0])
    assert torch.allclose(h[:, 1], s[:, 1], atol=1e-6 * float(s.abs().max()))
    fid = inv_Fourier_Transform(h)[0]
    assert float((fid[:, N // 2:] ** 2).sum()) < 1e-12 * float((fid ** 2).sum())


def test_twice_finer_grid_keeps_the_whole_fid():
    s = _spectrum(N, 5.)                                    # still sizeable at the end of the acquisition
    t = torch.arange(2 * N, dtype=torch.float64) / SW
    z = torch.exp((2j * np.pi * 100 - 5.) * t); z[N:] = 0   # the same FID, sampled on a 2x finer spectral grid
    fine = Fourier_Transform(torch.stack([z.real, z.imag]).reshape(1, 2, 2 * N))
    h = HilbertTransform(fine[:, :1], length=N)
    assert h.shape[-1] == N
    assert torch.allclose(h, s, atol=1e-8 * float(s.abs().max()))
    # without the finer grid the FID is cut at N/2 and the imaginary part is off
    assert not torch.allclose(HilbertTransform(s[:, :1])[:, 1], s[:, 1], atol=1e-3 * float(s.abs().max()))

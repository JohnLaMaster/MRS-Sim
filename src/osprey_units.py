"""
Osprey fit parameters -> MRS-Sim conventions.

Osprey (fit_OspreyParamsToModel.m) models every basis function as
    basis(t) * exp(-1i * freqShift * t) * exp(-lorentzLB * t) * exp(-gaussLB * t^2)
so its per-metabolite ``freqShift`` is an angular frequency (rad/s; the comments say "Hz") with the opposite
sign to MRS-Sim, which adds a shift f [Hz] as exp(+1i * 2*pi * f * t). In MRS-Sim units:

    freqShift_Hz = -freqShift_Osprey / (2*pi)

``global_freqShift`` (osp_exportParams: Osprey's QM ``freqShift`` = the cross-correlation ``refShift``) is
already in Hz and is not converted; ``lorentzLB`` and ``gaussLB`` enter both models the same way
(d in exp(-d t), g in exp(-g t^2)) and need no conversion either.

findParamDist converts on reading and writes ``parameter_units.json`` next to its distributions. Fits made
before (no such file) are still in Osprey units; the engine converts their draws instead.
"""
import json
import math
import os

UNITS_FILE = 'parameter_units.json'
UNITS = {'freqShift': 'Hz, MRS-Sim sign: -Osprey freqShift / (2 pi)', 'global_freqShift': 'Hz',
         'lorentzLB': 's^-1 (d in exp(-d t))', 'gaussLB': 's^-2 (g in exp(-g t^2))', 'ph0': 'deg',
         'ph1': 'deg/ppm', 'convention': 'mrssim-1'}


def is_line_shift(key: str) -> bool:
    """A per-metabolite shift (Osprey 'freqShift' or a label 'NAA_freqShift'), not the global one."""
    return key.endswith('freqShift') and not key.startswith('global')


def convert(key: str, values):
    """Osprey values of one parameter -> MRS-Sim units (a copy; unchanged unless it needs converting)."""
    if is_line_shift(key):
        return -values / (2 * math.pi)
    return values


def write_units(folder: str):
    with open(os.path.join(folder, UNITS_FILE), 'w') as f:
        json.dump(UNITS, f, indent=2)


def in_mrssim_units(distributions_json: str) -> bool:
    """True if a findParamDist output was fitted on converted values (it has parameter_units.json)."""
    p = os.path.join(os.path.dirname(os.path.abspath(distributions_json)), UNITS_FILE)
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return json.load(f).get('convention') == 'mrssim-1'


SYMMETRIC = {'norm', 'cauchy', 'laplace', 'logistic', 't', 'hypsecant', 'gennorm', 'cosine', 'uniform'}


def convert_spec(spec: dict, n: int = 20000, seed: int = 0) -> dict:
    """A fitted line-shift distribution in Osprey units -> the distribution of -x / (2 pi).
    Exact for location-scale families that are symmetric (or uniform); otherwise a skew-normal fitted to
    converted draws (only the GUI's copy of a fitted spec uses this: the engine converts draws exactly)."""
    import numpy as np
    from scipy import stats
    name, kw = next(iter(spec.items()))
    a = 1 / (2 * math.pi)
    if name in SYMMETRIC:
        kw = dict(kw)
        if name == 'uniform':
            lo, sc = kw.get('loc', 0.0), kw.get('scale', 1.0)
            kw['loc'], kw['scale'] = -(lo + sc) * a, sc * a
        else:
            kw['loc'], kw['scale'] = -kw.get('loc', 0.0) * a, kw.get('scale', 1.0) * a
        return {name: kw}
    try:
        from .distributions import resolve
    except ImportError:   # src/ on the path (findParamDist.py)
        from distributions import resolve
    x = -resolve(name)(**kw).rvs(size=n, random_state=np.random.default_rng(seed)) * a
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [0.5, 99.5])
    s, loc, scale = stats.skewnorm.fit(x[(x >= lo) & (x <= hi)])
    return {'skewnorm': {'a': float(s), 'loc': float(loc), 'scale': float(scale)}}

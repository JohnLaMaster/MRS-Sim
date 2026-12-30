"""
One entry point for running MRS-Sim from a config, used by the GUI and the CLI.

    python -m src.engine --config my_config.json --savedir ./dataset/run1 \
        --totalEntries 10000 --stepSize 1000 --batchSize 10000 --seed 1

What it adds on top of ``mainFcns.prepare`` / ``mainFcns.simulate``:

* Parameter sampling from the config's ``"sampling"`` section. Every parameter
  label (the same labels findParamDist writes, e.g. ``NAA_ampl``,
  ``NAA_lorentzLB``, ``NAA_freqShift``, ``gaussLB``, ``global_freqShift``,
  ``ph0``, ``ph1``, plus ``gaussLB_MM`` and ``SNR``) comes from one of:

  - the Gaussian copula (``"copula": {"distributions": <json>, "corr_matrix": <mat>}``);
  - an independent distribution in findParamDist format,
    e.g. ``{"norm": {"loc": 1.0, "scale": 0.3}}`` (any scipy.stats name);
  - a fixed value, ``{"fixed": 0.0}``.

  Overrides in ``"sampling": {"parameters": {...}}`` replace the copula for
  those labels; the copula is marginalised over the remaining labels. Labels
  given nowhere keep the default ranges (metabolite database / ``"parameters"``).
  Legacy configs with ``param_distributions`` / ``corr_matrix`` keep working.

* Spectral series (``"series": {"members": [{"label": "TE80", "PM_basis_set": "..."}]}``): every sampled
  draw is simulated again with each member's basis set, so the series share concentrations, line widths,
  shifts, phases and SNR. Members go to ``<savedir>/series/<label>/``; the reference stays in ``<savedir>``.
* Machine-readable progress lines on stdout, prefixed with ``@@MRSSIM ``.
* The config actually used is written next to the output (``config_used.json``).
"""
import argparse
import copy
import json
import os
import re
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import scipy.io as sio
import torch
from scipy import stats

from .aux.sample_from_fitted_dist import resolve_column_targets, sample_from_copula
from .mainFcns import prepare, simulate
from .distributions import is_known, resolve
from .osprey_units import in_mrssim_units, is_line_shift
from . import ties as tie_mod

__all__ = ['DEFAULT_NAME_MAP', 'SUFFIX_TO_IND', 'GLOBAL_PARAM_MAP', 'runtime_config',
           'build', 'sample_parameters', 'parameter_summary', 'run', 'preview', 'detect_devices']

PROGRESS_PREFIX = '@@MRSSIM '
GAMMA_1H = 42.577  # MHz/T

# Osprey / findParamDist label -> MRS-Sim index name. Overridable via config "name_map".
DEFAULT_NAME_MAP = {"Cr_SNR": "snr", "SNR": "snr"}
SUFFIX_TO_IND = {"lorentzLB": "d", "freqShift": "f_shifts", "ph0": "phi0", "ph1": "phi1"}
GLOBAL_PARAM_MAP = {"g": "gaussLB", "f_shift": "global_freqShift"}
SPECIAL_KEYS = ('gaussLB_MM',)  # handled here, not by the generic resolver

# Frequency-shift units. "fshift_units": {"freqShift": "Hz", "global_freqShift": "Hz", "coil_fshift": "Hz"}
# says what the config's values mean; the model works in ppm (line and global shifts) and Hz (coil drifts).
# Copula draws are always in Hz. Without a unit, ranges in "parameters" are read as ppm when every value is
# within FSHIFT_PPM_MAX and as Hz otherwise; distributions in "sampling" are read as Hz.
FSHIFT_FAMILIES = {'freqShift': ('f_shifts', 'ppm'), 'global_freqShift': ('f_shift', 'ppm'),
                   'coil_fshift': ('coil_fshift', 'Hz')}   # family: ("parameters" key, model unit)
FSHIFT_PPM_MAX = 0.1
COIL_PHI1_DEFAULT = [-5.0, 5.0]   # degrees per ppm, per transient


def emit(kind, **data):
    """Print one progress record for the GUI (one JSON object per line)."""
    print(PROGRESS_PREFIX + json.dumps({'kind': kind, **data}, default=float), flush=True)


def detect_devices():
    """List compute devices: always 'cpu', plus CUDA / Apple MPS when usable."""
    devices = ['cpu']
    try:
        if torch.cuda.is_available():
            devices += [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    try:
        if torch.backends.mps.is_available():
            devices.append('mps')
    except Exception:
        pass
    return devices


# --------------------------------------------------------------------------
# Config handling
# --------------------------------------------------------------------------
def runtime_config(cfg: dict) -> dict:
    """Copy of the config with switched-off components removed, as simulate() expects."""
    cfg = copy.deepcopy(cfg)
    if not cfg.get('baseline', True):
        cfg.pop('baseline_cfg', None)
    if not cfg.get('reswater', True):
        cfg.pop('resWater_cfg', None)
    cfg.setdefault('NIfTIMRS', False)
    cfg.setdefault('drop_prob', 0.0)
    cfg.setdefault('snr_metab', None)   # None: the model uses wrt_metab
    met = copula_snr_metab(cfg)
    if met:   # the copula's SNR was measured on this metabolite (real part): simulate the same definition
        cfg['snr_metab'], cfg['snr_part'] = met, 'real'
    if cfg.get('coil_phi1'):
        cfg.setdefault('parameters', {}).setdefault('coil_phi1', list(COIL_PHI1_DEFAULT))
    pars = cfg.get('parameters') or {}
    for fam, (key, model_unit) in FSHIFT_FAMILIES.items():
        if key in pars:
            pars[key] = convert_fshift(pars[key], fshift_unit(cfg, fam, pars[key]), model_unit, cfg)
    return cfg


def fshift_unit(cfg: dict, family: str, values=None) -> str:
    """'Hz' or 'ppm': the unit of a frequency-shift family's values in this config."""
    unit = (cfg.get('fshift_units') or {}).get(family)
    if unit in ('Hz', 'ppm'):
        return unit
    if values is not None:
        v = np.abs(np.asarray(values, dtype=float))
        return 'ppm' if v.size and v.max() <= FSHIFT_PPM_MAX else 'Hz'
    return 'Hz'


def convert_fshift(values, unit: str, to: str, cfg: dict):
    """Hz <-> ppm with the carrier frequency B0 x 42.577 MHz/T; lists stay lists."""
    if unit == to:
        return values
    mhz = float(cfg.get('B0', 3.0)) * GAMMA_1H
    f = mhz if to == 'Hz' else 1.0 / mhz
    return [float(v) * f for v in values] if isinstance(values, (list, tuple)) else float(values) * f


def _sampling_section(cfg: dict) -> dict:
    s = copy.deepcopy(cfg.get('sampling') or {})
    if 'copula' not in s and cfg.get('param_distributions') and cfg.get('corr_matrix'):
        # legacy sim_COWS-style config
        s['copula'] = {'distributions': cfg['param_distributions'],
                       'corr_matrix': cfg['corr_matrix']}
    s.setdefault('parameters', {})
    if 'SNR' not in s['parameters'] and 'snr' in cfg and not s.get('copula'):
        lo, hi = cfg['snr']
        s['parameters']['SNR'] = {'uniform': {'loc': lo, 'scale': hi - lo}}
    return s


def copula_snr_label(cfg: dict):
    """The copula's SNR label (e.g. Cr_SNR) when the copula supplies the SNR, else None."""
    s = _sampling_section(cfg)
    cop = s.get('copula') or {}
    if 'SNR' in s['parameters'] or not cop.get('distributions'):
        return None
    try:
        with open(cop['distributions']) as f:
            keys = list(json.load(f))
    except (OSError, ValueError):
        return None
    return next((k for k in keys if k.endswith('_SNR')), None)


def copula_snr_metab(cfg: dict):
    """The metabolite(s) of the copula's SNR in this config's names (Cr_SNR -> 'Cr'; tCr -> 'Cr,PCr')."""
    label = copula_snr_label(cfg)
    if not label:
        return None
    met = label[:-len('_SNR')]
    names = {m.lower(): m for m in cfg.get('metabolites') or []}
    if met.lower() in names:
        return names[met.lower()]
    parts = {'tcr': ('cr', 'pcr'), 'tnaa': ('naa', 'naag'), 'tcho': ('gpc', 'pch')}.get(met.lower())
    if parts and all(p in names for p in parts):
        return ','.join(names[p] for p in parts)
    return None


def copula_ties(cop) -> list:
    """Ties applied before the copula was fitted: "ties" in the copula section, else ties.json next to
    its distributions (written by findParamDist --ties)."""
    if not cop:
        return []
    if cop.get('ties') is not None:
        return list(cop['ties'])
    p = cop.get('distributions')
    p = os.path.join(os.path.dirname(p), 'ties.json') if p else None
    if p and os.path.isfile(p):
        with open(p) as f:
            return json.load(f)
    return []


def build(cfg: dict):
    """Build the physics model. Returns prepare()'s tuple."""
    return prepare(runtime_config(cfg))


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------
def _draw(spec, n):
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f'Expected one distribution spec, got {spec}')
    name, kw = next(iter(spec.items()))
    if name == 'fixed':
        return np.full(n, float(kw), dtype=np.float32)
    if not is_known(name):
        raise ValueError(f'Unknown distribution: {name}')
    return np.asarray(resolve(name)(**kw).rvs(size=n), dtype=np.float32).reshape(n)


def _flat(target):
    return list(target) if isinstance(target, (list, tuple)) else [target]


def _metabolite_lines(ind):
    """Metabolite names in index order (the order of ind['d'], ind['g'], ind['f_shifts'])."""
    met = set(ind['metabolites'])
    return [k for k, v in ind.items() if isinstance(v, int) and v in met]


def sample_parameters(cfg: dict, built, n: int = None, seed: int = None, log=print):
    """
    Draw the parameter matrix [n, n_params] in physical units.
    Returns (params, info) where info lists the source of every label.
    """
    config, _, _, pm, _, ind, _, total = built
    n = int(n or total)
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    maps = dict(name_map={**DEFAULT_NAME_MAP, **(cfg.get('name_map') or {})},
                global_param_map=GLOBAL_PARAM_MAP, suffix_to_ind=SUFFIX_TO_IND)
    s = _sampling_section(cfg)
    overrides = s['parameters']

    # Defaults: uniform within the model's min/max ranges
    width = ind['overall'][-1] + 1
    params = pm.quantify_params(torch.rand(n, pm.min_ranges.shape[1]))[:, :width].contiguous()
    written, info = set(), {}

    def targets_of(keys):
        out = {}
        for k in keys:
            try:
                out[k] = _flat(resolve_column_targets([k], ind, **maps)[0])
            except KeyError:
                out[k] = None
        return out

    over_targets = targets_of([k for k in overrides if k not in SPECIAL_KEYS])
    taken = {c for t in over_targets.values() if t for c in t}

    # 1) Gaussian copula over every label not overridden and present in this model
    cop = s.get('copula')
    cop_ties, given = copula_ties(cop), {}
    virtual = {l for t in cop_ties for l in tie_mod.derived_labels(t)}
    if cop and cop.get('distributions'):
        with open(cop['distributions']) as f:
            dist_db = json.load(f)
        cop_targets = targets_of([k for k in dist_db if k not in virtual])
        keep = {k: v for k, v in dist_db.items()
                if k in virtual or (cop_targets[k] is not None and not (set(cop_targets[k]) & taken))}
        skipped = [k for k in dist_db if k not in keep]
        if skipped:
            log(f'copula: {len(skipped)} labels not used (overridden or not in this model)')
        if keep:
            with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as tmp:
                json.dump(keep, tmp)
            used_virtual = [k for k in keep if k in virtual]
            try:
                params = sample_from_copula(ind=ind, params=params, dist_json_path=tmp.name,
                                            corr_matrix=cop['corr_matrix'], virtual=used_virtual, **maps)
            finally:
                os.unlink(tmp.name)
            if used_virtual:
                params, given = params
            for k in keep:
                if k not in virtual:
                    written.update(cop_targets[k])
                info[k] = 'copula'
            if not in_mrssim_units(cop['distributions']):
                # fitted before findParamDist converted Osprey's line shifts (rad/s, opposite sign): convert
                # the draws, which keeps their correlations with every other label
                shifted = [k for k in keep if is_line_shift(k) and k not in virtual]
                for k in shifted:
                    for c in cop_targets[k]:
                        params[:, c] = -params[:, c] / (2 * np.pi)
                if shifted:
                    log(f'copula: {len(shifted)} line shifts converted from Osprey rad/s to Hz (-f / 2π)')

    # 2) Independent distributions and fixed values
    line_cols, glob_col = set(_flat(ind['f_shifts'])), ind['f_shift']
    in_ppm = set()   # shift columns given in ppm: not converted below
    for k, spec in overrides.items():
        if k in SPECIAL_KEYS:
            continue
        cols = over_targets[k]
        if cols is None:
            log(f'skipping {k}: not in this model')
            continue
        x = torch.as_tensor(_draw(spec, n))
        for c in cols:
            params[:, c] = x
        written.update(cols)
        info[k] = next(iter(spec))
        fam = 'global_freqShift' if glob_col in cols else ('freqShift' if set(cols) & line_cols else None)
        if fam and fshift_unit(cfg, fam) == 'ppm':
            in_ppm.update(cols)

    # 3) Separate Gaussian broadening for MM / lipid lines
    if 'gaussLB_MM' in overrides:
        names = _metabolite_lines(ind)
        cols = [ind['g'][i] for i, m in enumerate(names) if m.startswith(('mm', 'lip'))]
        if cols:
            x = torch.as_tensor(_draw(overrides['gaussLB_MM'], n))
            for c in cols:
                params[:, c] = x
            info['gaussLB_MM'] = next(iter(overrides['gaussLB_MM']))

    # Line shifts (per line and global) are given in Hz; the model uses ppm
    for c in list(ind['f_shifts']) + [ind['f_shift']]:
        if c in written and c not in in_ppm:
            params[:, c] /= (config.B0 * GAMMA_1H)

    # Metabolite ties (Glx = Glu + Gln, ...): copula ties first, then the config's own
    all_ties = cop_ties + [t for t in (s.get('ties') or []) if t.get('name') not in {c.get('name') for c in cop_ties}]
    if all_ties:
        info.update(tie_mod.apply(params, all_ties, cols=lambda l: targets_of([l])[l], n=n, draw=_draw,
                                  given=given, log=log))

    # Cr/PCr split basis sets share amplitudes
    if 'crno391' in ind and 'cr391' in ind:
        params[:, ind['crno391']] = params[:, ind['cr391']]
    if 'pcrno393' in ind and 'pcr393' in ind:
        params[:, ind['pcrno393']] = params[:, ind['pcr393']]

    # Components that are switched off are fixed at zero
    def zero(key):
        for c in _flat(ind[key]):
            params[:, c] = 0.0
    if not cfg.get('phi0', False): zero('phi0')
    if not cfg.get('phi1', False): zero('phi1')
    if not cfg.get('fshift_g', False): zero('f_shift')
    if not cfg.get('fshift_i', False): zero('f_shifts')
    if not cfg.get('b0', False):
        zero('b0'); zero('b0_dir')
    if not cfg.get('eddy', False): zero('ecc')
    if cfg.get('num_coils', 1) <= 1:
        for key in ('coil_snr', 'coil_sens', 'coil_fshift', 'coil_phi0', 'coil_phi1'):
            if key in ind: zero(key)
    return params, info


# --------------------------------------------------------------------------
# Summary of what was sampled (used by the MRSsynMRS report)
# --------------------------------------------------------------------------
def _stats(x) -> dict:
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {}
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {'min': float(x.min()), 'max': float(x.max()), 'mean': float(x.mean()),
            'std': float(x.std()), 'p2.5': float(lo), 'p97.5': float(hi)}


BASIS_PREBROADENING = 1.0  # s^-1: PhysicsModel multiplies every basis FID by exp(-1 * t)


def _voigt_fwhm(d, g):
    """FWHM [Hz] of exp(-(d + 1) t) * exp(-g t^2), including the basis pre-broadening
    (Olivero & Longbothum approximation)."""
    fl = (np.asarray(d) + BASIS_PREBROADENING) / np.pi
    fg = 2.0 * np.sqrt(np.clip(np.asarray(g), 0, None) * np.log(2)) / np.pi
    return 0.5346 * fl + np.sqrt(0.2166 * fl ** 2 + fg ** 2)


def parameter_summary(params, built, cfg: dict, info: dict = None) -> dict:
    """
    Ranges of the sampled parameters in physical units, per component and globally.
    Lorentzian damping d enters as exp(-d t), so T2 = 1/d; Gaussian g as exp(-g t^2).
    """
    config, ind = built[0], built[5]
    p = params.numpy() if hasattr(params, 'numpy') else np.asarray(params)
    hz_per_ppm = float(config.B0) * GAMMA_1H
    case = {m.lower(): m for m in cfg.get('metabolites', [])}
    lines = _metabolite_lines(ind)
    comps = {}
    for i, m in enumerate(lines):
        name = case.get(m, m)
        d, g = p[:, ind['d'][i]], p[:, ind['g'][i]]
        comps[name] = {
            'mm': m.startswith(('mm', 'lip')),
            'ampl': _stats(p[:, ind[m]]),
            'lorentz_d': _stats(d),
            'T2_ms': _stats(1000.0 / d[d > 0]) if np.any(d > 0) else {},
            'gauss_g': _stats(g),
            'fwhm_Hz': _stats(_voigt_fwhm(d, g)),
            'freqShift_Hz': _stats(p[:, ind['f_shifts'][i]] * hz_per_ppm),
        }
    glob = {'ph0_deg': _stats(p[:, ind['phi0']]), 'ph1_deg_per_ppm': _stats(p[:, ind['phi1']]),
            'global_freqShift_Hz': _stats(p[:, ind['f_shift']] * hz_per_ppm), 'SNR': _stats(p[:, ind['snr']])}
    if cfg.get('b0'):
        glob['b0'] = _stats(p[:, ind['b0']])
    if cfg.get('eddy'):
        glob['ecc'] = [_stats(p[:, c]) for c in _flat(ind['ecc'])]
    return {'n': int(p.shape[0]), 'hz_per_ppm': hz_per_ppm, 'components': comps, 'global': glob,
            'sources': info or {}}


# --------------------------------------------------------------------------
# Spectral series
# --------------------------------------------------------------------------
BASIS_HEADER_KEYS = (('B0', 'B0'), ('spectralwidth', 'spectralwidth'), ('TE', 'TE'), ('vendor', 'vendor'))


def series_members(cfg: dict) -> list:
    s = cfg.get('series') or {}
    return [m for m in s.get('members', []) if m.get('PM_basis_set') and m.get('enabled', True)]


def member_config(cfg: dict, member: dict) -> dict:
    """The reference config with a member's basis set (and its header values) and overrides."""
    from .gui.state import basis_info   # header reader shared with the GUI
    c = copy.deepcopy(cfg)
    c.pop('series', None)
    c['PM_basis_set'] = member['PM_basis_set']
    hdr = basis_info(member['PM_basis_set']).get('header', {})
    for src, dst in BASIS_HEADER_KEYS:
        if src in hdr:
            c[dst] = hdr[src]
    if 'Ns' in hdr:
        c['basis_fcn_length'] = int(hdr['Ns'])
    c.update(member.get('overrides') or {})
    return c


def map_parameters(params, ind_ref: dict, ind_member: dict, n_member: int):
    """Copy the reference draws into a member model's column layout, by index name."""
    out = torch.zeros(params.shape[0], n_member, dtype=params.dtype)
    missing = []
    for key, cols in ind_member.items():
        if key in ('overall', 'metabolites', 'parameters'):
            continue
        if key not in ind_ref:
            missing.append(key)
            continue
        src, dst = _flat(ind_ref[key]), _flat(cols)
        if len(src) != len(dst):
            missing.append(key)
            continue
        out[:, dst] = params[:, src]
    if missing:
        raise ValueError('the series member has components the reference lacks: ' + ', '.join(missing[:12]))
    return out


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------
def run(cfg: dict, savedir: str, totalEntries: int = None, stepSize: int = 1000,
        batchSize: int = 10000, seed: int = None, device: str = 'cpu', on_step=None, log=print,
        report: bool = False):
    """Sample, simulate and save. Returns the path prefix of the saved files."""
    cfg = copy.deepcopy(cfg)
    if totalEntries:
        cfg['totalEntries'] = int(totalEntries)
    if device != 'cpu':
        log(f'note: the physics model currently runs on the CPU; "{device}" is not used yet')
    os.makedirs(savedir, exist_ok=True)
    with open(os.path.join(savedir, 'config_used.json'), 'w') as f:
        json.dump({**cfg, '_run': {'stepSize': stepSize, 'batchSize': batchSize, 'seed': seed,
                                   'device': device, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}},
                  f, indent=2)

    cfg['_report'] = bool(report)   # JTL 30.12.26: the NIfTI-MRS export names the MRSsynMRS report
    built = build(cfg)
    config = built[0]
    params, info = sample_parameters(cfg, built, seed=seed, log=log)
    # the model rescales some columns in place (e.g. the global shift), so simulate a copy
    members = series_members(cfg)
    same_draws = bool((cfg.get('series') or {}).get('same_baseline', True))
    sim_seed = int(seed) if seed is not None else int(np.random.randint(0, 2**31 - 1))

    def reseed():   # same baseline / residual-water / noise draws for every member of a series
        if members and same_draws:
            np.random.seed(sim_seed)
            torch.manual_seed(sim_seed)

    inputs = (*built, params.clone(), getattr(config, 'baseline', None), getattr(config, 'reswater', None))
    args = SimpleNamespace(stepSize=int(stepSize), batchSize=int(batchSize), savedir=savedir)
    reseed()
    ref_step = on_step if (on_step is None or not members) else \
        (lambda d, t, o: on_step(d, t * (len(members) + 1), o))
    path = simulate(inputs, args=args, progress=ref_step)
    sio.savemat(path + '_sampled_parameters.mat', mdict={'params': params.numpy()})

    if members:
        ind_ref = built[5]
        series = {'reference': {'label': (cfg.get('series') or {}).get('reference_label') or 'reference',
                                'PM_basis_set': cfg.get('PM_basis_set'), 'TE': cfg.get('TE'), 'folder': '.'},
                  'members': [], 'same_draws': same_draws, 'seed': sim_seed}
        for k, m in enumerate(members):
            label = re.sub(r'[^\w.-]+', '_', m.get('label') or f'member{k + 1}')
            log(f'series: simulating {label} ({m["PM_basis_set"]})')
            mcfg = member_config(cfg, m)
            mcfg.pop('_report', None)   # the report is in the reference folder
            mbuilt = build(mcfg)
            mparams = map_parameters(params, ind_ref, mbuilt[5], mbuilt[5]['overall'][-1] + 1)
            mdir = os.path.join(savedir, 'series', label)
            os.makedirs(mdir, exist_ok=True)
            with open(os.path.join(mdir, 'config_used.json'), 'w') as f:
                json.dump(mcfg, f, indent=2)
            minputs = (*mbuilt, mparams.clone(), getattr(mbuilt[0], 'baseline', None),
                       getattr(mbuilt[0], 'reswater', None))
            step = None if on_step is None else (lambda d, t, o, k=k: on_step(d + (k + 1) * t, t * (len(members) + 1), o))
            reseed()
            mpath = simulate(minputs, args=SimpleNamespace(stepSize=int(stepSize), batchSize=int(batchSize),
                                                           savedir=mdir), progress=step)
            sio.savemat(mpath + '_sampled_parameters.mat', mdict={'params': mparams.numpy()})
            series['members'].append({'label': label, 'PM_basis_set': m['PM_basis_set'], 'TE': mcfg.get('TE'),
                                      'folder': os.path.join('series', label)})
        with open(os.path.join(savedir, 'series.json'), 'w') as f:
            json.dump(series, f, indent=2)
    try:
        from .database import write_bib
        log(f'references.bib: {write_bib(cfg, os.path.join(savedir, "references.bib"), report=report)} entries')
    except Exception as e:  # noqa: BLE001  (no database snapshot: the dataset is still fine)
        log(f'references.bib not written: {e}')
    with open(os.path.join(savedir, 'parameter_summary.json'), 'w') as f:
        json.dump(parameter_summary(params, built, cfg, info), f, indent=1)
    if report:
        from .mrssynmrs import generate
        for out in generate(savedir):
            log(f'MRSsynMRS report: {out}')
    return path, info


def preview(cfg: dict, n: int = 4, seed: int = None):
    """Simulate n spectra in memory (nothing kept on disk). Returns a dict of arrays."""
    cfg = copy.deepcopy(cfg)
    cfg['totalEntries'] = int(n)
    cfg['crlb'] = False
    cfg['NIfTIMRS'] = False
    cfg['fids'] = False   # the preview plots spectra; a dataset saved as FIDs ("fids": true) is time-domain
    captured = {}

    def keep(done, total, outputs):
        captured['outputs'] = outputs

    with tempfile.TemporaryDirectory() as tmp:
        built = build(cfg)
        config, pm, ind = built[0], built[3], built[5]
        params, _ = sample_parameters(cfg, built, n=n, seed=seed, log=lambda *a: None)
        inputs = (*built, params, getattr(config, 'baseline', None), getattr(config, 'reswater', None))
        simulate(inputs, args=SimpleNamespace(stepSize=n, batchSize=n, savedir=tmp), progress=keep)
    spectra, fit, baseline = captured['outputs'][:3]
    snr = params[:, ind['snr']].numpy()
    return {'ppm': pm.ppm.numpy(), 'spectra': np.asarray(spectra), 'fit': np.asarray(fit),
            'baseline': None if baseline is None else np.asarray(baseline), 'snr': snr,
            'cropRange': list(pm.cropRange)}


def _step_summary(outputs):
    spectra = np.asarray(outputs[0])
    return {'nonfinite': int((~np.isfinite(spectra)).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run an MRS-Sim simulation from a config file.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--savedir', required=True)
    ap.add_argument('--totalEntries', type=int, default=None)
    ap.add_argument('--stepSize', type=int, default=1000)
    ap.add_argument('--batchSize', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--report', action='store_true', help='also write the MRSsynMRS report (.xlsx + .pdf)')
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)

    t0, nonfinite = time.time(), 0
    total = a.totalEntries or cfg.get('totalEntries')
    total = total and total * (1 + len(series_members(cfg)))
    emit('start', total=total)

    def on_step(done, total_, outputs):
        nonlocal nonfinite
        nonfinite += _step_summary(outputs)['nonfinite']
        emit('progress', done=done, total=total_, elapsed=time.time() - t0)

    try:
        path, info = run(cfg, a.savedir, a.totalEntries, a.stepSize, a.batchSize, a.seed,
                         a.device, on_step=on_step, log=lambda m: emit('log', message=str(m)),
                         report=a.report)
    except Exception as e:  # report and fail
        emit('error', message=f'{type(e).__name__}: {e}')
        raise
    sources = {}
    for v in info.values():
        sources[v] = sources.get(v, 0) + 1
    emit('done', path=path, elapsed=time.time() - t0, nonfinite=nonfinite, sources=sources)


if __name__ == '__main__':
    sys.exit(main())

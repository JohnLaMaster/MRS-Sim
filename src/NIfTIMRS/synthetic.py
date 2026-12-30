"""The "SyntheticData" field of the NIfTI-MRS header extension (JTL 30.12.26).

A user-defined field with what was simulated and, in the main (noisy) file, the ground truth of every
spectrum. Spectrum i is voxel i along x (NIfTI dim 1), so dims 5-7 stay free. Every block of values has

    Keys    one name per value, in a fixed order
    Units   one unit per key
    Values  [n_spectra][n_keys]: row i belongs to spectrum i, column j to Keys[j] (null: not available)

Naming: <component>_<parameter> per component, <parameter> for global values; the parameter is the part
after the last underscore. Components keep the basis-set spelling (NAA, mI, MM09). Only simulated effects
get keys. Transients are numbered from 01. When a component has several spin lines, they are <C>-s<n>.

    {C}_ampl   amplitude                          a.u.
    {C}_lb     Lorentzian broadening d, exp(-d t)   s-1    (FWHM in Hz = d / pi)
    gb_met     Gaussian broadening g, exp(-g t^2), shared by the metabolites      s-2
    gb_mm      the same for the macromolecules / lipids                           s-2
    fs         global frequency shift              Hz
    {C}_fs     frequency shift of C                Hz
    snr        target SNR                          1
    phi0       zero-order phase                    deg
    phi1       first-order phase                   deg/ppm
    b0, b0_dx, b0_dy, b0_dz                        Hz
    ecc_A, ecc_tc   eddy currents                  Hz, s
    trans{kk}_snr / _sens / _fs / _phi0 / _phi1    1, 1, Hz, deg, deg/ppm

SNR blocks (SpectralMSNR, PowerMSNR) use {C}_mSNR; the OracleCRLB block uses the parameter keys plus the
combinations (tCr_ampl, ...) and the baseline spline coefficients (bl_re01, bl_im01, ...).
"""
import math
from pathlib import Path

import numpy as np

SIMULATOR = 'MRS-Sim'
GROUP_KEYS = ('mac', 'lip', 'metabolites', 'parameters', 'overall')   # summaries, not parameters


def is_mm(name: str) -> bool:
    n = name.lower()
    return 'mm' in n or 'lip' in n          # same rule as src/crlb.py


def _rows(a) -> list:
    """[n][k] array -> nested lists with 7 significant digits; NaN / inf -> None (valid JSON)."""
    a = np.asarray(a, dtype=float)
    return [[float('%.7g' % x) if math.isfinite(x) else None for x in row] for row in a.tolist()]


def _block(keys, units, cols, n) -> dict:
    vals = np.stack([np.asarray(c, dtype=float).reshape(n) for c in cols], axis=-1) if cols else np.zeros((n, 0))
    return {'Keys': list(keys), 'Units': list(units), 'Values': _rows(vals)}


def spelling(cfg: dict) -> dict:
    """lower-case name -> basis-set spelling. '_components' (the model's own list, passed by mainFcns.simulate)
    comes first: the model reorders config.metabolites when it is built (aux.order_metab)."""
    cfg = cfg or {}
    names = list(cfg.get('metabolites', [])) + list(cfg.get('_components', []))
    return {m.lower(): m for m in names}


def display(name: str, case: dict) -> str:
    return case.get(name.lower(), name)


def components(params: dict, cfg: dict) -> list:
    """(key in the .mat, display name) of every basis function, in the model's order."""
    case = spelling(cfg)
    out = []
    for k in params:
        if k == 'd':
            break
        if k not in GROUP_KEYS:
            out.append((k, display(k, case)))
    return out


def _line_names(names: list, n_lines: int) -> list:
    if n_lines == len(names):
        return list(names)
    if names and n_lines % len(names) == 0:              # several spin lines per component
        s = n_lines // len(names)
        return [f'{c}-s{i + 1}' for c in names for i in range(s)]
    return [f'line{i + 1:02d}' for i in range(n_lines)]


def parameters(params: dict, cfg: dict, cf_mhz: float, n: int) -> dict:
    """Ground-truth parameters, in MRS-Sim's order. f_shift(s) are stored in ppm: exported in Hz."""
    on = (lambda k, default: bool(cfg.get(k, default))) if cfg else (lambda k, default: True)
    comps = components(params, cfg)
    names = [c for _, c in comps]
    keys, units, cols = [], [], []

    def add(k, u, v):
        keys.append(k), units.append(u), cols.append(v)

    def mat(k):
        return np.asarray(params[k], dtype=float).reshape(n, -1)

    for k, c in comps:
        add(f'{c}_ampl', 'a.u.', mat(k)[:, 0])
    if on('broadening', True) and 'd' in params:
        d, g = mat('d'), mat('g')
        lines = _line_names(names, d.shape[1])
        for i, c in enumerate(lines):
            add(f'{c}_lb', 's-1', d[:, i])
        mm = np.array([is_mm(c) for c in lines])
        if (~mm).any():
            add('gb_met', 's-2', g[:, ~mm].mean(-1))
        if mm.any():
            add('gb_mm', 's-2', g[:, mm].mean(-1))
    if on('fshift_g', False) and 'f_shift' in params:
        add('fs', 'Hz', mat('f_shift')[:, 0] * cf_mhz)
    if on('fshift_i', False) and 'f_shifts' in params:
        fsh = mat('f_shifts')
        for i, c in enumerate(_line_names(names, fsh.shape[1])):
            add(f'{c}_fs', 'Hz', fsh[:, i] * cf_mhz)
    if on('noise', True) and 'snr' in params:
        add('snr', '1', mat('snr')[:, 0])
    if on('phi0', False) and 'phi0' in params:
        add('phi0', 'deg', mat('phi0')[:, 0])
    if on('phi1', False) and 'phi1' in params:
        add('phi1', 'deg/ppm', mat('phi1')[:, 0])
    if on('b0', False) and 'b0' in params:
        add('b0', 'Hz', mat('b0')[:, 0])
        for j, ax in enumerate('xyz'):
            add(f'b0_d{ax}', 'Hz', mat('b0_dir')[:, j])
    if on('eddy', False) and 'ecc' in params:
        add('ecc_A', 'Hz', mat('ecc')[:, 0])
        add('ecc_tc', 's', mat('ecc')[:, 1])
    nc = transients(cfg)
    if nc > 1:
        w = max(2, len(str(nc)))
        for flag, key, suffix, unit in (('', 'coil_snr', 'snr', '1'), ('coil_sens', 'coil_sens', 'sens', '1'),
                                        ('coil_fshift', 'coil_fshift', 'fs', 'Hz'),
                                        ('coil_phi0', 'coil_phi0', 'phi0', 'deg'),
                                        ('coil_phi1', 'coil_phi1', 'phi1', 'deg/ppm')):
            if (not flag or on(flag, False)) and key in params:
                v = mat(key)
                for t in range(min(nc, v.shape[1])):
                    add(f'trans{t + 1:0{w}d}_{suffix}', unit, v[:, t])
    return _block(keys, units, cols, n)


def transients(cfg: dict) -> int:
    try:
        return max(1, int((cfg or {}).get('num_coils') or 1))
    except (TypeError, ValueError):
        return 1


def msnr(snr, names: list, n: int) -> dict:
    """{'SpectralMSNR': block, 'PowerMSNR': block} for the definitions that were computed."""
    out = {}
    for src, dst in (('spectral', 'SpectralMSNR'), ('power', 'PowerMSNR')):
        a = np.asarray(snr.get(src, -1) if isinstance(snr, dict) else -1, dtype=float)
        if a.ndim != 2 or a.shape[0] != n:
            continue
        keys = [f'{c}_mSNR' for c in names[:a.shape[1]]] + [f'comp{j + 1:02d}_mSNR' for j in range(len(names), a.shape[1])]
        out[dst] = _block(keys, ['1'] * len(keys), [a[:, j] for j in range(a.shape[1])], n)
    return out


def _crlb_key(label: str, case: dict) -> tuple:
    """CRLB label of src/crlb.py -> (key, unit, factor to the exported unit); factor None: ppm -> Hz."""
    if label == 'g_metabolites':
        return 'gb_met', 's-2', 1.0
    if label == 'g_MM_lipids':
        return 'gb_mm', 's-2', 1.0
    if label == 'phi0':
        return 'phi0', 'deg', 1.0
    if label == 'phi1':
        return 'phi1', 'deg/ppm', 1.0
    if label.startswith('baseline_spline.'):
        part, i = label[len('baseline_spline.'):].rstrip(']').split('[')
        return f'bl_{"re" if part == "real" else "im"}{int(i) + 1:02d}', 'a.u.', 1.0
    name, _, what = label.rpartition('.')
    name = display(name, case)
    return {'amplitude': (f'{name}_ampl', 'a.u.', 1.0), 'd': (f'{name}_lb', 's-1', 1.0),
            'frequency_shift': (f'{name}_fs', 'Hz', None)}.get(what, (label, '', 1.0))


def oracle_crlb(crlb, info, cfg: dict, cf_mhz: float, n: int):
    """Absolute CRLBs (standard deviations, in the units of the parameters) or None."""
    if not isinstance(crlb, dict) or not isinstance(info, dict) or 'crlb' not in crlb:
        return None
    case = spelling(cfg)
    labels = [str(x) for x in np.atleast_1d(info.get('labels', []))]
    vals = np.asarray(crlb['crlb'], dtype=float).reshape(n, -1)
    combos = [str(x) for x in np.atleast_1d(info.get('combo_labels', []))]
    if combos and 'combo_crlb' in crlb:
        labels += combos
        vals = np.concatenate([vals, np.asarray(crlb['combo_crlb'], dtype=float).reshape(n, -1)], axis=-1)
    keys, units, cols = [], [], []
    for j, lab in enumerate(labels[:vals.shape[1]]):
        k, u, f = _crlb_key(lab, case)
        keys.append(k), units.append(u), cols.append(vals[:, j] * (cf_mhz if f is None else f))
    return _block(keys, units, cols, n)


def build(d: dict, cfg: dict, files: dict, commit: str = 'unknown', report: str = None) -> dict:
    """The full SyntheticData field for the main (noisy) file. d: the loaded .mat file."""
    cfg = cfg or {}
    hdr = d['header']
    cf = float(hdr['carrier_frequency'])
    params = d.get('params') if isinstance(d.get('params'), dict) else {}
    n = int(np.asarray(d['spectra']).shape[0])
    names = [c for _, c in components(params, cfg)]
    out = summary(cfg, names, files, commit, report, signal='noisy')
    if params:
        out['Parameters'] = parameters(params, cfg, cf, n)
    out.update(msnr(d.get('SNR'), names, n))
    c = oracle_crlb(d.get('CRLB'), d.get('CRLB_info'), cfg, cf, n)
    if c is not None:
        out['OracleCRLB'] = c
    return out


def summary(cfg: dict, names: list, files: dict, commit: str, report: str, signal: str) -> dict:
    """The part every file carries: what was simulated and where the other files are."""
    cfg = cfg or {}
    out = {
        'Simulator': SIMULATOR,
        'Version': f'commit {commit}',
        'Signal': signal,
        'SpectraDimension': 1,
        'Components': {
            'Metabolites': [c for c in names if not is_mm(c)],
            'MacromoleculesLipids': [c for c in names if is_mm(c)],
            'Baseline': 'baseline' in files,
            'ResidualWater': 'residual_water' in files,
            'Transients': transients(cfg),
            'EddyCurrents': bool(cfg.get('eddy', False)),
        },
        'Files': dict(files),
    }
    if report:
        out['Report'] = report
    return out


DESCRIPTION = ('Synthetic MRS data. Spectrum i is voxel i along x (NIfTI dim 1); in every block, row i of '
               'Values belongs to spectrum i and column j to Keys[j], with the unit Units[j] (null: not '
               'available). Keys: <component>_<parameter>, or <parameter> for global values. '
               'noise_free: the noisy data without the noise (every other effect included). ground_truth: '
               'the ground-truth fit, the metabolite and MM signal (amplitudes, line broadening, B0 '
               'inhomogeneity, per-component frequency shifts, transient copies and coil sensitivities) before '
               'the global phase, global frequency shift, transient drifts, eddy currents and apodization. '
               'baseline and residual_water: as added to the spectrum, before those same later effects. '
               'OracleCRLB: absolute Cramer-Rao lower bounds (standard '
               'deviations) at the true parameter values. SpectralMSNR / PowerMSNR: per-basis-function SNR, '
               'signal per standard deviation of the noise. Full provenance: the MRSsynMRS report.')


def report_name(mat_path: Path, cfg: dict):
    """The MRSsynMRS report file, when one is (or will be) written for this dataset."""
    if (cfg or {}).get('_report'):
        return 'MRSsynMRS.pdf'
    p = Path(mat_path).with_name('MRSsynMRS.pdf')
    return p.name if p.exists() else None

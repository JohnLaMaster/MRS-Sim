"""
mrs-fitparams: one file format for spectral-fitting results (see docs/fitparams_format_mockup.md).

A file is a MAT v5/v7 file holding

    fitparams_json   char     the header: names, units, sign conventions, model, provenance
    axes             struct   ppm [1 x n], t [1 x n]
    spectra          struct   one struct per fitted spectrum (metab, A, diff1, sum, ...), each holding
                              its parameters as [n_voxels x n_items] arrays and a qm struct

Every value is in SI units and in the conventions of ``MODEL`` below, so a reader never needs to know
which program wrote the file. The program's own names, units and conversions are kept in the header
(``native``) for reference.

This module is the reference implementation in Python:

    read(path)                 -> FitParams   (also reads Osprey's older osp_exportParams files)
    write(path, fp)            writes a FitParams
    validate(fp)               -> list of problems (empty if none)
    mrssim_columns(fp)         -> the variables MRS-Sim fits distributions to, in MRS-Sim units

Command line:
    python -m src.fitparams info     FILE
    python -m src.fitparams validate FILE ...
    python -m src.fitparams convert  LEGACY.mat OUT.mat
"""
from __future__ import annotations

import json
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.io.matlab import mat_struct

FORMAT = 'mrs-fitparams'
VERSION = '1.0'
GAMMA_1H_MHZ_PER_T = 42.577478518

# Shared model: every writer converts its own parameters to these conventions.
MODEL = {
    'equation': 'S(f) = exp(i(ph0 + ph1*(ppm - ph1_pivot_ppm))) * [ conv(lineshape, FFT{ sum_k ampl_k * b_k(t)'
                ' * exp(-lorentz_d_k t - gauss_g[group_k] t^2) * exp(+i 2 pi freq_shift_k t) }) + baseline ]',
    'frequency_sign': 'positive freq_shift moves a peak to higher ppm',
}

# Standard parameters: unit and scope. A writer may add others; readers ignore what they do not know.
PARAMETERS = {
    'ampl':          {'unit': 'a.u.',    'scope': 'basis'},
    'lorentz_d':     {'unit': 's-1',     'scope': 'basis'},
    'gauss_g':       {'unit': 's-2',     'scope': 'group'},
    'freq_shift':    {'unit': 'Hz',      'scope': 'basis'},
    'global_shift':  {'unit': 'Hz',      'scope': 'global'},
    'ref_shift':     {'unit': 'Hz',      'scope': 'global'},
    'ph0':           {'unit': 'rad',     'scope': 'global'},
    'ph1':           {'unit': 'rad/ppm', 'scope': 'global'},
    'lineshape':     {'unit': '-',       'scope': 'global'},
    'baseline':      {'unit': 'a.u.',    'scope': 'axis'},
    'baseline_coef': {'unit': '-',       'scope': 'global'},
    'ecc_phase':     {'unit': 'rad',     'scope': 'global'},
    'crlb':          {'unit': 'a.u.',    'scope': 'basis'},
    'jacobian':      {'unit': '-',       'scope': 'global'},
}
QM = {
    'snr':            {'unit': '-'},
    'fwhm_Hz':        {'unit': 'Hz'},
    'water_fwhm_Hz':  {'unit': 'Hz'},
    'ref_fwhm_Hz':    {'unit': 'Hz'},
    'residual_water': {'unit': 'a.u.'},
    'rel_residual':   {'unit': '-'},
    'fit_residual':   {'unit': '-'},
}


@dataclass
class FitParams:
    header: dict
    spectra: dict                     # id -> {param: ndarray [n_voxels, ...], 'qm': {name: ndarray}}
    axes: dict = field(default_factory=dict)
    path: str | None = None

    @property
    def basis_names(self) -> list:
        return [b['name'] for b in self.header.get('basis', [])]

    @property
    def n_voxels(self) -> int:
        return int(self.header.get('voxels', {}).get('n', 1))

    def spectrum_ids(self) -> list:
        return [s['id'] for s in self.header.get('spectra', [])]

    def spectrum(self, sid: str | None = None) -> tuple[dict, dict]:
        """(header entry, arrays) of one spectrum: the given id, else 'metab', else the first."""
        ids = self.spectrum_ids()
        if sid is None:
            sid = 'metab' if 'metab' in ids else ids[0]
        if sid not in ids:
            raise KeyError(f'{self.path or "file"}: no spectrum {sid!r} (has {ids})')
        return self.header['spectra'][ids.index(sid)], self.spectra[sid]


# ---------------------------------------------------------------------------------------------- reading

def _unwrap(x):
    """loadmat(squeeze_me=False, struct_as_record=False) values -> dicts, str and arrays (shapes kept)."""
    if isinstance(x, mat_struct):
        return {k: _unwrap(getattr(x, k)) for k in x._fieldnames}
    if isinstance(x, np.ndarray):
        if x.dtype.kind == 'U':
            return ''.join(np.atleast_1d(x).ravel().tolist())
        if x.dtype == object:
            if x.size == 1:
                return _unwrap(x.ravel()[0])
            return [_unwrap(v) for v in x.ravel()]
    return x


def read(path) -> FitParams:
    """A mrs-fitparams file, or an Osprey osp_exportParams file (converted on the fly)."""
    path = str(path)
    raw = sio.loadmat(path, squeeze_me=False, struct_as_record=False)
    if 'fitparams_json' not in raw:
        return from_osprey_legacy(path)
    header = json.loads(_unwrap(raw['fitparams_json']))
    if header.get('format') != FORMAT:
        raise ValueError(f'{path}: not a {FORMAT} file (format = {header.get("format")!r})')
    major = str(header.get('format_version', '')).split('.')[0]
    if major != VERSION.split('.')[0]:
        raise ValueError(f'{path}: {FORMAT} version {header.get("format_version")} is not supported '
                         f'(this reader: {VERSION})')
    spectra = _unwrap(raw.get('spectra', {})) or {}
    for sid, arrs in spectra.items():
        for k, v in arrs.items():
            if isinstance(v, np.ndarray) and v.dtype.kind in 'iub':
                arrs[k] = v.astype(float)
    axes = {k: np.asarray(v, dtype=float).ravel() for k, v in (_unwrap(raw.get('axes', {})) or {}).items()}
    return FitParams(header=header, spectra=spectra, axes=axes, path=path)


# Osprey osp_exportParams (before mrs-fitparams): variable -> (standard name, conversion, native unit)
_LEGACY_PARAMS = {
    'ampl':             ('ampl', None, 'a.u.'),
    'lorentzLB':        ('lorentz_d', None, 's-1 (Osprey labels it Hz)'),
    'freqShift':        ('freq_shift', 'Hz = -native / (2*pi)', 'rad/s (Osprey labels it Hz)'),
    'global_freqShift': ('global_shift', None, 'Hz'),
    'refShift':         ('ref_shift', None, 'Hz'),
    'ph0':              ('ph0', 'rad = deg * pi/180', 'deg'),
    'ph1':              ('ph1', 'rad/ppm = deg/ppm * pi/180', 'deg/ppm'),
    'lineShape':        ('lineshape', None, '-'),
    'beta_j':           ('baseline_coef', None, '-'),
    'J':                ('jacobian', None, '-'),
    'ECC':              ('ecc_phase', None, 'rad'),
}
_LEGACY_QM = {  # variable -> (qm name, of)
    'Cr_SNR': ('snr', 'Cr'), 'Cr_FWHM': ('fwhm_Hz', 'Cr'), 'water_FWHM': ('water_fwhm_Hz', None),
    'refFWHM': ('ref_fwhm_Hz', None), 'residual_water_ampl': ('residual_water', None),
    'relResA': ('rel_residual', None), 'Res': ('fit_residual', None),
}
_LEGACY_CONVERT = {
    'freqShift': lambda v: -v / (2 * math.pi),
    'ph0': np.deg2rad, 'ph1': np.deg2rad,
}
OSPREY_PH1_PIVOT_PPM = 4.68   # hard-coded in every Osprey fit model (pivotPoint = 4.68)


def from_osprey_legacy(path) -> FitParams:
    """Osprey's osp_exportParams output (fitting_parameters.mat, *_desc-fitparams*.mat before v1)."""
    d = sio.loadmat(str(path), simplify_cells=True)
    h = d.get('header', {})
    names = [str(n) for n in np.atleast_1d(h.get('names', []))]
    n_basis = len(names)
    ampl = np.asarray(d['ampl'], dtype=float)
    rows = 1 if ampl.ndim == 1 else ampl.shape[0]   # voxels x datasets, stacked in rows

    def as_rows(v):
        v = np.asarray(v, dtype=float)
        if rows == 1:
            v = v[None, ...]
        return v[:, None] if v.ndim == 1 else v

    params, native, qm, qm_desc = OrderedDict(), {}, OrderedDict(), {}
    for k, v in d.items():
        if k.startswith('__') or k == 'header':
            continue
        if not isinstance(v, (int, float, np.ndarray)) or np.asarray(v).dtype.kind not in 'fiub':
            continue
        if k in _LEGACY_PARAMS:
            std, conv, unit = _LEGACY_PARAMS[k]
            params[std] = as_rows(_LEGACY_CONVERT.get(k, lambda x: x)(np.asarray(v, dtype=float)))
            native[std] = {'name': k, 'unit': unit, **({'convert': conv} if conv else {})}
        elif k in _LEGACY_QM:
            std, of = _LEGACY_QM[k]
            qm[std] = as_rows(v)
            qm_desc[std] = {'unit': QM[std]['unit'], 'native': {'name': k}, **({'of': of} if of else {})}
        elif k == 'ECC_applied':
            continue
        elif k not in ('gaussLB', 'gaussLBMM'):
            qm[k] = as_rows(v)   # unknown QM column: kept under its own name
            qm_desc[k] = {'unit': 'unknown', 'native': {'name': k}}

    groups = ['all']
    if 'gaussLB' in d:
        g = [as_rows(d['gaussLB'])]
        native['gauss_g'] = {'name': ['gaussLB'], 'unit': 's-2 (Osprey labels it Hz^2)'}
        if 'gaussLBMM' in d:
            g.append(as_rows(d['gaussLBMM']))
            groups = ['metabolite', 'macromolecule']
            native['gauss_g']['name'].append('gaussLBMM')
        params['gauss_g'] = np.concatenate(g, axis=1)

    n_mets = int(h.get('nMets', n_basis))
    basis = [{'name': n, 'type': 'metabolite' if i < n_mets else 'macromolecule'} for i, n in enumerate(names)]
    ppm = np.asarray(h.get('ppm', []), dtype=float).ravel()
    dwell = float(h.get('dwelltime', 0) or 0)
    B0 = float(h.get('Bo', 0) or 0)
    te = h.get('t')
    seq = str(h.get('seq', '') or '')

    header = {
        'format': FORMAT, 'format_version': VERSION,
        'generated_by': {'name': 'Osprey', 'version': None, 'model': 'Osprey LCM',
                         'note': 'converted from an osp_exportParams file (before mrs-fitparams)'},
        'source': {'converted_from': Path(path).name},
        'acquisition': {
            'nucleus': '1H', 'B0_T': B0,
            'spectrometer_frequency_MHz': B0 * GAMMA_1H_MHZ_PER_T if B0 else None,
            'ppm_reference': float(h['centerFreq']) if 'centerFreq' in h else None,
            'spectral_width_Hz': float(h['spectralwidth']) if 'spectralwidth' in h else None,
            'dwell_time_s': dwell or None, 'n_points': int(ppm.size) or None,
            'TE_s': float(te) / 1000 if te is not None and np.ndim(te) == 0 else None,   # header.t holds TE [ms]
            'editing': 'none' if seq.lower() in ('', 'unedited') else seq,
        },
        'voxels': {'n': rows, 'dims': [], 'note': 'rows are voxels x datasets as osp_exportParams stacked them'},
        'model': {**MODEL, 'ph1_pivot_ppm': OSPREY_PH1_PIVOT_PPM, 'gauss_groups': groups},
        'basis': basis,
        'spectra': [{
            'id': 'metab', 'kind': 'unedited' if seq.lower() in ('', 'unedited') else seq,
            'parameters': {k: _describe(k, v, native.get(k)) for k, v in params.items()},
            'qm': qm_desc,
        }],
        'processing': ([{'Method': 'Eddy current correction', 'Details': 'ECC (Klose 1990)',
                         'parameter': 'ecc_phase', 'unit': 'rad'}] if 'ecc_phase' in params else []),
    }
    arrays = dict(params)
    arrays['qm'] = dict(qm)
    axes = {'ppm': ppm} if ppm.size else {}
    if ppm.size and dwell:
        axes['t'] = np.arange(ppm.size) * dwell
    return FitParams(header=header, spectra={'metab': arrays}, axes=axes, path=str(path))


def _describe(name, arr, native=None) -> dict:
    desc = dict(PARAMETERS.get(name, {'unit': 'unknown', 'scope': 'global'}))
    if desc['scope'] == 'basis':
        desc['items'] = 'basis'
    elif desc['scope'] == 'group':
        desc['items'] = 'model.gauss_groups'
    elif desc['scope'] == 'axis':
        desc['items'] = 'axes.ppm'
    if native:
        desc['native'] = native
    return desc


# ---------------------------------------------------------------------------------------------- writing

def write(path, fp: FitParams, compress: bool = True):
    """Write a FitParams as a mrs-fitparams MAT file (v5 = what MATLAB's save -v7 writes)."""
    problems = validate(fp)
    if problems:
        raise ValueError('not a valid mrs-fitparams set:\n  ' + '\n  '.join(problems))
    spectra = {sid: {k: (dict(v) if isinstance(v, dict) else np.atleast_2d(np.asarray(v, dtype=float)))
                     for k, v in arrs.items()} for sid, arrs in fp.spectra.items()}
    out = {'fitparams_json': json.dumps(fp.header, indent=1, default=_json_default),
           'axes': {k: np.atleast_2d(np.asarray(v, dtype=float)) for k, v in fp.axes.items()},
           'spectra': spectra}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sio.savemat(str(path), out, do_compression=compress, oned_as='row', long_field_names=True)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'{type(o).__name__} is not JSON serialisable')


def validate(fp: FitParams) -> list:
    """Problems that would make the file hard to read elsewhere (empty list = fine)."""
    p, h = [], fp.header
    if h.get('format') != FORMAT:
        p.append(f'format must be {FORMAT!r}')
    if not str(h.get('format_version', '')).startswith(VERSION.split('.')[0] + '.'):
        p.append(f'format_version must be {VERSION.split(".")[0]}.x')
    for key in ('generated_by', 'acquisition', 'model', 'basis', 'spectra', 'voxels'):
        if key not in h:
            p.append(f'header is missing {key!r}')
    if p:
        return p
    n_vox, n_basis = fp.n_voxels, len(h['basis'])
    groups = h['model'].get('gauss_groups', ['all'])
    for s in h['spectra']:
        sid = s.get('id')
        if not sid or not str(sid).isidentifier():
            p.append(f'spectrum id {sid!r} must be a valid MATLAB/Python identifier')
            continue
        arrs = fp.spectra.get(sid)
        if arrs is None:
            p.append(f'spectrum {sid!r} has no arrays')
            continue
        for name, desc in s.get('parameters', {}).items():
            if name not in arrs:
                p.append(f'{sid}.{name}: described in the header but missing')
                continue
            a = np.asarray(arrs[name])
            if a.ndim < 2 or a.shape[0] != n_vox:
                p.append(f'{sid}.{name}: shape {a.shape}, expected [{n_vox} voxels x ...]')
            std = PARAMETERS.get(name)
            if std and desc.get('unit') != std['unit']:
                p.append(f'{sid}.{name}: unit {desc.get("unit")!r}, the standard unit is {std["unit"]!r}')
            items = desc.get('items')
            if items == 'basis' and a.ndim == 2 and a.shape[1] != n_basis:
                p.append(f'{sid}.{name}: {a.shape[1]} columns for {n_basis} basis functions')
            if items == 'model.gauss_groups' and a.ndim == 2 and a.shape[1] != len(groups):
                p.append(f'{sid}.{name}: {a.shape[1]} columns for {len(groups)} Gaussian groups')
        for name in arrs:
            if name != 'qm' and name not in s.get('parameters', {}):
                p.append(f'{sid}.{name}: array without a header description')
        for name, desc in s.get('qm', {}).items():
            if name not in arrs.get('qm', {}):
                p.append(f'{sid}.qm.{name}: described in the header but missing')
            elif name in QM and desc.get('unit') != QM[name]['unit']:
                p.append(f'{sid}.qm.{name}: unit {desc.get("unit")!r}, the standard unit is {QM[name]["unit"]!r}')
    return p


# ------------------------------------------------------------------------------------------- MRS-Sim use

def mrssim_columns(fp: FitParams, spectrum: str | None = None) -> OrderedDict:
    """{variable: [n_voxels, n_items]} with findParamDist's names and MRS-Sim's units:
    ampl, ph0 [deg], ph1 [deg/ppm], gaussLB [s^-2] (+ gaussLB_MM), lorentzLB [s^-1], freqShift [Hz,
    MRS-Sim sign], <X>_SNR, global_freqShift [Hz]."""
    desc, a = fp.spectrum(spectrum)
    out = OrderedDict()
    if 'ampl' in a:
        out['ampl'] = np.asarray(a['ampl'], dtype=float)
    for k in ('ph0', 'ph1'):
        if k in a:
            out[k] = np.rad2deg(np.asarray(a[k], dtype=float))
    if 'gauss_g' in a:
        g = np.asarray(a['gauss_g'], dtype=float)
        groups = list(fp.header['model'].get('gauss_groups', ['all']))
        if len(groups) == 1:
            out['gaussLB'] = g[:, :1]
        else:
            out['gaussLB'] = g[:, [groups.index('metabolite')]] if 'metabolite' in groups else g[:, :1]
            if 'macromolecule' in groups:
                out['gaussLB_MM'] = g[:, [groups.index('macromolecule')]]
    if 'lorentz_d' in a:
        out['lorentzLB'] = np.asarray(a['lorentz_d'], dtype=float)
    if 'freq_shift' in a:
        out['freqShift'] = np.asarray(a['freq_shift'], dtype=float)
    qm, qd = a.get('qm', {}), desc.get('qm', {})
    if 'snr' in qm:
        out[f'{qd.get("snr", {}).get("of", "Cr")}_SNR'] = np.asarray(qm['snr'], dtype=float).reshape(fp.n_voxels, -1)
    if 'global_shift' in a:
        out['global_freqShift'] = np.asarray(a['global_shift'], dtype=float)
    return out


# ------------------------------------------------------------------------------------------ command line

def _info(fp: FitParams) -> str:
    h = fp.header
    g, acq = h.get('generated_by', {}), h.get('acquisition', {})
    lines = [f'{fp.path}', f'  {h.get("format")} {h.get("format_version")} from {g.get("name")} {g.get("version") or ""}'.rstrip(),
             f'  {acq.get("nucleus")}  B0 {acq.get("B0_T")} T  TE {acq.get("TE_s")} s  editing {acq.get("editing")}',
             f'  {fp.n_voxels} voxel(s), {len(fp.basis_names)} basis functions']
    for s in h.get('spectra', []):
        arrs = fp.spectra.get(s['id'], {})
        ps = ', '.join(f'{k} {list(np.shape(arrs.get(k)))} {d.get("unit")}' for k, d in s.get('parameters', {}).items())
        lines.append(f'  spectrum {s["id"]}: {ps}')
        if s.get('qm'):
            lines.append(f'    qm: {", ".join(s["qm"])}')
    return '\n'.join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m src.fitparams', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('info').add_argument('file')
    sub.add_parser('validate').add_argument('files', nargs='+')
    c = sub.add_parser('convert')
    c.add_argument('src')
    c.add_argument('dst')
    a = ap.parse_args(argv)
    if a.cmd == 'info':
        print(_info(read(a.file)))
    elif a.cmd == 'validate':
        bad = 0
        for f in a.files:
            probs = validate(read(f))
            bad += bool(probs)
            print(f'{f}: ' + ('ok' if not probs else '\n  ' + '\n  '.join(probs)))
        return 1 if bad else 0
    elif a.cmd == 'convert':
        write(a.dst, read(a.src))
        print(f'wrote {a.dst}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

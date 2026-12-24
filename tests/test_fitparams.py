"""mrs-fitparams reader/writer (src/fitparams.py). Run: .venv/bin/python -m pytest tests/test_fitparams.py"""
import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import fitparams as F  # noqa: E402

NAMES = ['Cr', 'NAA', 'MM09']


def legacy_file(tmp_path, rows=1, mm_gauss=False, ecc=False):
    """An osp_exportParams-style file: [rows x n] arrays, scalars as [rows x 1] (squeezed when rows == 1)."""
    rng = np.random.default_rng(0)
    sq = (lambda a: a.squeeze(0)) if rows == 1 else (lambda a: a)
    d = {
        'ampl': sq(rng.uniform(0.5, 2, (rows, 3))),
        'lorentzLB': sq(rng.uniform(1, 3, (rows, 3))),
        'freqShift': sq(rng.uniform(-4, 4, (rows, 3))),
        'gaussLB': sq(np.full((rows, 1), 5.0)),
        'ph0': sq(np.full((rows, 1), 90.0)),
        'ph1': sq(np.full((rows, 1), -10.0)),
        'lineShape': sq(np.ones((rows, 7)) / 7),
        'beta_j': sq(np.zeros((rows, 12))),
        'global_freqShift': sq(np.full((rows, 1), -4.85)),
        'refShift': sq(np.full((rows, 1), 1.45)),
        'Cr_SNR': sq(np.full((rows, 1), 60.0)),
        'Cr_FWHM': sq(np.full((rows, 1), 5.0)),
        'Res': sq(np.full((rows, 1), 0.1)),
        'header': {'names': np.array(NAMES, dtype=object), 'nMets': 2, 'nMM': 1, 'spectralwidth': 4000.0,
                   'dwelltime': 2.5e-4, 'ppm': np.linspace(-11.5, 21, 64), 't': 26.0, 'Bo': 2.895,
                   'seq': 'unedited', 'centerFreq': 4.65, 'nDatasets': rows, 'isMRSI': 0},
    }
    if mm_gauss:
        d['gaussLBMM'] = sq(np.full((rows, 1), 9.0))
    if ecc:
        d['ECC'] = sq(np.zeros((rows, 64)))
        d['ECC_applied'] = sq(np.ones((rows, 1), dtype=bool))
    p = tmp_path / 'sub-01_ses-01_svs_fitting_parameters.mat'
    sio.savemat(p, d)
    return p, d


def test_legacy_conversion(tmp_path):
    p, d = legacy_file(tmp_path, ecc=True)
    fp = F.read(p)
    assert fp.header['format'] == F.FORMAT and fp.basis_names == NAMES and fp.n_voxels == 1
    a = fp.spectra['metab']
    np.testing.assert_allclose(a['freq_shift'][0], -d['freqShift'] / (2 * math.pi))
    np.testing.assert_allclose(a['ph0'], [[math.pi / 2]])
    np.testing.assert_allclose(a['ph1'], [[-10 * math.pi / 180]])
    np.testing.assert_allclose(a['lorentz_d'][0], d['lorentzLB'])
    assert a['gauss_g'].shape == (1, 1) and a['ecc_phase'].shape == (1, 64)
    assert a['qm']['snr'][0, 0] == 60 and fp.header['spectra'][0]['qm']['snr']['of'] == 'Cr'
    assert fp.header['model']['ph1_pivot_ppm'] == 4.68
    assert fp.header['acquisition']['TE_s'] == pytest.approx(0.026)
    assert [b['type'] for b in fp.header['basis']] == ['metabolite', 'metabolite', 'macromolecule']
    assert F.validate(fp) == []


def test_mrssim_columns_match_old_loader(tmp_path):
    """Same values and order the loaders produced before mrs-fitparams (osprey_units conversion)."""
    sys.path.insert(0, str(REPO / 'src'))
    from osprey_units import convert
    p, d = legacy_file(tmp_path)
    cols = F.mrssim_columns(F.read(p))
    assert list(cols) == ['ampl', 'ph0', 'ph1', 'gaussLB', 'lorentzLB', 'freqShift', 'Cr_SNR', 'global_freqShift']
    for k, v in cols.items():
        np.testing.assert_allclose(v.ravel(), convert(k, np.atleast_1d(d[k]).astype(float)), rtol=1e-12)


def test_gauss_groups_and_rows(tmp_path):
    p, _ = legacy_file(tmp_path, rows=4, mm_gauss=True)
    fp = F.read(p)
    assert fp.n_voxels == 4 and fp.spectra['metab']['ampl'].shape == (4, 3)
    assert fp.header['model']['gauss_groups'] == ['metabolite', 'macromolecule']
    cols = F.mrssim_columns(fp)
    assert cols['gaussLB'].shape == (4, 1) and np.all(cols['gaussLB_MM'] == 9)


def test_roundtrip_and_conversion_is_lossless(tmp_path):
    p, _ = legacy_file(tmp_path, ecc=True)
    fp = F.read(p)
    out = tmp_path / 'derivatives' / 'v1.mat'
    F.write(out, fp)
    back = F.read(out)
    assert back.header == fp.header
    for k, v in fp.spectra['metab'].items():
        if k == 'qm':
            for q, qv in v.items():
                np.testing.assert_array_equal(back.spectra['metab']['qm'][q], qv)
        else:
            np.testing.assert_array_equal(back.spectra['metab'][k], v)
    np.testing.assert_array_equal(back.axes['ppm'], fp.axes['ppm'])


def edited_mrsi():
    """A MEGA MRSI set written from scratch (as a Python fitting tool would)."""
    n_vox, nb = 4, len(NAMES)
    arr = lambda: {'ampl': np.ones((n_vox, nb)), 'lorentz_d': np.full((n_vox, nb), 2.0),  # noqa: E731
                   'freq_shift': np.zeros((n_vox, nb)), 'gauss_g': np.full((n_vox, 1), 5.0),
                   'ph0': np.zeros((n_vox, 1)), 'ph1': np.zeros((n_vox, 1)),
                   'jacobian': np.zeros((n_vox, 5, 6)), 'qm': {'snr': np.full((n_vox, 1), 30.0)}}
    params = {k: F._describe(k, None) for k in ('ampl', 'lorentz_d', 'freq_shift', 'gauss_g', 'ph0', 'ph1', 'jacobian')}
    header = {
        'format': F.FORMAT, 'format_version': F.VERSION,
        'generated_by': {'name': 'TestFit', 'version': '0.1'},
        'acquisition': {'nucleus': '1H', 'B0_T': 3.0, 'editing': 'MEGA', 'edit_target': 'GABA'},
        'voxels': {'n': n_vox, 'dims': [2, 2], 'indices': [[0, 0], [0, 1], [1, 0], [1, 1]]},
        'model': {**F.MODEL, 'ph1_pivot_ppm': 4.68, 'gauss_groups': ['all']},
        'basis': [{'name': n, 'type': 'metabolite'} for n in NAMES],
        'spectra': [{'id': 'A', 'kind': 'edit-off', 'parameters': params, 'qm': {'snr': {'unit': '-', 'of': 'NAA'}}},
                    {'id': 'diff1', 'kind': 'difference', 'of': ['B', 'A'], 'parameters': params,
                     'qm': {'snr': {'unit': '-', 'of': 'NAA'}}}],
    }
    return F.FitParams(header=header, spectra={'A': arr(), 'diff1': arr()}, axes={'ppm': np.linspace(0, 5, 32)})


def test_edited_mrsi_roundtrip(tmp_path):
    fp = edited_mrsi()
    F.write(tmp_path / 'e.mat', fp)
    back = F.read(tmp_path / 'e.mat')
    assert back.spectrum_ids() == ['A', 'diff1'] and back.n_voxels == 4
    assert back.spectra['diff1']['jacobian'].shape == (4, 5, 6)
    cols = F.mrssim_columns(back, 'diff1')
    assert cols['ampl'].shape == (4, 3) and 'NAA_SNR' in cols
    assert F.mrssim_columns(back)['ampl'].shape == (4, 3)      # no 'metab': the first spectrum
    with pytest.raises(KeyError):
        F.mrssim_columns(back, 'sum')


def test_validate_catches_problems(tmp_path):
    fp = edited_mrsi()
    bad = copy.deepcopy(fp)
    bad.header['spectra'][0]['parameters']['freq_shift']['unit'] = 'rad/s'
    bad.spectra['A']['ampl'] = np.ones((3, 3))
    bad.spectra['A']['extra'] = np.ones((4, 1))
    probs = F.validate(bad)
    assert any('freq_shift: unit' in p for p in probs)
    assert any('A.ampl: shape' in p for p in probs)
    assert any('A.extra: array without' in p for p in probs)
    with pytest.raises(ValueError):
        F.write(tmp_path / 'bad.mat', bad)


def test_newer_major_version_is_refused(tmp_path):
    fp = edited_mrsi()
    F.write(tmp_path / 'v.mat', fp)
    m = sio.loadmat(tmp_path / 'v.mat')
    m['fitparams_json'] = str(m['fitparams_json'][0]).replace('"format_version": "1.0"', '"format_version": "2.0"')
    sio.savemat(tmp_path / 'v2.mat', {k: v for k, v in m.items() if not k.startswith('__')})
    with pytest.raises(ValueError, match='not supported'):
        F.read(tmp_path / 'v2.mat')


OSPREY = Path(os.environ.get('MRSSIM_OSPREY_DIR', '/home/john/Downloads/with_MM'))


@pytest.mark.skipif(not OSPREY.exists(), reason='needs Osprey exports (set MRSSIM_OSPREY_DIR)')
def test_real_osprey_files_validate():
    files = sorted(OSPREY.rglob('*fitting_parameters.mat'))[:5]
    assert files
    for f in files:
        assert F.validate(F.read(f)) == [], f

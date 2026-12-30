"""NIfTI-MRS export: layout (spectra along x), the SyntheticData field, the baseline and residual-water files."""
import json
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from src import engine  # noqa: E402
from src.aux import loadmat_as_dict  # noqa: E402
from src.NIfTIMRS.export import _complex_last, spectra_to_fids  # noqa: E402

N = 4
KEY = re.compile(r'^([A-Za-z0-9.+-]+_)?[A-Za-z0-9]+$')


def _run(folder, **over):
    cfg = json.load(open(REPO / 'src' / 'config' / 'cows_withMM_ALL.json'))
    cfg.update(NIfTIMRS=True, crlb=True, metab_snr=True)
    cfg.update(over)
    engine.run(cfg, str(folder), totalEntries=N, stepSize=N, batchSize=100, seed=3, log=lambda *a: None)
    return folder / 'dataset_spectra_0'


def _field(path):
    img = nib.load(str(path))
    return img, json.loads(img.header.extensions[0].get_content())


@pytest.fixture(scope='module')
def single(tmp_path_factory):
    return _run(tmp_path_factory.mktemp('single'))


@pytest.fixture(scope='module')
def coils(tmp_path_factory):
    return _run(tmp_path_factory.mktemp('coils'), num_coils=3, coil_fshift=True, coil_phi0=True, crlb=False,
                phi0=True, fshift_g=True, fshift_i=True)


def test_files_and_layout(single):
    for sfx in ('', '_noise_free', '_ground_truth', '_baseline', '_residual_water'):
        img, h = _field(f'{single}{sfx}.nii.gz')
        assert img.shape == (N, 1, 1, 2048)                  # spectra along x, FIDs in dim 4
        assert not any(k.startswith('dim_') for k in h)       # dims 5-7 free
        sd = h['SyntheticData']
        assert sd['Simulator'] == 'MRS-Sim' and sd['SpectraDimension'] == 1
        assert sd['Components']['Transients'] == 1 and sd['Components']['Baseline']
        assert 'MM09' in sd['Components']['MacromoleculesLipids'] and 'NAA' in sd['Components']['Metabolites']
        assert set(sd['Files']) == {'noisy', 'noise_free', 'ground_truth', 'baseline', 'residual_water'}
        assert ('Parameters' in sd) == (sfx == '')            # the values only in the noisy file


def test_blocks_are_consistent(single):
    sd = _field(f'{single}.nii.gz')[1]['SyntheticData']
    for b in ('Parameters', 'SpectralMSNR', 'PowerMSNR', 'OracleCRLB'):
        blk = sd[b]
        assert len(blk['Keys']) == len(blk['Units']) == len(set(blk['Keys']))
        assert np.array(blk['Values'], dtype=float).shape == (N, len(blk['Keys']))
        assert all(KEY.match(k) for k in blk['Keys']), blk['Keys']
    assert sd['SpectralMSNR']['Keys'][0] == 'Asc_mSNR'
    assert 'tCr_ampl' in sd['OracleCRLB']['Keys'] and 'bl_re01' in sd['OracleCRLB']['Keys']
    assert 'Percent' not in sd['OracleCRLB']


def test_parameters_match_the_mat_file(single):
    d = loadmat_as_dict(open(f'{single}.mat', 'rb'))
    sd = _field(f'{single}.nii.gz')[1]['SyntheticData']
    blk = sd['Parameters']
    v = dict(zip(blk['Keys'], np.array(blk['Values'], dtype=float).T))
    u = dict(zip(blk['Keys'], blk['Units']))
    p = d['params']
    names = sd['Components']['Metabolites'] + sd['Components']['MacromoleculesLipids']
    i = names.index('NAA')
    assert np.allclose(v['NAA_ampl'], p['naa'], rtol=1e-6)
    assert np.allclose(v['NAA_lb'], p['d'][:, list(p).index('naa')], rtol=1e-6) and u['NAA_lb'] == 's-1'
    assert np.allclose(v['snr'], p['snr'], rtol=1e-6)
    assert 'phi0' not in v and 'fs' not in v                  # switched off in this config
    snr = dict(zip(sd['SpectralMSNR']['Keys'], np.array(sd['SpectralMSNR']['Values'], dtype=float).T))
    assert np.allclose(snr['NAA_mSNR'], d['SNR']['spectral'][:, i], rtol=1e-6)


def _clean(path, mat_key='spectra'):
    d = loadmat_as_dict(open(f'{path}.mat', 'rb'))
    hdr = d['header']
    return spectra_to_fids(_complex_last(np.asarray(d[mat_key])[:, 1]), d['ppm'], float(hdr['carrier_frequency']),
                           float(hdr['spectralwidth']), is_fid=True)


def test_noise_free_and_ground_truth_files(coils):
    """noise_free is slot 1 of 'spectra' (every effect), ground_truth slot 1 of 'spectral_fit'."""
    nf = np.asarray(nib.load(f'{coils}_noise_free.nii.gz').dataobj)[:, 0, 0]      # (N, Ns, C)
    gt = np.asarray(nib.load(f'{coils}_ground_truth.nii.gz').dataobj)[:, 0, 0]
    assert np.allclose(nf, np.transpose(_clean(coils), (0, 2, 1)), atol=1e-6)
    assert np.allclose(gt, np.transpose(_clean(coils, 'spectral_fit'), (0, 2, 1)), atol=1e-6)
    assert not np.allclose(nf, gt, atol=1e-3 * np.abs(nf).max())   # phase, shifts and drifts are on here


def test_components_add_up_to_the_clean_signal(single):
    """Only without phase, shifts, transient drifts, eddy currents and apodization (switched off here):
    ground_truth + baseline + residual_water = noise_free."""
    clean = np.asarray(nib.load(f'{single}_noise_free.nii.gz').dataobj)[:, 0, 0]
    assert np.allclose(clean, _clean(single), atol=1e-6)
    parts = sum(np.asarray(nib.load(f'{single}{s}.nii.gz').dataobj)[:, 0, 0]
                for s in ('_ground_truth', '_baseline', '_residual_water'))
    assert np.allclose(parts, clean, atol=1e-4 * np.abs(clean).max())


def test_transients(coils):
    img, h = _field(f'{coils}.nii.gz')
    assert img.shape == (N, 1, 1, 2048, 3) and h['dim_5'] == 'DIM_COIL'
    sd = h['SyntheticData']
    keys = sd['Parameters']['Keys']
    assert sd['Components']['Transients'] == 3
    assert [k for k in keys if k.startswith('trans') and k.endswith('_phi0')] == \
        ['trans01_phi0', 'trans02_phi0', 'trans03_phi0']
    assert not any(k.endswith('_sens') for k in keys)          # coil_sens off
    u = dict(zip(keys, sd['Parameters']['Units']))
    assert u['phi0'] == 'deg' and u['fs'] == 'Hz' and u['NAA_fs'] == 'Hz'
    d = loadmat_as_dict(open(f'{coils}.mat', 'rb'))
    v = dict(zip(keys, np.array(sd['Parameters']['Values'], dtype=float).T))
    cf = float(d['header']['carrier_frequency'])
    assert np.allclose(v['NAA_fs'], d['params']['f_shifts'][:, list(d['params']).index('naa')] * cf, rtol=1e-5)
    assert 'OracleCRLB' not in sd

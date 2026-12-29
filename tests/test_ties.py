"""Metabolite ties (src/ties.py), tie handling in the engine, and frequency-shift units."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from src import engine, ties  # noqa: E402


def test_pre_copula_split_and_ratio():
    vals = {'Glu_ampl': np.array([6.0, 8.0]), 'Gln_ampl': np.array([2.0, 0.0]),
            'NAA_ampl': np.array([10.0, 0.0]), 'NAAG_ampl': np.array([1.0, 1.0])}
    out = ties.pre_copula(vals, [{'name': 'Glx', 'members': ['Glu', 'Gln']},
                                 {'name': 'tNAA', 'members': ['NAA', 'NAAG'], 'mode': 'ratio'}])
    assert np.allclose(out['Glx_ampl'], [8, 8]) and np.allclose(out['Gln_frac'], [0.25, 0])
    assert np.allclose(out['NAAG_ratio'], [0.1, 0])      # zero lead: ratio 0, not inf
    t = {'name': 'Glx', 'members': ['Glu', 'Gln'], 'tie_lorentzLB': True}
    assert ties.derived_labels(t) == ['Glx_ampl', 'Gln_frac']
    assert ties.replaced_labels(t) == ['Glu_ampl', 'Gln_ampl', 'Gln_lorentzLB']


def test_apply_split_fractions_add_up():
    params = torch.zeros(1000, 4)
    cols = {'A_ampl': [0], 'B_ampl': [1], 'C_ampl': [2]}.get
    draw = lambda spec, n: engine._draw(spec, n)
    info = ties.apply(params, [{'name': 'T', 'members': ['A', 'B', 'C'], 'total': {'fixed': 10.0},
                                'fractions': {'B': {'uniform': {'loc': 0.4, 'scale': 0.4}},
                                              'C': {'uniform': {'loc': 0.4, 'scale': 0.4}}}}],
                      cols=cols, n=1000, draw=draw)
    s = params[:, :3].sum(1)
    assert torch.allclose(s, torch.full_like(s, 10.0)) and (params[:, :3] >= 0).all()
    assert set(info) == {'A_ampl', 'B_ampl', 'C_ampl'}


def _cfg():
    cfg = json.load(open(REPO / 'src' / 'config' / 'cows_withMM_ALL.json'))
    cfg.pop('param_distributions', None)
    cfg.pop('corr_matrix', None)
    cfg['sampling'] = {'parameters': {}}
    cfg.update(fshift_i=True, fshift_g=True)
    return cfg


def test_engine_ties_and_units():
    cfg = _cfg()
    cfg['sampling']['parameters'].update(global_freqShift={'fixed': 0.05}, NAA_freqShift={'fixed': 5.0})
    cfg['fshift_units'] = {'global_freqShift': 'ppm', 'freqShift': 'Hz'}
    cfg['sampling']['ties'] = [
        {'name': 'Glx', 'members': ['Glu', 'Gln'], 'total': {'uniform': {'loc': 10, 'scale': 2}},
         'fractions': {'Gln': {'fixed': 0.3}}, 'tie_lorentzLB': True},
        {'name': 'tNAA', 'members': ['NAA', 'NAAG'], 'mode': 'ratio', 'ratios': {'NAAG': {'fixed': 0.1}},
         'tie_freqShift': True}]
    built = engine.build(cfg)
    ind = built[5]
    p, _ = engine.sample_parameters(cfg, built, n=50, seed=0, log=lambda *a: None)
    glx = p[:, ind['glu']] + p[:, ind['gln']]
    assert ((glx >= 10 - 1e-4) & (glx <= 12 + 1e-4)).all()
    assert torch.allclose(p[:, ind['gln']] / glx, torch.full_like(glx, 0.3), atol=1e-5)
    assert torch.allclose(p[:, ind['naag']] / p[:, ind['naa']], torch.full_like(glx, 0.1), atol=1e-5)
    lines = engine._metabolite_lines(ind)
    col = lambda fam, m: ind[fam][lines.index(m)]
    assert torch.equal(p[:, col('d', 'glu')], p[:, col('d', 'gln')])
    ppm = 5.0 / (cfg['B0'] * engine.GAMMA_1H)
    assert torch.allclose(p[:, col('f_shifts', 'naa')], torch.full_like(glx, ppm))
    assert torch.equal(p[:, col('f_shifts', 'naa')], p[:, col('f_shifts', 'naag')])
    assert torch.allclose(p[:, ind['f_shift']], torch.full_like(glx, 0.05))      # given in ppm: kept


def test_shift_ranges_units():
    cfg = _cfg()
    mhz = cfg['B0'] * engine.GAMMA_1H
    cfg['parameters'] = {**cfg.get('parameters', {}), 'f_shift': [-10, 10], 'coil_fshift': [-0.05, 0.05]}
    rc = engine.runtime_config(cfg)            # no unit: |10| is Hz, |0.05| is ppm
    assert np.allclose(rc['parameters']['f_shift'], [-10 / mhz, 10 / mhz])
    assert np.allclose(rc['parameters']['coil_fshift'], [-0.05 * mhz, 0.05 * mhz])
    cfg['fshift_units'] = {'global_freqShift': 'ppm', 'coil_fshift': 'Hz'}
    rc = engine.runtime_config(cfg)
    assert rc['parameters']['f_shift'] == [-10, 10] and rc['parameters']['coil_fshift'] == [-0.05, 0.05]

import os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import pytest
from nicegui.testing import User
from src import database as db
from src.gui import app as gui_app

pytest_plugins = ['nicegui.testing.user_plugin']
pytestmark = pytest.mark.skipif(not (db.SNAP / 'meta.json').exists(), reason='no database snapshot')


async def test_send_to_design_and_references(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    gui_app.register()
    await user.open('/?tab=database')
    await user.should_see('Use in simulation')
    await user.should_see('N-acetylaspartate')
    # defaults for NAA: concentration uniform over "Recommended", T2* fixed at the recommended mid value
    user.find(marker='db-send').click()
    ov, prov = s.cfg['sampling']['parameters'], s.cfg['sampling']['provenance']
    assert ov['NAA_ampl'] == {'uniform': {'loc': 2.465, 'scale': pytest.approx(25.344 - 2.465)}}
    assert ov['NAA_lorentzLB'] == {'fixed': pytest.approx(1000 / 268 - 1, abs=1e-5)}
    # "Recommended" values are MRS-Sim's own: cited as MRS-Sim, not as the literature they were derived from
    assert prov['NAA_ampl']['refs'] == ['mrssim'] and prov['NAA_lorentzLB']['refs'] == ['mrssim']
    assert s.cfg['report']['concentration_source'].startswith('database: 10.1002/nbm.70130')
    # every basis component with database values
    user.find(marker='db-send-all').click()
    assert {'Cr_ampl', 'GABA_ampl', 'mI_ampl', 'Glu_lorentzLB'} <= set(prov)
    keys = [r['key'] for r in db.references_for(s.cfg)]
    assert keys[:3] == ['LaMaster_2025', 'LaMaster_Augmentrum', 'Oeltzschner_2020']
    # a metabolite without a recommended value falls back to a literature column, which is then cited
    assert all(p['refs'] == ['mrssim'] for p in prov.values() if p['variant'].startswith('Recommended'))
    # a literature column is cited by its source; spin-system values (shifts, J) never are
    prov['Cr_ampl']['refs'], prov['Glu_lorentzLB']['refs'] = ['6'], ['11']
    prov['GABA_ampl'].update(refs=['3'], what='shift')
    keys = [r['key'] for r in db.references_for(s.cfg)]
    assert 'db6_Gudmundson_2023' in keys and 'db11_Wyss_2018' in keys and 'db3_DeGraaf_2019' not in keys
    user.find('Run & Export').click()
    await user.should_see('LaMaster 2025 · Simulator')
    await user.should_see('Meta-Analysis Database')
    # the design table notes where the values came from
    user.find('Design').click()
    await user.should_see('from the database')


@pytest.mark.skipif(not (REPO / 'Database' / 'gudmundson2023' / 'meta.json').exists(), reason='no Gudmundson snapshot')
async def test_pathology_send(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    gui_app.register()
    await user.open('/?tab=database')
    for el in user.find(marker='db-view').elements:
        el.value = 'path'
    await user.should_see('Pathology meta-analysis')
    user.find(marker='path-Dementia').click()
    await user.should_see('database metabolites change')
    user.find(marker='path-send-all').click()
    ov, prov = s.cfg['sampling']['parameters'], s.cfg['sampling']['provenance']
    u = ov['NAA_ampl']['uniform']
    assert u['loc'] == pytest.approx(2.465 * 0.8628, rel=1e-3)
    assert prov['NAA_ampl']['pathology'] == 'Dementia' and '6' in prov['NAA_ampl']['refs']
    assert 'Dementia' in prov['NAA_ampl']['variant']
    assert 'fCho_ampl' in prov           # the database's Ch (Gudmundson's Cho) is the COWS basis' fCho
    for el in user.find(marker='db-view').elements:   # and back to the NMR database
        el.value = 'nmr'
    await user.should_see('Sheets')
    await user.should_see(marker='db-view')


@pytest.mark.skipif(not (REPO / 'Database' / 'gudmundson2023' / 'meta.json').exists(), reason='no Gudmundson snapshot')
async def test_pathology_options(user: User):
    from src import pathology as pa
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    gui_app.register()
    await user.open('/?tab=database')
    for el in user.find(marker='db-view').elements:
        el.value = 'path'
    await user.should_see('Pathology meta-analysis')
    user.find(marker='path-Healthy (no pathology)').click()
    for el in user.find(marker='path-base').elements:
        el.value = 'gud:Norm'
    await user.should_see('healthy adults')
    user.find(marker='path-send-all').click()
    lo, hi, *_ = pa.healthy('Norm')['NAA']
    u = s.cfg['sampling']['parameters']['NAA_ampl']['uniform']
    assert u['loc'] == pytest.approx(lo) and u['scale'] == pytest.approx(hi - lo)
    assert s.cfg['sampling']['provenance']['NAA_ampl']['refs'] == ['6']

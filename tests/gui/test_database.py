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
    assert prov['NAA_ampl']['refs'] == ['6', '2'] and prov['NAA_lorentzLB']['refs'] == ['11', '6']
    assert s.cfg['report']['concentration_source'].startswith('database: 10.1016/j.ab.2023.115227')
    # every basis component with database values
    user.find(marker='db-send-all').click()
    assert {'Cr_ampl', 'GABA_ampl', 'mI_ampl', 'Glu_lorentzLB'} <= set(prov)
    keys = [r['key'] for r in db.references_for(s.cfg)]
    assert keys[:3] == ['LaMaster_2025', 'LaMaster_Augmentrum', 'Oeltzschner_2020']
    assert 'db6_Gudmundson_2023' in keys and 'db11_Wyss_2018' in keys
    user.find('Run & export').click()
    await user.should_see('db6_Gudmundson_2023 · database: T2, concentration')
    # the design table notes where the values came from
    user.find('Design').click()
    await user.should_see('from the database')

import asyncio, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import pytest
from nicegui import ui
from nicegui.testing import User
from src.gui import app as gui_app
pytest_plugins = ['nicegui.testing.user_plugin']

OSPREY = Path(os.environ.get('MRSSIM_OSPREY_DIR') or '/nonexistent')


@pytest.mark.skipif(not OSPREY.exists(), reason='needs Osprey fitting_parameters.mat files (set MRSSIM_OSPREY_DIR)')
async def test_fit(user: User, tmp_path):
    OUT = str(tmp_path / 'fit_out')
    st = gui_app.STATE
    st.fit = None
    gui_app.register()
    await user.open('/?tab=fit')
    await user.should_see('Variables to analyse')
    await user.should_see('Correlation · ALL')   # existing COWS result shown
    # configure through the shared fit dict, then rebuild the page
    f = st.fit
    f['sources'] = [{'tag': 'OCC', 'path': str(OSPREY / 'OCC-processed')},
                    {'tag': 'PAR', 'path': str(OSPREY / 'PAR-processed')}]
    f.update(outdir=OUT, bootstrap=False, timeout=5, selected=['NAA_ampl', 'Cr_ampl', 'ph0', 'Cr_SNR', 'NAA_freqShift'], results={})
    await user.open('/?tab=fit')
    await user.should_see('5 of 95')   # 30 ampl + 30 lorentzLB + 30 freqShift + 5 globals (residual_water_ampl is QM, not read)
    user.find(marker='fit-start').click()
    await asyncio.sleep(2)
    for _ in range(400):
        await asyncio.sleep(0.5)
        try:
            user.find('finished in'); break
        except AssertionError:
            try:
                user.find('failed'); break
            except AssertionError:
                pass
    await user.should_see('finished in')
    await user.should_see('Use as copula in Design')
    user.find('Use as copula in Design').click()
    print('copula ->', st.cfg['sampling']['copula'], len(st.copula))
    for t in ('OCC', 'PAR', 'ALL'):
        print(t, sorted(p.name for p in Path(OUT, t).iterdir() if not p.suffix in ('.png', '.eps')))


async def test_fit_ties_box(user: User):
    """The tie switch shows the Design tab's Combined metabolites under the variables; both copies edit the same
    list."""
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg['sampling']['ties'] = []
    gui_app.register()
    await user.open('/?tab=fit')
    fit = s.fit
    for el in user.find(marker='fit-ties').elements:
        el.value = True
    await asyncio.sleep(0.2)
    assert fit['ties']
    user.find(marker='fit-tie-preset-Glx').click()
    await asyncio.sleep(0.2)
    t = s.cfg['sampling']['ties'][0]
    assert t['name'] == 'Glx' and t['members'] == ['Glu', 'Gln']
    assert len(user.find(marker='fit-tie-0').elements) == 1 and len(user.find(marker='tie-0').elements) == 1

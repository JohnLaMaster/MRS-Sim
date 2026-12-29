import asyncio, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import pytest
from nicegui import ui
from nicegui.testing import User
from src.gui import app as gui_app

pytest_plugins = ['nicegui.testing.user_plugin']

async def test_preview_and_run(user: User, tmp_path):
    OUT = str(tmp_path / 'gui_run')
    gui_app.STATE.cfg['totalEntries'] = 12
    gui_app.register()
    await user.open('/')
    await user.should_see('Parameters')
    # preview
    user.find('Simulate preview').click()
    for _ in range(120):
        await asyncio.sleep(0.5)
        try:
            user.find('Preview time'); break
        except AssertionError:
            pass
    await user.should_see('Preview time', retries=5)
    # expand amplitudes and switch SNR to Fixed
    user.find('Run & export').click()
    await user.should_see('Run simulation')
    from nicegui import ui as _ui
    inputs = [e for e in user.find(_ui.input).elements if str(getattr(e, 'value', '')).endswith('gui_run')]
    assert inputs, 'savedir input not found'
    inputs[0].value = OUT
    nums = [e for e in user.find(_ui.number).elements if e.value == 1000]
    for n in nums: n.value = 5   # step size
    user.find(marker='run-start').click()
    for _ in range(240):
        await asyncio.sleep(0.5)
        if Path(OUT, 'config_used.json').exists() and any(Path(OUT).glob('*sampled_parameters.mat')):
            break
    await asyncio.sleep(3)
    await user.should_see('Non-finite values', retries=20)
    names = sorted(p.name for p in Path(OUT).iterdir())
    print(names)
    assert {'MRSsynMRS.xlsx', 'MRSsynMRS.pdf', 'parameter_summary.json'} <= set(names)
    await user.should_see('MRSsynMRS.pdf')


async def test_stop(user: User, tmp_path):
    OUT = str(tmp_path / 'gui_run')
    gui_app.STATE.cfg['totalEntries'] = 5000
    gui_app.register()
    await user.open('/?tab=run')
    from nicegui import ui as _ui
    out = OUT + '_stop'
    [e for e in user.find(_ui.input).elements if str(e.value).endswith('gui_run')][0].value = out
    for n in [e for e in user.find(_ui.number).elements if e.value == 1000]:
        n.value = 20
    user.find(marker='run-start').click()
    for _ in range(120):
        await asyncio.sleep(0.5)
        try:
            user.find('elapsed'); break
        except AssertionError:
            pass
    user.find(marker='run-stop').click()
    await user.should_see('stopped by user', retries=40)
    print('stop ok', sorted(p.name for p in Path(out).iterdir()))


async def test_signal_model_follows_artifacts(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg['eddy'] = False
    gui_app.register()
    await user.open('/?tab=design')
    await user.should_see('FID-A model (A, tc)')
    html = lambda: user.find(marker='signal-model').elements.pop().content   # noqa: E731
    assert 'eddy' not in html()
    user.find(marker='art-eddy').click()
    await asyncio.sleep(0.2)   # refreshes are rendered after the handler returns
    assert 'eddy' in html() and s.cfg['eddy']
    # labels off: no underbraces / overbraces, also in the LaTeX
    for el in user.find(marker='sm-labels').elements:
        el.value = False
    await asyncio.sleep(0.2)
    assert 'eddy' not in html()
    user.find(marker='sm-copy').click()
    user.find(marker='sm-download').click()
    for el in user.find(marker='sm-filename').elements:
        el.value = 'my run'
    user.find(marker='sm-download-go').click()
    from src.gui.design import _tex_name
    assert _tex_name('my run') == 'my_run_signal_model.tex' and _tex_name('x.tex') == 'x_signal_model.tex'

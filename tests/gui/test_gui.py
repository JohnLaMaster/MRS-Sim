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
    user.find('Run & Export').click()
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


async def test_theme_choice_is_remembered(user: User):
    from src.gui import prefs
    from src.gui.state import AppState
    gui_app.STATE.dark = True
    gui_app.register()
    await user.open('/?tab=design')
    user.find(marker='theme-toggle').click()
    assert gui_app.STATE.dark is False and prefs.load()['dark'] is False
    assert AppState().dark is False            # a new start opens in the light theme
    user.find(marker='theme-toggle').click()
    assert prefs.load()['dark'] is True


async def test_transient_drifts(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg.update(num_coils=8, coil_fshift=False, coil_phi0=False)
    gui_app.register()
    await user.open('/?tab=design')
    await user.should_see('Zero-order phase drift')
    # the per-transient artifacts are in the artifact list
    for k in ('coil_fshift', 'coil_phi0'):
        user.find(marker=f'art-{k}').click()
    await asyncio.sleep(0.2)
    assert s.cfg['coil_fshift'] and s.cfg['coil_phi0']
    await user.should_see('coil_fshift')      # their ranges are editable
    model = user.find(marker='signal-model').elements.pop().content
    assert 'drifts' in model
    # without transients they are greyed out and cannot be switched
    user.find(marker='art-transients').click()
    await asyncio.sleep(0.2)
    user.find(marker='art-coil_phi1').click()
    assert s.cfg['num_coils'] == 1 and not s.cfg.get('coil_phi1')


async def test_artifact_panels_and_series_tab(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg.update(eddy=True, apodize=False)
    gui_app.register()
    await user.open('/?tab=design')
    await user.should_see('Amplitude (A)')
    await user.should_see('Time constant (tc)')
    await user.should_see('MRSsynMRS')
    user.find(marker='art-apodize').click()
    await asyncio.sleep(0.2)
    assert s.cfg['apodize'] == 1.0
    await user.should_see('Line broadening')
    for el in user.find(marker='apodize-rate').elements:
        el.value = 2.5
    assert s.cfg['apodize'] == 2.5
    user.find('Spectral Series').click()
    await user.should_see('Add basis set to series')


async def test_ties_units_and_settings_placement(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg.update(num_coils=8, coil_fshift=True)
    s.cfg['sampling']['ties'] = []
    gui_app.register()
    await user.open('/?tab=design')
    await user.should_see('Combined metabolites')
    await user.should_see('Coil-combined spectrum')
    # artifact settings sit in the Parameters section, after the table
    from src.gui.design import DesignTab
    import inspect
    src = inspect.getsource(DesignTab.center)
    assert src.index('params_table()') < src.index('artifact_settings()') < src.index('nuisance_params()')
    # a Glx tie from the presets
    await user.should_see('Glx (Glu + Gln)')
    user.find(marker='tie-preset-Glx').click()
    await asyncio.sleep(0.2)
    t = s.cfg['sampling']['ties'][0]
    assert t['name'] == 'Glx' and t['members'] == ['Glu', 'Gln'] and t['mode'] == 'split'
    assert 'total' in t and 'Gln' in t['fractions']
    await user.should_see('2 of 30 set by ties')
    # units: coil drifts in ppm, global shift in ppm
    for el in user.find(marker='unit-coil_fshift').elements:
        el.value = 'ppm'
    await asyncio.sleep(0.2)
    assert s.cfg['fshift_units']['coil_fshift'] == 'ppm'
    await user.should_see('are these Hz?')        # the template range ±20 is unusual for ppm
    for el in user.find(marker='unit-global_freqShift').elements:
        el.value = 'ppm'
    assert s.cfg['fshift_units']['global_freqShift'] == 'ppm'
    for el in user.find(marker='snr-combo').elements:
        el.value = 'transient'
    assert s.cfg['snr_combo'] == 'transient'


async def test_run_tab_exports_and_report_reference(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg.update(crlb=False, magnitude=False)
    gui_app.register()
    await user.open('/?tab=run')
    await user.should_see('Magnitude spectra')
    for key in ('crlb', 'magnitude'):
        for el in user.find(marker=f'export-{key}').elements:
            el.value = True
    assert s.cfg['crlb'] and s.cfg['magnitude'] and 'crlb_cfg' in s.cfg
    await user.should_see('LaMaster 2026 · MRSsynMRS report')     # the report is on by default
    for el in user.find(marker='export-report').elements:
        el.value = False
    await asyncio.sleep(0.2)
    await user.should_not_see('LaMaster 2026 · MRSsynMRS report')


async def test_signal_model_compact(user: User):
    s = gui_app.STATE
    s.load(REPO / 'src' / 'config' / 'cows_withMM_ALL.json')
    s.cfg.update(num_coils=4)
    gui_app.register()
    await user.open('/?tab=design')
    html = user.find(marker='signal-model').elements.pop().content
    assert '(1a)' in html and '(1b)' in html        # expanded by default
    for el in user.find(marker='sm-compact').elements:
        el.value = True
    await asyncio.sleep(0.2)
    html = user.find(marker='signal-model').elements.pop().content
    assert '(1)' in html and '(1a)' not in html


async def test_nifti_format_tab(user: User):
    gui_app.register()
    await user.open('/?tab=nifti')
    for text in ('SyntheticData header field', 'Metabolite SNR (mSNR)', 'Oracle CRLB'):
        await user.should_see(text)
    html = ' '.join(str(getattr(e, 'content', '')) for e in user.find(ui.html).elements)
    for key in ('_ground_truth.nii.gz', 'SpectralMSNR', 'PowerMSNR', 'OracleCRLB', '<math'):
        assert key in html, key

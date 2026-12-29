"""GUI preferences (src/gui/prefs.py): the theme chosen last is the default at the next start."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gui import prefs  # noqa: E402


def test_defaults_save_and_reload(tmp_path, monkeypatch):
    f = tmp_path / 'sub' / 'gui.json'
    monkeypatch.setenv('MRSSIM_PREFS', str(f))
    assert prefs.load() == prefs.DEFAULTS                 # no file yet
    prefs.save(dark=False)
    assert prefs.load() == {'dark': False, 'accent': 'Logo blue'}
    prefs.save(accent='Larmor teal', unknown=1)          # merged; unknown keys ignored
    assert json.loads(f.read_text()) == {'dark': False, 'accent': 'Larmor teal'}


def test_bad_file_gives_defaults(tmp_path, monkeypatch):
    f = tmp_path / 'gui.json'
    monkeypatch.setenv('MRSSIM_PREFS', str(f))
    f.write_text('{not json')
    assert prefs.load() == prefs.DEFAULTS
    f.write_text(json.dumps({'dark': 'no', 'accent': 3}))   # wrong types are ignored
    assert prefs.load() == prefs.DEFAULTS

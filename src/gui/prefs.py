"""GUI preferences that outlive a session (theme: light / dark and accent colour), stored per user:

    Linux    $XDG_CONFIG_HOME/MRS-Sim/gui.json   (default ~/.config/MRS-Sim/gui.json)
    macOS    ~/Library/Application Support/MRS-Sim/gui.json
    Windows  %APPDATA%\\MRS-Sim\\gui.json

MRSSIM_PREFS=<file> overrides the location (the GUI tests use it so they never touch the real file).
"""
import json
import os
import platform
from pathlib import Path

DEFAULTS = {'dark': True, 'accent': 'Logo blue'}


def path() -> Path:
    if os.environ.get('MRSSIM_PREFS'):
        return Path(os.environ['MRSSIM_PREFS'])
    system = platform.system()
    if system == 'Windows':
        base = Path(os.environ.get('APPDATA') or Path.home() / 'AppData' / 'Roaming')
    elif system == 'Darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home() / '.config')
    return base / 'MRS-Sim' / 'gui.json'


def load() -> dict:
    """The saved preferences over the defaults; a missing or unreadable file gives the defaults."""
    out = dict(DEFAULTS)
    try:
        saved = json.loads(path().read_text())
        out.update({k: v for k, v in saved.items() if k in DEFAULTS and isinstance(v, type(DEFAULTS[k]))})
    except (OSError, ValueError):
        pass
    return out


def save(**changes) -> None:
    """Merge changes into the saved preferences. Failing to write (read-only home, ...) is not an error:
    the GUI keeps working, only the preference is not remembered."""
    p = path()
    data = load()
    data.update({k: v for k, v in changes.items() if k in DEFAULTS})
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(p)
    except OSError:
        pass

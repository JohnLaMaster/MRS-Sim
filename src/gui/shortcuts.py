"""Create two launcher icons for the MRS-Sim GUI: one opens it in its own window, one in the browser.

    python -m src.gui.shortcuts             # Desktop + application menu
    python -m src.gui.shortcuts --remove

Linux: .desktop files on the Desktop and in ~/.local/share/applications.
Windows: .lnk shortcuts on the Desktop and in the Start menu (via PowerShell).
macOS: .command files on the Desktop.
The launchers use the Python that runs this script (e.g. the repository's .venv).
"""
import argparse
import os
import platform
import stat
import subprocess
import sys
from pathlib import Path

from .state import REPO

ICON = Path(__file__).resolve().parent / 'assets' / 'logo_mark.png'
LAUNCHERS = [  # (file stem, name, comment, extra arguments)
    ('mrs-sim-desktop', 'MRS-Sim', 'MRS-Sim in its own window', ['--desktop']),
    ('mrs-sim-browser', 'MRS-Sim (browser)', 'MRS-Sim in a browser tab', ['--idle-exit', '60']),
]


def _desktop_dir() -> Path:
    try:   # honours localised folder names (e.g. "Schreibtisch")
        out = subprocess.run(['xdg-user-dir', 'DESKTOP'], capture_output=True, text=True, check=True).stdout.strip()
        if out:
            return Path(out)
    except Exception:  # noqa: BLE001
        pass
    return Path.home() / 'Desktop'


def _linux(remove: bool) -> list:
    targets = [_desktop_dir(), Path.home() / '.local' / 'share' / 'applications']
    done = []
    for stem, name, comment, extra in LAUNCHERS:
        cmd = ' '.join([f'"{sys.executable}"', '-m', 'src.gui', *extra])
        text = '\n'.join([
            '[Desktop Entry]', 'Type=Application', f'Name={name}', f'Comment={comment}',
            f'Exec=sh -c \'cd "{REPO}" && exec {cmd}\'', f'Path={REPO}', f'Icon={ICON}',
            'Terminal=false', 'Categories=Science;Education;', 'StartupNotify=true', ''])
        for d in targets:
            p = d / f'{stem}.desktop'
            if remove:
                if p.exists():
                    p.unlink()
                    done.append(p)
                continue
            d.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            try:   # GNOME / Cinnamon: mark as trusted so it starts without "untrusted launcher" prompt
                subprocess.run(['gio', 'set', str(p), 'metadata::trusted', 'true'], capture_output=True)
            except FileNotFoundError:
                pass
            done.append(p)
    return done


def _windows(remove: bool) -> list:
    pyw = Path(sys.executable).with_name('pythonw.exe')
    exe = pyw if pyw.exists() else Path(sys.executable)
    ico = ICON.with_suffix('.ico')
    if not remove and not ico.exists():
        try:
            from PIL import Image
            Image.open(ICON).save(ico, sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
        except Exception:  # noqa: BLE001
            ico = None
    desk = Path(os.environ.get('USERPROFILE', Path.home())) / 'Desktop'
    menu = Path(os.environ.get('APPDATA', '')) / 'Microsoft' / 'Windows' / 'Start Menu' / 'Programs'
    done = []
    for stem, name, comment, extra in LAUNCHERS:
        for d in (desk, menu):
            p = d / f'{name}.lnk'
            if remove:
                if p.exists():
                    p.unlink()
                    done.append(p)
                continue
            ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{p}');"
                  f"$s.TargetPath='{exe}';$s.Arguments='-m src.gui {' '.join(extra)}';"
                  f"$s.WorkingDirectory='{REPO}';$s.Description='{comment}';"
                  + (f"$s.IconLocation='{ico}';" if ico else '') + '$s.Save()')
            subprocess.run(['powershell', '-NoProfile', '-Command', ps], check=True)
            done.append(p)
    return done


def _macos(remove: bool) -> list:
    done = []
    for stem, name, comment, extra in LAUNCHERS:
        p = Path.home() / 'Desktop' / f'{name}.command'
        if remove:
            if p.exists():
                p.unlink()
                done.append(p)
            continue
        p.write_text(f'#!/bin/sh\ncd "{REPO}" && exec "{sys.executable}" -m src.gui {" ".join(extra)}\n')
        p.chmod(0o755)
        done.append(p)
    return done


def main():
    ap = argparse.ArgumentParser(description='Create MRS-Sim launcher icons')
    ap.add_argument('--remove', action='store_true', help='remove the launchers instead')
    a = ap.parse_args()
    fn = {'Linux': _linux, 'Windows': _windows, 'Darwin': _macos}.get(platform.system())
    if fn is None:
        sys.exit(f'Unsupported system: {platform.system()}')
    for p in fn(a.remove):
        print(('removed ' if a.remove else 'created ') + str(p))


if __name__ == '__main__':
    main()

"""Start the MRS-Sim GUI.

    python -m src.gui                 # local: opens a browser tab on this machine
    python -m src.gui --desktop       # local: own window (pywebview if installed, else a Chrome/Edge app window)
    python -m src.gui --remote        # serve on all interfaces, e.g. on a lab server

With --desktop the server stops when the window is closed. With --idle-exit N (used by the browser
launcher) it stops N seconds after the last browser tab was closed. If a server is already running on
the port, the launchers only open a new window / tab.
"""
import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from .state import REPO


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def _chromium() -> str | None:
    """A Chromium-family browser that supports --app windows (Chrome, Edge, Chromium, Brave)."""
    names = ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge',
             'msedge', 'brave-browser', 'brave']
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    system = platform.system()
    candidates = []
    if system == 'Darwin':
        candidates = ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
                      '/Applications/Chromium.app/Contents/MacOS/Chromium',
                      '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser']
    elif system == 'Windows':
        for root in (os.environ.get('PROGRAMFILES', r'C:\Program Files'),
                     os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)'),
                     os.environ.get('LOCALAPPDATA', '')):
            candidates += [rf'{root}\Google\Chrome\Application\chrome.exe',
                           rf'{root}\Microsoft\Edge\Application\msedge.exe']
    return next((c for c in candidates if c and Path(c).exists()), None)


def _has_pywebview() -> bool:
    try:
        import webview  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _app_window(url: str) -> subprocess.Popen | None:
    """Open the GUI in a browser window without tabs or address bar; returns the process (or None)."""
    exe = _chromium()
    if not exe:
        return None
    profile = Path.home() / '.cache' / 'mrs-sim' / 'window-profile'   # own profile: the process lives as long as the window
    profile.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([exe, f'--app={url}', f'--user-data-dir={profile}', '--no-first-run',
                             '--no-default-browser-check', '--window-size=1500,950'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description='MRS-Sim GUI')
    ap.add_argument('--host', default=None, help='interface to listen on (default 127.0.0.1, or 0.0.0.0 with --remote)')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--desktop', '--native', action='store_true', dest='desktop',
                    help='open in its own window; the server stops when the window is closed')
    ap.add_argument('--remote', action='store_true', help='listen on all interfaces; open http://<server>:<port> elsewhere')
    ap.add_argument('--no-show', action='store_true', help='do not open a browser')
    ap.add_argument('--idle-exit', type=float, default=0,
                    help='stop the server this many seconds after the last browser tab was closed (0 = never)')
    a = ap.parse_args()

    host = a.host or ('0.0.0.0' if a.remote else '127.0.0.1')
    url = f'http://127.0.0.1:{a.port}/'

    # A server is already running here (e.g. the other launcher): just open a window / tab on it.
    if not a.remote and _port_in_use('127.0.0.1', a.port):
        if a.desktop and _app_window(url):
            return
        webbrowser.open(url)
        return

    os.chdir(REPO)   # the simulator resolves basis sets and configs relative to the repository root
    from nicegui import app, ui
    from . import app as gui_app
    gui_app.register()

    native = a.desktop and _has_pywebview()
    show = not (a.no_show or a.remote or a.desktop)

    if a.desktop and not native:
        def open_window():
            proc = _app_window(url)
            if proc is None:                      # no Chromium-family browser: fall back to a normal tab
                webbrowser.open(url)
                return
            def wait():
                proc.wait()
                app.shutdown()
            threading.Thread(target=wait, daemon=True).start()
        app.on_startup(open_window)

    if a.idle_exit > 0:
        clients = {'n': 0, 'gen': 0}

        def connected():
            clients['n'] += 1
            clients['gen'] += 1

        def disconnected():
            clients['n'] = max(0, clients['n'] - 1)
            gen = clients['gen']

            def later():
                if clients['n'] == 0 and clients['gen'] == gen:
                    app.shutdown()
            threading.Timer(a.idle_exit, later).start()

        app.on_connect(connected)
        app.on_disconnect(disconnected)

    ui.run(title='MRS-Sim', favicon=str(gui_app.ASSETS / 'favicon.png'), dark=gui_app.STATE.dark, reload=False,
           host=host, port=a.port, native=native, show=show, storage_secret=None,
           window_size=(1500, 950) if native else None)


if __name__ in {'__main__', '__mp_main__'}:
    sys.exit(main())

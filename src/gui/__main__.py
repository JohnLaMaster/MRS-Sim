"""Start the MRS-Sim GUI.

    python -m src.gui                 # local: opens a browser tab on this machine
    python -m src.gui --native        # local: own window (needs pywebview)
    python -m src.gui --remote        # serve on all interfaces, e.g. on a lab server
"""
import argparse
import os

from .state import REPO


def main():
    ap = argparse.ArgumentParser(description='MRS-Sim GUI')
    ap.add_argument('--host', default=None, help='interface to listen on (default 127.0.0.1, or 0.0.0.0 with --remote)')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--native', action='store_true', help='open in a desktop window instead of a browser')
    ap.add_argument('--remote', action='store_true', help='listen on all interfaces; open http://<server>:<port> elsewhere')
    ap.add_argument('--no-show', action='store_true', help='do not open a browser')
    a = ap.parse_args()

    os.chdir(REPO)   # the simulator resolves basis sets and configs relative to the repository root
    from nicegui import ui
    from . import app as gui_app
    gui_app.register()
    host = a.host or ('0.0.0.0' if a.remote else '127.0.0.1')
    ui.run(title='MRS-Sim', favicon=str(gui_app.ASSETS / 'favicon.png'), dark=True, reload=False,
           host=host, port=a.port, native=a.native, show=not (a.no_show or a.remote), storage_secret=None)


if __name__ in {'__main__', '__mp_main__'}:
    main()

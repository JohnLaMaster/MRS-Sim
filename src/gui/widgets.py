"""Small reusable widgets: server-side file picker and a generic dict editor."""
import json
from pathlib import Path

from nicegui import ui

from .state import REPO


class FilePicker(ui.dialog):
    """Pick a file or folder on the machine running MRS-Sim (works locally and remotely)."""

    def __init__(self, start=REPO, suffixes=None, folder=False, title='Choose a file', allow_folder=False):
        """folder: pick folders only; allow_folder: pick a matching file or the current folder."""
        super().__init__()
        self.path = Path(start).expanduser()
        if self.path.is_file():
            self.path = self.path.parent
        self.suffixes, self.folder = suffixes, folder
        with self, ui.card().classes('panel').style('width: 640px; max-width: 95vw'):
            ui.label(title).classes('text-base font-semibold')
            self.where = ui.input().props('dense outlined').classes('w-full mono')
            self.where.on('keydown.enter', lambda: self._goto(self.where.value))
            self.listing = ui.column().classes('w-full gap-0').style('height: 360px; overflow-y: auto')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=lambda: self.submit(None)).props('flat')
                if folder or allow_folder:
                    ui.button('Use this folder', on_click=lambda: self.submit(str(self.path)))
        self._show()

    def _goto(self, p):
        p = Path(p).expanduser()
        if p.is_dir():
            self.path = p
            self._show()
        elif p.is_file() and not self.folder:
            self.submit(str(p))

    def _show(self):
        self.where.value = str(self.path)
        self.listing.clear()
        with self.listing:
            if self.path.parent != self.path:
                ui.item('..', on_click=lambda: self._goto(self.path.parent)).classes('mono')
            try:
                entries = sorted(self.path.iterdir(), key=lambda q: (not q.is_dir(), q.name.lower()))
            except PermissionError:
                entries = []
            for q in entries:
                if q.name.startswith('.'):
                    continue
                if q.is_dir():
                    ui.item(f'{q.name}/', on_click=lambda q=q: self._goto(q)).classes('mono')
                elif not self.folder and (not self.suffixes or q.suffix.lower() in self.suffixes):
                    ui.item(q.name, on_click=lambda q=q: self.submit(str(q))).classes('mono')


def rel(path: str) -> str:
    """Path relative to the repository when possible (keeps configs portable)."""
    try:
        return './' + Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def _parse(text, like):
    """Parse text back into the type of the original value."""
    if isinstance(like, bool):
        return bool(text)
    if isinstance(like, (int, float)) and not isinstance(like, bool):
        try:
            return type(like)(float(text)) if isinstance(like, int) and float(text).is_integer() else float(text)
        except ValueError:
            return like
    if isinstance(like, list):
        try:
            return json.loads('[' + str(text) + ']')
        except json.JSONDecodeError:
            return [x.strip() for x in str(text).split(',') if x.strip()]
    return text


def dict_editor(d: dict, columns: int = 5, on_change=None, labels: dict = None, units: dict = None):
    """Edit every key of a flat config dict (numbers, lists, strings, booleans).

    labels: display caption per key (default: the key); units: suffix shown in the entry box."""
    labels, units = labels or {}, units or {}
    with ui.grid(columns=columns).classes('w-full gap-2'):
        for key, val in d.items():
            if isinstance(val, dict):
                continue
            with ui.column().classes('gap-1'):
                if key in labels:
                    ui.label(labels[key]).classes('muted').style('font-size: 11px')
                else:
                    ui.label(key).classes('mono muted').style('font-size: 11px')
                if isinstance(val, bool):
                    def flip(e, key=key):
                        d[key] = e.value
                        on_change and on_change()
                    ui.switch(value=val, on_change=flip).props('dense')
                else:
                    text = ', '.join(str(v) for v in val) if isinstance(val, list) else str(val)

                    def set_(e, key=key):
                        d[key] = _parse(e.value, d[key])
                        on_change and on_change()
                    inp = ui.input(value=text, on_change=set_).props('dense outlined').classes('w-full')
                    if key in units:
                        inp.props(f'suffix="{units[key]}"')

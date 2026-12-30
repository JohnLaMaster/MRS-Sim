"""MRS-Sim GUI: page layout, header (logo, config files, theme) and tabs."""
from pathlib import Path

from nicegui import app, ui

from . import dropzone, prefs, theme
from .database_tab import DatabaseTab
from .design import DesignTab
from .fit_tab import FitTab
from .format_tab import FormatTab
from .run_tab import RunTab
from .series_tab import SeriesTab
from .state import CONFIG_DIR, AppState
from .widgets import FilePicker

ASSETS = Path(__file__).parent / 'assets'
STATE = AppState()   # one shared state: everyone connected to this server edits the same config


def index(tab: str = 'design'):
    s = STATE
    theme.install(s.accent)
    dropzone.install()
    dark = ui.dark_mode(s.dark)
    theme.apply(s.dark, s.accent)

    footer_status = {'label': None}

    def status(text):
        if footer_status['label'] is not None:
            footer_status['label'].text = text

    design = DesignTab(s, status)
    runner = RunTab(s, status)
    series = SeriesTab(s, status)
    fit = FitTab(s, status, on_use=lambda: design.refresh(), design=design)
    database = DatabaseTab(s, status, on_send=lambda: (design.refresh(), runner.sync()))
    fmt = FormatTab(s, status)

    def set_dark(v):
        s.dark = v
        prefs.save(dark=v)   # the next start opens in this theme
        dark.value = v
        theme.apply(v, s.accent)
        mode_btn.props(f"icon={'light_mode' if v else 'dark_mode'}")
        design.restyle()
        fit.result.refresh()
        database.right.refresh()

    def set_accent(name):
        s.accent = name
        prefs.save(accent=name)
        theme.apply(s.dark, name)
        design.restyle()
        fit.result.refresh()
        database.right.refresh()

    async def open_cfg():
        p = await FilePicker(s.path or CONFIG_DIR, suffixes={'.json'}, title='Open config')
        if not p:
            return
        try:
            s.load(p)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Could not open {p}: {e}', type='negative')
            return
        cfg_name.text = s.name
        design.refresh()
        series.refresh()
        database.refresh()
        runner.sync()
        ui.notify(f'Opened {s.name}')

    def save_cfg():
        p = s.save()
        ui.notify(f'Saved {p.name}', type='positive')

    async def save_as():
        with ui.dialog() as dlg, ui.card().classes('panel').style('width: 560px'):
            ui.label('Save config as').classes('font-semibold')
            inp = ui.input(value=str(s.path or CONFIG_DIR / 'untitled.json')).props('dense outlined').classes('w-full mono')
            with ui.row().classes('w-full justify-end'):
                ui.button('Cancel', on_click=lambda: dlg.submit(None)).props('flat')
                ui.button('Save', on_click=lambda: dlg.submit(inp.value))
        p = await dlg
        if p:
            p = Path(p).expanduser()
            if p.suffix != '.json':
                p = p.with_suffix('.json')
            s.save(p)
            cfg_name.text = s.name
            ui.notify(f'Saved {p}', type='positive')

    with ui.header().classes('items-center gap-4 q-px-md').style('height: 56px; border-bottom: 1px solid var(--border)'):
        ui.image('/gui-assets/logo_mark.png').style('width: 32px; height: 32px')
        with ui.row().classes('items-baseline gap-2'):
            ui.label('MRS-Sim').classes('text-lg font-bold')
            ui.label('Synthetic MRS Data').classes('muted')
        with ui.tabs().classes('tabbar q-ml-lg') as tabs:
            t_fit = ui.tab('Fit distributions', label='Fit Distributions')
            t_design = ui.tab('Design')
            t_series = ui.tab('Spectral series', label='Spectral Series')
            t_db = ui.tab('Database')
            t_run = ui.tab('Run & export', label='Run & Export')
            t_fmt = ui.tab('NIfTI-MRS format', label='NIfTI-MRS').mark('tab-nifti')
        ui.space()
        with ui.row().classes('items-center gap-1 raised q-px-sm').style('height: 34px'):
            ui.icon('description').classes('muted')
            cfg_name = ui.label(s.name).classes('mono')
        ui.button(icon='folder_open', on_click=open_cfg).props('flat dense').tooltip('Open config')
        ui.button(icon='save', on_click=save_cfg).props('flat dense').tooltip('Save config')
        ui.button(icon='save_as', on_click=save_as).props('flat dense').tooltip('Save config as…')
        with ui.button(icon='palette').props('flat dense').tooltip('Accent colour'):
            with ui.menu():
                for name in theme.ACCENTS:
                    ui.menu_item(name, on_click=lambda n=name: set_accent(n))
        mode_btn = ui.button(icon='light_mode' if s.dark else 'dark_mode',
                             on_click=lambda: set_dark(not s.dark)).props('flat dense').tooltip('Light / dark').mark('theme-toggle')

    start = {'fit': t_fit, 'series': t_series, 'run': t_run, 'database': t_db, 'db': t_db,
             'nifti': t_fmt, 'format': t_fmt}.get(tab.lower(), t_design)
    with ui.tab_panels(tabs, value=start).classes('w-full q-pa-md').style('background: transparent'):
        with ui.tab_panel(t_fit):
            fit.build()
        with ui.tab_panel(t_design):
            design.build()
        with ui.tab_panel(t_series):
            series.build()
        with ui.tab_panel(t_db):
            database.build()
        with ui.tab_panel(t_run):
            runner.build()
        with ui.tab_panel(t_fmt):
            fmt.build()
    def tab_changed(e):
        runner.sync()
        if e.value == 'Database':
            database.refresh()   # the basis set may have changed on the Design tab
        if e.value == 'Design':
            design.outputs.refresh()   # export switches may have changed on the Run & export tab
        if e.value == 'Spectral series':
            series.refresh()     # reference basis set and components come from the Design tab
    tabs.on_value_change(tab_changed)

    with ui.footer().classes('items-center q-px-md').style('height: 28px; border-top: 1px solid var(--border); font-size: 11px'):
        footer_status['label'] = ui.label('ready').classes('muted')
        ui.space()
        ui.label('MRS-Sim · open source').classes('muted')


def register():
    """Register the page and static assets (call once before ui.run)."""
    app.add_static_files('/gui-assets', str(ASSETS))
    dropzone.register()
    ui.page('/', title='MRS-Sim')(index)

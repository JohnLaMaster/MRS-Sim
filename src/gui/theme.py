"""Colours, fonts and global CSS for the MRS-Sim GUI."""
from nicegui import ui

PALETTES = {
    'dark': dict(bg='#0E1116', panel='#161B22', raised='#1E252F', border='#2A323D',
                 text='#E6EDF3', muted='#9AA4B1', violet='#A58BF7', amber='#F4A259',
                 plot='#0B0E13', grid='#1C232C', on_accent='#071412'),
    'light': dict(bg='#F3F5F8', panel='#FFFFFF', raised='#EEF1F5', border='#D9DEE5',
                  text='#131820', muted='#58616E', violet='#6B4CD6', amber='#EE8E3A',
                  plot='#FFFFFF', grid='#E8ECF1', on_accent='#FFFFFF'),
}
ACCENTS = {  # name -> (dark theme, light theme)
    'Logo blue': ('#4C9AF0', '#015498'),
    'Larmor teal': ('#2EC4B6', '#0B7A70'),
}


def colors(dark: bool, accent: str) -> dict:
    c = dict(PALETTES['dark' if dark else 'light'])
    c['accent'] = ACCENTS[accent][0 if dark else 1]
    return c


def _vars(c: dict) -> str:
    return ';'.join(f'--{k.replace("_", "-")}:{v}' for k, v in c.items())


def install(accent: str = 'Logo blue'):
    """Add fonts and CSS once per page."""
    d, l = colors(True, accent), colors(False, accent)
    ui.add_head_html('<link rel="stylesheet" href="/gui-assets/fonts/fonts.css">')  # bundled: works offline
    ui.add_css(f'''
body.body--light {{ {_vars(l)} }}
body.body--dark  {{ {_vars(d)} }}
body {{ background: var(--bg); color: var(--text); font-family: Inter, system-ui, sans-serif; font-size: 13px; }}
.q-header, .q-footer {{ background: var(--panel) !important; color: var(--text) !important; border-color: var(--border) !important; }}
.mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
.muted {{ color: var(--muted); }}
.panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
.raised {{ background: var(--raised); border-radius: 8px; }}
.label-caps {{ font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }}
.chip-on {{ background: color-mix(in srgb, var(--accent) 18%, transparent); color: var(--accent); border: 1px solid color-mix(in srgb, var(--accent) 40%, transparent); }}
.chip-off {{ background: transparent; color: var(--muted); border: 1px solid var(--border); text-decoration: line-through; }}
.chip {{ padding: 2px 8px; border-radius: 6px; font: 500 11px 'JetBrains Mono', monospace; cursor: pointer; user-select: none; }}
.chip-mm.chip-on {{ background: color-mix(in srgb, var(--violet) 18%, transparent); color: var(--violet); border-color: color-mix(in srgb, var(--violet) 40%, transparent); }}
.art {{ border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; cursor: pointer; min-height: 40px; }}
.art-disabled {{ opacity: .4; cursor: default; }}
.b0-groups .q-item[aria-disabled="true"] {{ opacity: 1 !important; cursor: default !important; font-size: 11px;
    font-weight: 600; color: var(--muted); min-height: 26px; }}   /* field-strength header (T2 dropdown) */
.b0-groups .q-item:not([aria-disabled="true"]) {{ padding-left: 26px; }}
.art-on {{ background: var(--raised); border-color: color-mix(in srgb, var(--accent) 45%, transparent); }}
.dot {{ width: 8px; height: 8px; border-radius: 4px; flex: none; background: var(--border); }}
.art-on .dot {{ background: var(--accent); }}
.tabbar {{ background: var(--raised); border: 1px solid var(--border); border-radius: 10px; padding: 3px; }}
.tabbar .q-tab {{ border-radius: 7px; min-height: 32px; text-transform: none; font-weight: 600; color: var(--muted); }}
.tabbar .q-tab--active {{ background: var(--panel); color: var(--text); }}
.tabbar .q-tab__indicator {{ display: none; }}
.q-tab-panels, .q-tab-panel {{ background: transparent !important; padding: 0 !important; }}
/* header 56 + tab padding 2 x 16 + footer 28 + a few px of rounding: the page itself never scrolls */
.workspace {{ height: calc(100vh - 124px); overflow: hidden; }}
.col-scroll {{ overflow-y: auto; max-height: 100%; }}
/* a column whose last panel reaches down to the bottom of the workspace, level with the neighbouring column */
.col-fill > .panel:last-child {{ flex: 1 0 auto; }}
.ptable td, .ptable th {{ padding: 5px 10px; border-top: 1px solid var(--border); vertical-align: middle; }}
.ptable th {{ background: var(--raised); color: var(--muted); font-weight: 600; text-align: left; border-top: 0; }}
.ptable tr.child td {{ background: color-mix(in srgb, var(--raised) 55%, transparent); }}
.ptable tr.off td {{ opacity: .55; }}
.q-field--dense .q-field__control, .q-field--dense .q-field__marginal {{ height: 30px; }}
/* dense selects the same height as dense inputs (Quasar gives the select's native area 40px) */
.q-field--dense.q-select:not(.q-select--with-chips) .q-field__control {{ min-height: 30px; }}
.q-field--dense.q-select:not(.q-select--with-chips) .q-field__native {{ min-height: 30px; padding-top: 0; padding-bottom: 0; }}
.q-field__native, .q-field__input {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; }}
.q-btn {{ text-transform: none; font-weight: 600; }}
.q-btn.btn-run {{ background: var(--amber) !important; color: #1A1206 !important; }}
.badge-planned {{ font-size: 10px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; padding: 2px 7px; border-radius: 5px; background: var(--raised); color: var(--violet); }}
/* units (prefix/suffix) centred on the number instead of sitting on the baseline */
.q-field__prefix, .q-field__suffix {{ align-self: center; padding-top: 0; padding-bottom: 0; line-height: 1; font-size: 13px; color: var(--muted); }}
.src-toggle {{ border: 1px solid var(--border); border-radius: 7px; overflow: hidden; }}
.src-toggle .q-btn {{ font-size: 11.5px; font-weight: 500; padding: 0 9px; min-height: 26px; color: var(--muted); }}
.src-toggle .q-btn.bg-primary {{ color: var(--on-accent) !important; }}
.nicegui-log {{ background: var(--plot); border: 1px solid var(--border); border-radius: 8px; font: 12px/1.6 'JetBrains Mono', monospace; color: var(--text); }}
''')


def apply(dark: bool, accent: str):
    """Switch theme / accent on the current page."""
    c = colors(dark, accent)
    ui.colors(primary=c['accent'], secondary=c['violet'], accent=c['amber'], dark=c['panel'])
    ui.run_javascript(f"document.body.style.setProperty('--accent', '{c['accent']}')")


def plot_layout(dark: bool, accent: str, **kw) -> dict:
    c = colors(dark, accent)
    layout = dict(paper_bgcolor=c['plot'], plot_bgcolor=c['plot'],
                  font=dict(family='Inter, sans-serif', size=11, color=c['muted']),
                  margin=dict(l=40, r=12, t=10, b=36), showlegend=False,
                  xaxis=dict(gridcolor=c['grid'], zeroline=False, linecolor=c['border']),
                  yaxis=dict(gridcolor=c['grid'], zeroline=False, linecolor=c['border']))
    layout.update(kw)
    return layout

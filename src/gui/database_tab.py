"""Database tab: the in vivo NMR database (src/database.py) with per-quantity source selection, a stick
spectrum of the selected metabolite and "Use in simulation" (concentration -> amplitude, T2 -> Lorentzian d),
which writes distributions into the Design tab's config."""
import html
import re
import unicodedata

import numpy as np

from nicegui import run, ui

from .. import database as db
from . import theme
from .pathology_view import PathologyView

ALL = 'All sources'
QLABEL = {'shift': ('Chemical Shift (δ)', 'ppm'), 'mult': ('Multiplicities', ''), 'J': ('Scalar Coupling (J)', 'Hz'),
          'T2': ('T2', 'ms'), 'conc': ('Concentrations', 'mM')}
NUMERIC = {'shift', 'J', 'T2', 'conc'}
# T2 depends on B0: the T2 dropdowns group their sources under a field-strength header. A source's field
# strength comes from the Citations sheet's "B0" column; T2_B0 overrides it; without either it is 3 T (every
# T2 source in the database so far). The "Recommended" ranges are derived from the 3 T sources.
T2_B0 = {}                    # source id -> tesla, e.g. {'12': 7.0}
T2_B0_DEFAULT = 3.0
B0_HEADER = '__b0__'          # value prefix of the (unselectable) header options
B0_ALL = '@'                  # 'All sources@7' : every source of one field strength
B0_MISMATCH_T = 0.5           # warn when a T2 is from a field this far from the simulation's
MODEL_ID = 't2model'          # a T2 moved to the simulation's B0 with the T2-B0 slope of Gudmundson 2023 (src/t2_model.py)
TABLE_LABEL = {'shift': 'δ', 'mult': 'Mult.', 'J': 'J', 'conc': 'Conc.'}   # the dropdown above says "Chemical Shift (δ)"; the table column only "δ (ppm)"


def _esc(x):
    return html.escape(str(x)) if x is not None else ''


class DatabaseTab:
    def __init__(self, state, status, on_send=None):
        self.s = state
        self.status = status
        self.on_send = on_send
        self.sheet = 'metabolites'
        self.query = ''
        self.in_basis_only = False
        self.pick = {}          # quantity -> variant id or ALL
        self.sel = None         # index into metabolites
        self.use = {}
        self.mismatch = []      # T2 labels sent from another field strength than the simulation's
        self.view = 'nmr'      # 'nmr': the NMR database; 'path': healthy / pathology values (Gudmundson 2023)
        self.path = PathologyView(self)
        self._defaults()

    # ------------------------------------------------------------------ data
    @property
    def d(self):
        return db.load()

    def _defaults(self):
        v = self.d['variants']
        for q in QLABEL:
            ids = [x['id'] for x in v.get(q, [])]
            if q == 'T2':   # all sources of the field strength nearest the simulation's B0
                alls = [k for k in self.t2_options() if str(k).startswith(ALL)]
                if self.pick.get(q) not in ids or not alls:
                    self.pick[q] = self.t2_all(self.nearest_b0())
                continue
            if self.pick.get(q) not in ids + [ALL]:
                self.pick[q] = ALL if q in ('T2', 'conc') or not ids else ids[0]
        if self.sel is None:
            mets = self.d['metabolites']
            self.sel = next((i for i, m in enumerate(mets) if m['abbr'] == 'NAA'), 0 if mets else None)
            self._reset_use()

    def shown(self, q):
        vs = self.d['variants'].get(q, [])
        pick = self.pick[q]
        if q == 'T2' and str(pick).startswith(ALL + B0_ALL):
            return [x for x in vs if self.t2_b0(x) == float(pick[len(ALL + B0_ALL):])]
        return vs if pick == ALL else [x for x in vs if x['id'] == pick]

    # ------------------------------------------------------------------ field strength (T2)
    def sim_b0(self) -> float:
        try:
            return float(self.s.cfg.get('B0') or 0)
        except (TypeError, ValueError):
            return 0.0

    def t2_b0(self, v) -> float:
        """Field strength (T) of a T2 variant: the model is evaluated at the simulation's B0."""
        if v.get('id') == MODEL_ID:
            return self.sim_b0()
        return T2_B0.get(v.get('source')) or db.variant_b0(v) or T2_B0_DEFAULT

    def t2_groups(self, vs) -> dict:
        """{tesla: [variants]}, lowest field first."""
        out = {}
        for x in vs:
            out.setdefault(self.t2_b0(x), []).append(x)
        return dict(sorted(out.items()))

    def nearest_b0(self) -> float:
        fields = list(self.t2_groups(self.d['variants'].get('T2', [])))
        b0 = self.sim_b0()
        return min(fields, key=lambda f: abs(f - b0)) if fields and b0 else (fields[0] if fields else T2_B0_DEFAULT)

    def t2_all(self, b0: float) -> str:
        """The "All sources" value of one field strength (plain ALL while there is only one)."""
        return ALL if len(self.t2_groups(self.d['variants'].get('T2', []))) <= 1 else f'{ALL}{B0_ALL}{b0:g}'

    @staticmethod
    def b0_label(b0: float, model=False) -> str:
        return f'{b0:.2f} T · model' if model else f'{b0:g} T'

    def model_variant(self):
        return {'id': MODEL_ID, 'source': '6', 'region': None, 'label': 'Gudmundson 2023 model', 'cols': {}}

    def t2_model(self):
        from ..pathology import DIR
        from .. import t2_model
        return t2_model.load(DIR / 't2_model.json')

    def model_anchor(self, m, k):
        """The measured T2 source the model moves to the simulation's B0: of the field strength nearest it,
        "Recommended" if there is one, else the first source with a value. None without any."""
        opts = [v for v in self.d['variants'].get('T2', []) if db.value_range(m['moieties'][k]['row'], v)]
        if not opts:
            return None
        b0 = self.sim_b0()
        near = min({self.t2_b0(v) for v in opts}, key=lambda f: abs(f - b0))
        opts = [v for v in opts if self.t2_b0(v) == near]
        return next((v for v in opts if v['source'] == 'rec'), opts[0])

    def model_range(self, m, k):
        """(low, high, value) at the simulation's B0 for moiety k of metabolite m, or None.
        Anchored: a measured source's range shifted by slope x (B0 - its field strength). Without a measured
        source, the model's own prediction (only for metabolites the model has enough data for) +- its
        residual SD."""
        from .. import t2_model
        model, b0 = self.t2_model(), self.sim_b0()
        if not model or not b0:
            return None
        a = self.model_anchor(m, k)
        if a:
            lo, hi, val = db.value_range(m['moieties'][k]['row'], a)
            dt = t2_model.slope_ms_per_T(model) * (b0 - self.t2_b0(a))
            return max(lo + dt, 1.0), max(hi + dt, 1.0), max(val + dt, 1.0)
        name = t2_model.model_name(m.get('abbr') or '', m['moieties'][k].get('group') or '')
        rep = self.s.cfg.get('report') or {}
        r = t2_model.predict(model, name, b0, rep.get('localization') or rep.get('sequence_name') or '') if name else None
        if not r:
            return None
        t2, sd, _n = r
        return max(t2 - sd, 1.0), t2 + sd, t2

    def vrange(self, q, m, k, v):
        if v and v.get('id') == MODEL_ID:
            return self.model_range(m, k) if q == 'T2' else None
        return db.value_range(m['moieties'][k]['row'], v) if v else None

    def variants(self, q):
        """The sources of a quantity for the Use-in-simulation cards (T2: plus the model)."""
        vs = list(self.d['variants'].get(q, []))
        if q == 'T2' and self.t2_model():
            vs.append(self.model_variant())
        return vs

    def vname(self, v, q, m=None, k=None, short=False):
        """Display name of a source; the model names its anchor: 'Recommended → 2.90 T'."""
        if v.get('id') != MODEL_ID:
            return db.variant_name(v, q)
        a = self.model_anchor(m, k) if m is not None else None
        if a:
            return f'{db.variant_name(a, q)} → {self.sim_b0():.2f} T'
        return v['label'] if short else f'{v["label"]} · {self.sim_b0():.2f} T'

    def model_refs(self, m, k) -> list:
        """Citations of a model value: its anchor's, then Gudmundson 2023 (the slope)."""
        a = self.model_anchor(m, k)
        refs = db.cite_refs(a['source'], 'T2') if a else []
        return refs + [n for n in db.cite_refs('6', 'T2') if n not in refs]

    def components(self):
        return self.s.basis().get('components', [])

    def basis_name(self, met):
        comps = self.components()
        name = db.mrssim_name(met, comps)
        return name, name in comps

    # ------------------------------------------------------------------ layout
    def build(self):
        with ui.row().classes('w-full workspace gap-3 no-wrap items-stretch'):
            with ui.column().classes('col-scroll gap-3 no-wrap').style('width: 260px; flex: none'):
                self.view_switch()   # outside the refreshables: always there, whichever view is shown
                self.left()
            with ui.column().classes('col-scroll gap-3').style('flex: 1; min-width: 0'):
                self.center()
            with ui.column().classes('col-scroll col-fill gap-3').style('width: 420px; flex: none'):
                self.right()

    def refresh(self):
        self._defaults()
        self.left.refresh()
        self.center.refresh()
        self.right.refresh()

    # ------------------------------------------------------------------ left
    def view_switch(self):
        ui.toggle({'nmr': 'NMR database', 'path': 'Pathologies'}, value=self.view, on_change=self.set_view) \
            .props('dense no-caps unelevated toggle-color=primary spread').classes('src-toggle w-full') \
            .style('flex: none; min-height: 30px').mark('db-view')

    def set_view(self, e):
        self.view = e.value
        self.refresh()

    @ui.refreshable_method
    def left(self):
        if self.view == 'path':
            self.path.left()
            return
        meta = self.d['meta']
        with ui.column().classes('panel w-full gap-2'):
            ui.label('Sheets').classes('label-caps')
            for key, sh in meta.get('sheets', {}).items():
                on = key == self.sheet
                with ui.row().classes('w-full items-center no-wrap gap-2 cursor-pointer') \
                        .style('padding: 6px 8px; border-radius: 7px;' +
                               ('background: var(--raised); color: var(--text)' if on else 'color: var(--muted)')) \
                        .on('click', lambda k=key: self.set_sheet(k)):
                    ui.icon('table_chart', size='16px')
                    ui.label(sh['title']).style('font-size: 12px; line-height: 1.3; flex: 1')
                    ui.button(icon='open_in_new', on_click=lambda u=sh['url']: ui.navigate.to(u, new_tab=True)) \
                        .props('flat dense round size=xs').classes('muted').tooltip('Open the sheet')
            if not meta.get('sheets'):
                ui.label('No snapshot yet: press Sync.').classes('muted')
        with ui.column().classes('panel w-full gap-2'):
            ui.label('Snapshot').classes('label-caps')
            ui.label(f"Synced {meta.get('synced', 'never')}").classes('mono')
            n = len(meta.get('citations', {}))
            ui.label(f'{len(self.d["metabolites"])} metabolites · {n} references').classes('muted')
            self.sync_btn = ui.button('Sync from Google Sheets', icon='sync', on_click=self.sync).props('outline dense')
            ui.label('Downloads every sheet listed in Database/README.md into Database/snapshot/ and resolves '
                     'new DOIs to BibTeX. Sources, regions and metabolites are read from the sheet layout, so '
                     'new columns and rows need no code changes.').classes('muted').style('font-size: 11px')

    def set_sheet(self, key):
        self.sheet = key
        self.left.refresh()
        self.center.refresh()

    async def sync(self):
        self.sync_btn.props('loading')
        self.status('syncing the database…')
        lines = []
        try:
            await run.io_bound(db.sync, lines.append)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Sync failed: {type(e).__name__}: {e}', type='negative', multi_line=True)
            self.status('sync failed')
            return
        finally:
            self.sync_btn.props(remove='loading')
        problems = [l for l in lines if 'DOI' in l]
        ui.notify(lines[-1] if lines else 'synced', type='warning' if problems else 'positive',
                  multi_line=True, caption='; '.join(problems)[:300] or None)
        self.status('database synced')
        self.refresh()

    # ------------------------------------------------------------------ center
    @ui.refreshable_method
    def center(self):
        if self.view == 'path':
            self.path.center()
            return
        with ui.column().classes('panel w-full gap-3').style('min-height: 100%'):
            if self.sheet != 'metabolites':
                self.generic()
                return
            with ui.row().classes('w-full items-end gap-3'):
                for q, (lab, unit) in QLABEL.items():
                    if q == 'T2':
                        opts = self.t2_options()
                    else:
                        opts = {ALL: ALL, **{x['id']: db.variant_name(x, q) for x in self.d['variants'].get(q, [])}}
                    with ui.column().classes('gap-0'):
                        ui.label(f'{lab} ({unit})' if unit else lab).classes('muted').style('font-size: 11px')
                        sel = ui.select(opts, value=self.pick[q], on_change=lambda e, q=q: self.set_pick(q, e.value)) \
                            .props('dense outlined options-dense').style('width: 200px')
                        if q == 'T2':
                            self.grouped_select(sel, opts)
                ui.space()
                ui.input(placeholder='Search', value=self.query, on_change=self.set_query) \
                    .props('dense outlined clearable debounce=250').style('width: 170px')
                ui.switch('In basis set', value=self.in_basis_only, on_change=self.set_in_basis).props('dense')
            self.table_html = ui.html(self.table(), sanitize=False).classes('w-full') \
                .style('overflow: auto; border: 1px solid var(--border); border-radius: 9px; max-height: calc(100vh - 250px)')
            self.table_html.on('click', self.row_clicked, js_handler=(
                '(e) => { const tr = e.target.closest("tr[data-m]"); if (tr) emit(Number(tr.dataset.m)); }'))
            ui.label('Each column names its source (Citations sheet). "Recommended" ranges are derived from the '
                     'literature columns of the same quantity (hover the header). Click a metabolite to use its '
                     'values.').classes('muted').style('font-size: 11px')

    def t2_options(self) -> dict:
        """{value: label} for the T2 dropdown: a header per field strength, its sources below it."""
        groups = self.t2_groups(self.d['variants'].get('T2', []))
        opts = {}
        for b0, vs in groups.items():
            opts[f'{B0_HEADER}{b0:g}'] = self.b0_label(b0)
            opts[self.t2_all(b0)] = ALL
            opts.update({x['id']: db.variant_name(x, 'T2') for x in vs})
        return opts

    def grouped_select(self, sel, opts):
        """Field-strength headers of a T2 dropdown: not selectable; the sources below them are indented."""
        heads = ','.join(f"'{v}'" for k, v in opts.items() if str(k).startswith(B0_HEADER))
        sel.props(f':option-disable="o => [{heads}].includes(o.label)" popup-content-class="b0-groups"')
        return sel

    def set_pick(self, q, v):
        if str(v).startswith(B0_HEADER):
            return
        self.pick[q] = v
        if q in ('T2', 'conc'):
            self._reset_use()
            self.right.refresh()
        self.table_html.content = self.table()

    def set_query(self, e):
        self.query = e.value or ''
        self.table_html.content = self.table()

    def set_in_basis(self, e):
        self.in_basis_only = e.value
        self.table_html.content = self.table()

    def row_clicked(self, e):
        self.sel = int(e.args)
        self._reset_use()
        self.table_html.content = self.table()
        self.right.refresh()

    def table(self) -> str:
        cols = [(q, v) for q in QLABEL for v in self.shown(q)]
        css = ('<style>.dbt{border-collapse:separate;border-spacing:0;font-size:12px;width:100%}'
               '.dbt th,.dbt td{padding:5px 10px;text-align:left;vertical-align:top;white-space:nowrap}'
               '.dbt thead{position:sticky;top:0;z-index:1}'
               '.dbt thead th{background:var(--raised);color:var(--muted);font-weight:600;'
               'border-bottom:1px solid var(--border);vertical-align:bottom}'
               '.dbt thead th.span{text-align:center;border-bottom:1px solid var(--muted)}'
               '.dbt thead th.sub{font-weight:500}'
               '.dbt .num{text-align:right}.dbt td.num{font-family:"JetBrains Mono",monospace}'
               '.dbt tr.grp td{border-top:1px solid var(--border)}'
               '.dbt tr[data-m]{cursor:pointer}.dbt tr[data-m]:hover td{background:color-mix(in srgb,var(--raised) 70%,transparent)}'
               '.dbt tr.sel td{background:color-mix(in srgb,var(--accent) 14%,transparent)!important}'
               '.dbt .pill{display:inline-block;padding:0 7px;border-radius:5px;font-size:11px;'
               'border:1px solid var(--border);color:var(--muted)}'
               '.dbt .pill.on{color:var(--accent);border-color:color-mix(in srgb,var(--accent) 45%,transparent)}'
               '</style>')
        # two header rows: quantity (unit) on top; with several sources, one column per source / region below
        top = ['<th rowspan="2">Metabolite</th>', '<th rowspan="2">Abbr.</th>', '<th rowspan="2">Group</th>']
        sub = []
        for q in QLABEL:
            vs = self.shown(q)
            if not vs:
                continue
            lab, unit = QLABEL[q]
            lab = TABLE_LABEL.get(q, lab)
            title = _esc(f'{lab} ({unit})' if unit else lab)
            num = 'num' if q in NUMERIC else ''
            if len(vs) == 1:   # one source: the dropdown names it
                top.append(f'<th rowspan="2" class="{num}">{title}</th>')
            else:
                top.append(f'<th colspan="{len(vs)}" class="span">{title}</th>')
                for v in vs:
                    tip = self.d.get('legend', {}).get(v['region'] or '', '')
                    if (v['source'] or '').startswith('rec'):
                        tip = 'From ' + db.refs_name(db.source_refs(v['source'], q))
                    sub.append(f'<th class="{num} sub" title="{_esc(tip)}">{_esc(db.variant_name(v, q))}</th>')
            if q == 'mult':   # which protons the J values (next column) couple
                top.append('<th rowspan="2">Interaction</th>')
        top.append('<th rowspan="2">Basis set</th>')
        if not sub:   # a single header row
            top = [t.replace(' rowspan="2"', '') for t in top]
        head = f'<tr>{"".join(top)}</tr><tr>{"".join(sub)}</tr>' if sub else f'<tr>{"".join(top)}</tr>'
        body = []
        mult_last = ([v for q, v in cols if q == 'mult'] or [None])[-1]
        qry = self.query.lower().strip()
        for i, m in enumerate(self.d['metabolites']):
            name, inb = self.basis_name(m)
            if self.in_basis_only and not inb:
                continue
            if qry and not any(qry in (x or '').lower() for x in (m['name'], m['abbr'], db.show_abbr(m['abbr']), name)):
                continue
            for k, mo in enumerate(m['moieties']):
                cls = ' '.join(c for c in ('grp' if k == 0 else '', 'sel' if i == self.sel else '') if c)
                cells = [f'<td><b>{self.name_html(m)}</b></td>' if k == 0 else '<td></td>',
                         f'<td class="mono">{_esc(db.show_abbr(m["abbr"])) if k == 0 else ""}</td>',
                         f'<td>{_esc(mo["group"] or "")}</td>']
                for q, v in cols:
                    t = db.cell(mo['row'], v)
                    if t is None:   # a metabolite-level value (T2, conc) on the first row only: blank below
                        t = '—' if k == 0 or q in ('shift', 'mult') else ''
                    cells.append(f'<td class="{"num" if q in NUMERIC else ""}">{_esc(t)}</td>')
                    if q == 'mult' and v is mult_last:
                        cells.append(f'<td class="mono">{_esc(mo["interaction"] or "")}</td>')
                cells.append(f'<td><span class="pill {"on" if inb else ""}">{_esc(name)} {"✓" if inb else "· not in basis"}'
                             '</span></td>' if k == 0 else '<td></td>')
                body.append(f'<tr data-m="{i}" class="{cls}">{"".join(cells)}</tr>')
        if not body:
            body.append(f'<tr><td colspan="{5 + len(cols)}" class="muted">No metabolites match.</td></tr>')
        return f'{css}<table class="dbt"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'

    @staticmethod
    def name_html(m) -> str:
        """The name on the lines the sheet shows it on; a citation mark '[1]' becomes 'Choi 2012' in small type
        on a line of its own underneath."""
        pat = r'\s*\[(\d+(?:\+\d+)?)\]'
        lines = m.get('lines') or [m['name']]
        refs = [n for t in lines for n in re.findall(pat, t)]
        out = '<br>'.join(_esc(re.sub(pat, '', t)) for t in lines if re.sub(pat, '', t).strip())
        if refs:   # the citation on its own line under the name
            out += ('<br><span class="muted" style="font-weight:400;font-size:10px">'
                    f'{_esc(db.refs_name(refs) or ", ".join(refs))}</span>')
        return out

    def generic(self):
        g = db.parse_generic(self.sheet)
        ui.label(self.d['meta']['sheets'].get(self.sheet, {}).get('title', self.sheet)).classes('label-caps')
        numeric = [all(re.fullmatch(r'[-−+]?\d+(\.\d+)?|－|-|', r[i].strip()) for r in g['rows'])
                   and any(r[i].strip() for r in g['rows']) for i in range(len(g['columns']))]
        head = ''.join(f'<th class="{"num" if numeric[i] else ""}">{_esc(c)}</th>' for i, c in enumerate(g['columns']))
        rows = ''.join('<tr>' + ''.join(f'<td class="{"num" if numeric[i] else ""}" style="white-space: normal">'
                                         f'{_esc(c)}</td>' for i, c in enumerate(r)) + '</tr>' for r in g['rows'])
        ui.html('<style>.gt{border-collapse:collapse;font-size:12px;width:100%}.gt th,.gt td{padding:5px 10px;'
                'text-align:left;vertical-align:top;border-top:1px solid var(--border)}.gt th{position:sticky;top:0;'
                'background:var(--raised);color:var(--muted);font-weight:600}.gt .num{text-align:right}.gt td.num{'
                'font-family:"JetBrains Mono",monospace}</style>'
                f'<table class="gt"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>', sanitize=False) \
            .classes('w-full').style('overflow: auto; border: 1px solid var(--border); border-radius: 9px; '
                                     'max-height: calc(100vh - 210px)')

    # ------------------------------------------------------------------ right
    def met(self):
        mets = self.d['metabolites']
        return mets[self.sel] if self.sel is not None and self.sel < len(mets) else None

    def _options(self, q, m, k):
        return [v for v in self.variants(q) if self.vrange(q, m, k, v)]

    def _t2_rows(self, m):
        return [k for k in range(len(m['moieties'])) if self._options('T2', m, k)]

    def _reset_use(self):
        m = self.met()
        self.use = {}
        if m is None:
            return
        for q, mode in (('conc', 'uniform'), ('T2', 'fixed')):
            rows = self._t2_rows(m) if q == 'T2' else [0]
            moiety = rows[0] if rows else 0
            opts = self._options(q, m, moiety)
            want = self.pick.get(q)
            if q == 'T2':   # sources measured near the simulation's B0 first, then the model
                near = [o for o in opts if o['id'] != MODEL_ID and abs(self.t2_b0(o) - self.sim_b0()) <= B0_MISMATCH_T]
                model = [o for o in opts if o['id'] == MODEL_ID]
                opts = near + model + [o for o in opts if o not in near + model] if self.sim_b0() else opts
            v = next((o for o in opts if o['id'] == want), None) or \
                next((o for o in opts if o['source'] == 'rec'), None) or (opts[0] if opts else None)
            self.use[q] = {'on': v is not None, 'mode': mode, 'moiety': moiety, 'variant': v['id'] if v else None}
            self._fill(q)

    def _fill(self, q):
        u, m = self.use[q], self.met()
        v = next((x for x in self.variants(q) if x['id'] == u['variant']), None)
        r = self.vrange(q, m, u['moiety'], v)
        u['lo'], u['hi'], u['value'] = r if r else (None, None, None)

    def t2_role(self):
        return 'T2' if self.s.cfg.get('b0') else 'T2*'

    @ui.refreshable_method
    def right(self):
        if self.view == 'path':
            self.path.right()
            return
        m = self.met()
        with ui.column().classes('panel w-full gap-2'):
            if m is None:
                ui.label('Select a metabolite.').classes('muted')
                return
            name, inb = self.basis_name(m)
            with ui.row().classes('w-full items-baseline justify-between no-wrap'):
                ui.label(m['name']).classes('text-base font-semibold')
                ui.label(f'{name} · {"in basis set" if inb else "not in basis set"}') \
                    .classes('mono').style(f'color: {"var(--accent)" if inb else "var(--muted)"}; font-size: 11px')
            self.nmr_plot(m)
        with ui.column().classes('panel w-full gap-2'):
            ui.label('Use in simulation').classes('label-caps')
            if not inb:
                ui.label(f'{name} is not a component of the current basis set '
                         f'({self.s.cfg.get("PM_basis_set", "—")}); choose a basis set that has it on the Design tab.') \
                    .classes('muted')
            self.use_card(m, 'conc', f'Concentration → {name}_ampl', 'mM')
            self.use_card(m, 'T2', f'{self.t2_role()} → {name}_lorentzLB', 'ms')
            ui.label('Concentrations become amplitudes in mM. Components that keep the copula or default ranges '
                     'are on their own scale, so send concentrations for every component you simulate '
                     '("All in basis set").').classes('muted').style('font-size: 11px')
            with ui.row().classes('w-full gap-2 no-wrap'):
                ui.button('Send to Design', icon='east', on_click=lambda: self.send([m])) \
                    .props('' if inb else 'disable').style('flex: 1').mark('db-send')
                ui.button('All in basis set', icon='done_all', on_click=self.send_all).props('outline').mark('db-send-all') \
                    .tooltip('The same sources and modes for every basis component the database has values for')

    def nmr_plot(self, m):
        """The selected metabolite's spectrum and its caption (also shown in the Pathologies view)."""
        self.plot = ui.plotly(self.sticks(m)).classes('w-full').style(self.PLOT_CSS)
        sv = self.stick_variant()
        ui.label(f'First-order multiplets, {self.LINEWIDTH_HZ:g} Hz lines at {self.s.carrier_MHz():.1f} MHz; '
                 f'areas ∝ protons per group · δ: {db.variant_name(sv, "shift") if sv else "—"}') \
            .classes('muted').style('font-size: 11px')

    def use_card(self, m, q, title, unit):
        u = self.use.get(q)
        with ui.column().classes('w-full gap-2').style('border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px'):
            with ui.row().classes('w-full items-center justify-between no-wrap'):
                ui.checkbox(title, value=bool(u and u['on']), on_change=lambda e: self._set(q, 'on', e.value)) \
                    .props('dense' + ('' if u and u['variant'] else ' disable'))
                if u and u['variant']:
                    ui.toggle({'uniform': 'Uniform', 'fixed': 'Fixed'}, value=u['mode'],
                              on_change=lambda e: self._set(q, 'mode', e.value)) \
                        .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
            if not u or not u['variant']:
                ui.label('No value in the database.').classes('muted')
                return
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                if q == 'T2' and len(m['moieties']) > 1:
                    rows = self._t2_rows(m)
                    ui.select({k: m['moieties'][k]['group'] or f'row {k + 1}' for k in rows}, value=u['moiety'],
                              on_change=lambda e: self._set(q, 'moiety', e.value)) \
                        .props('dense outlined options-dense').style('width: 96px').tooltip('Group')
                srcs = self._options(q, m, u['moiety'])
                if q == 'T2':   # grouped by field strength, like the dropdown above the table
                    opts = {}
                    for b0, vs in self.t2_groups(srcs).items():
                        model = any(o['id'] == MODEL_ID for o in vs)
                        opts[f'{B0_HEADER}{b0:g}'] = self.b0_label(b0, model and len(vs) == 1)
                        opts.update({o['id']: self.vname(o, q, m, u['moiety'], short=True) for o in vs})
                else:
                    opts = {o['id']: self.vname(o, q) for o in srcs}
                sel = ui.select(opts, value=u['variant'], on_change=lambda e: self._set(q, 'variant', e.value)) \
                    .props('dense outlined options-dense').style('flex: 1').tooltip('Source')
                if q == 'T2':
                    self.grouped_select(sel, opts)
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                if u['mode'] == 'uniform':
                    for k, lab in (('lo', 'low'), ('hi', 'high')):
                        ui.number(value=u[k], format='%.4g', prefix=lab, suffix=unit,
                                  on_change=lambda e, k=k: self._set(q, k, e.value, refresh=False)) \
                            .props('dense outlined').style('flex: 1')
                else:
                    ui.number(value=u['value'], format='%.4g', prefix='value', suffix=unit,
                              on_change=lambda e: self._set(q, 'value', e.value, refresh=False)) \
                        .props('dense outlined').style('flex: 1')
            if q == 'T2':
                warn = self.b0_warning(u)
                if warn:
                    ui.label(warn).style('font-size: 11px; color: var(--amber)').mark('t2-b0-warning')
                if u['variant'] == MODEL_ID:
                    from .. import t2_model
                    mdl, a = self.t2_model(), self.model_anchor(m, u['moiety'])
                    slope = t2_model.slope_ms_per_T(mdl)
                    if a:
                        dt = slope * (self.sim_b0() - self.t2_b0(a))
                        txt = (f'{db.variant_name(a, q)} ({self.t2_b0(a):g} T) moved to {self.sim_b0():.2f} T: '
                               f'{dt:+.1f} ms, with the T2–B0 slope of Gudmundson 2023 ({slope:.1f} ms/T; linear '
                               f'meta-regression refitted on {mdl["n"]} values).')
                    else:
                        txt = (f'No measured value: the T2–B0 meta-regression of Gudmundson 2023 (refitted on '
                               f'{mdl["n"]} values), ± its residual SD ({mdl["residual_sd_ms"]:.0f} ms).')
                    ui.label(txt).classes('muted').style('font-size: 11px')
                self.d_label = ui.label(self._d_text()).classes('mono').style('font-size: 11px; color: var(--accent)')
                ui.label(f'Used as d in exp(−d t): d = 1/{self.t2_role()} − {db.BASIS_PREBROADENING:g} s⁻¹ (the basis '
                         f'pre-broadening). {"T2, because the B0 simulator is on." if self.t2_role() == "T2" else "T2*, because no B0 simulator is included."}') \
                    .classes('muted').style('font-size: 11px')

    def _d_text(self):
        u = self.use['T2']
        try:
            if u['mode'] == 'fixed':
                return f'd = {db.d_from_T2(u["value"]):.3g} s⁻¹'
            return f'd uniform {db.d_from_T2(u["hi"]):.3g} – {db.d_from_T2(u["lo"]):.3g} s⁻¹'
        except (TypeError, ZeroDivisionError):
            return 'd = —'

    def b0_warning(self, u) -> str:
        """A note when the selected T2 was measured at a field strength other than the simulation's."""
        v = next((x for x in self.variants('T2') if x['id'] == u.get('variant')), None)
        b0 = self.sim_b0()
        if not v or v['id'] == MODEL_ID or not b0 or abs(self.t2_b0(v) - b0) <= B0_MISMATCH_T:
            return ''
        return (f'Measured at {self.t2_b0(v):g} T; the simulation is at {b0:.2f} T. T2 shortens as B0 rises, '
                'so consider a source near the simulation\'s field or the model.')

    def _set(self, q, key, value, refresh=True):
        if str(value).startswith(B0_HEADER):
            return
        u = self.use[q]
        u[key] = value
        if key in ('variant', 'moiety'):
            if key == 'moiety':
                opts = self._options(q, self.met(), value)
                if u['variant'] not in [o['id'] for o in opts]:
                    u['variant'] = opts[0]['id'] if opts else None
            self._fill(q)
        if refresh:
            self.right.refresh()
        elif q == 'T2' and getattr(self, 'd_label', None):
            self.d_label.text = self._d_text()

    # ------------------------------------------------------------------ spectrum
    LINEWIDTH_HZ = 2.0   # Lorentzian FWHM of the drawn lines: narrow enough to show the multiplets
    PLOT_PX = 160        # spectrum height used to place the peak labels
    # the spectrum shrinks with the window (resized by NiceGUI's ResizeObserver), so "Use in simulation" below it
    # fits without scrolling: 120 px at a 860 px tall page, 230 px from 970 px up
    PLOT_CSS = 'height: clamp(120px, calc(100vh - 740px), 230px)'
    MULT_N = {'d': 1, 't': 2, 'q': 3, 'p': 4}   # splittings of a first-order multiplet letter

    def _variant(self, q):
        vs = self.d['variants'].get(q, [])
        return next((v for v in vs if v['id'] == self.pick[q]), vs[0] if vs else None)

    def stick_variant(self):
        return self._variant('shift')

    @staticmethod
    def _js(text):
        """'7.65 / 4.04' -> [7.65, 4.04]; '−15.59' -> [15.59] (first order: only |J| matters)."""
        return [abs(float(x.replace('−', '-'))) for x in re.findall(r'[-−]?\d+(?:\.\d+)?', text or '')]

    def lines(self, m):
        """[(ppm, weight, group label)] of every line, first-order multiplets split by the J values.
        A row without a group is another proton of the group above (e.g. the two ³CH₂ protons of NAA)."""
        vs, vm, vj = self.stick_variant(), self._variant('mult'), self._variant('J')
        # J values by coupled position, from the "Interaction" column ('2-3' couples positions 2 and 3): a row
        # whose own J cell is empty (Lac ³CH₃) borrows the J of its partner (Lac ²CH, 2-3: 6.93 Hz)
        by_pos, cur = {}, None
        for mo in m['moieties']:
            js = self._js(db.cell(mo['row'], vj) if vj else '')
            for p in re.findall(r'\d+', unicodedata.normalize('NFKC', mo['interaction'] or '')):
                by_pos.setdefault(p, []).extend(js)
        groups = []
        for mo in m['moieties']:
            x = db.value_range(mo['row'], vs) if vs else None
            if mo['group']:
                cur = mo['group']
            if not x:
                continue
            if mo['group'] or not groups:
                groups.append([mo['group'] or '', []])
            mult = ((db.cell(mo['row'], vm) if vm else '') or 's').strip().lower()
            js = self._js(db.cell(mo['row'], vj) if vj else '')
            if not js and mult not in ('s', '—', '-'):
                pos = re.match(r'\d+', unicodedata.normalize('NFKC', cur or ''))
                js = by_pos.get(pos.group(0), []) if pos else []
            groups[-1][1].append((x[2], mult, js))
        out = []
        for g, rows in groups:
            h = db.protons(g) / len(rows)
            for k, (x, mult, js) in enumerate(rows):
                comps = [(0.0, h)]
                splits = []
                if mult.startswith('m'):
                    splits = js
                else:
                    ji = 0
                    for ch in mult:
                        for _ in range(self.MULT_N.get(ch, 0)):
                            if js:
                                splits.append(js[min(ji, len(js) - 1)])
                        if ch in self.MULT_N:
                            ji += 1
                for J in splits:
                    comps = [(o + sgn * J / 2, w / 2) for o, w in comps for sgn in (-1, 1)]
                out.append((x, comps, g if k == 0 else ''))
        return out

    def sticks(self, m):
        """Spectrum of the selected metabolite: Lorentzian lines at the current field, the multiplets from the
        shift, multiplicity and J columns selected above; group labels above the peaks."""
        c = theme.colors(self.s.dark, self.s.accent)
        mhz = self.s.carrier_MHz() or 123.2
        lines = self.lines(m)
        lay = theme.plot_layout(self.s.dark, self.s.accent, margin=dict(l=12, r=12, t=8, b=40),
                                xaxis=dict(title='Chemical Shift (δ) (ppm)', autorange=False, gridcolor=c['grid'],
                                           zeroline=False),
                                yaxis=dict(visible=False, fixedrange=True))
        cfg = {'displaylogo': False, 'responsive': True, 'displayModeBar': False}
        if not lines:
            return {'data': [], 'layout': lay, 'config': cfg}
        xs = [x for x, _, _ in lines]
        lo, hi = min(xs), max(xs)
        span = max(hi - lo, 0.6) + 0.5
        mid = (lo + hi) / 2
        x0, x1 = mid + span / 2, mid - span / 2          # reversed ppm axis
        ppm = np.linspace(x1, x0, 2400)
        hw = self.LINEWIDTH_HZ / 2 / mhz                  # half width at half maximum [ppm]
        y = np.zeros_like(ppm)
        for x, comps, _ in lines:
            for off, w in comps:
                y += w * hw ** 2 / ((ppm - (x + off / mhz)) ** 2 + hw ** 2)
        peaks = [(x, float(y[np.abs(ppm - x) <= max(abs(o) for o, _ in comps) / mhz + 3 * hw].max()), g, '')
                 for x, comps, g in lines]
        curve = (ppm, y)
        labels, ymax = self.place_labels(peaks, span, plot_px=(380, self.PLOT_PX - 48), curve=curve)
        lay['xaxis']['range'] = [x0, x1]
        lay['yaxis']['range'] = [-0.06 * ymax, ymax]       # room below the baseline: the bottom is visible
        data = [dict(x=ppm.tolist(), y=y.tolist(), mode='lines', line=dict(color=c['accent'], width=1.6),
                     hoverinfo='x', fill=None),
                dict(x=[x0, x1], y=[0, 0], mode='lines', line=dict(color=c['border'], width=1), hoverinfo='skip')]
        lay['annotations'] = [dict(x=x, y=yy, text=g, showarrow=False, xanchor='center', yanchor='bottom',
                                   font=dict(size=11, color=c['text'], family='JetBrains Mono, monospace'))
                              for x, yy, g in labels]
        return {'data': data, 'layout': lay, 'config': cfg}

    @staticmethod
    def place_labels(pts, span, plot_px, curve=None):
        """Labels centred above their peaks, never on the spectrum or on another label: a label sits
        above the highest point of the spectrum (or of any stick) under its own width; labels that
        would collide move up a level. pts: [(ppm, height, label, _)]."""
        w_px, h_px = plot_px
        hmax = max(p[1] for p in pts)
        ymax = hmax * 1.45
        sticks = pts
        pts = [p for p in pts if p[2]]   # only labelled peaks get a label; everything blocks labels
        if not pts:
            return [], ymax
        order = sorted(pts, key=lambda p: -p[1])
        for _ in range(3):   # the y scale depends on how high the labels go
            ppm_per_px = span / w_px
            y_per_px = ymax / h_px
            lab_h, pad = 14 * y_per_px, 4 * y_per_px
            placed = []
            for x, h, g, _t in order:
                half = (len(g) * 7 + 6) / 2 * ppm_per_px
                reach = half + 2 * ppm_per_px
                if curve is not None:
                    cx, cy = curve
                    sel = np.abs(cx - x) <= reach
                    under = [float(cy[sel].max())] if sel.any() else [h]
                else:
                    under = [p[1] for p in sticks if abs(p[0] - x) <= reach]
                y = max(under) + pad
                moved = True
                while moved:
                    moved = False
                    for px, py, ph in placed:
                        if abs(px - x) < half + ph and py - lab_h < y < py + lab_h:
                            y = py + lab_h + pad / 2
                            moved = True
                placed.append((x, y, half))
            top = max(py for _, py, _ in placed) + lab_h + pad
            if top <= ymax * 1.001:
                break
            ymax = top
        return [(px, py, g) for (px, py, _), (_, _, g, _t) in zip(placed, order)], ymax

    # ------------------------------------------------------------------ send
    def _apply(self, m, use) -> list:
        """Write the overrides and their provenance for one metabolite; returns the labels written."""
        name, inb = self.basis_name(m)
        if not inb:
            return []
        smp = self.s.cfg['sampling']
        ov, prov = smp['parameters'], smp.setdefault('provenance', {})
        done = []
        for q, u in use.items():
            if not u.get('on') or not u.get('variant'):
                continue
            v = next(x for x in self.variants(q) if x['id'] == u['variant'])
            k = u.get('moiety', 0)
            refs = self.model_refs(m, k) if v['id'] == MODEL_ID else db.cite_refs(v['source'], q)
            if q == 'conc':
                label = f'{name}_ampl'
                if u['mode'] == 'fixed':
                    ov[label] = {'fixed': float(u['value'])}
                    note = f'{u["value"]:.4g} mM'
                else:
                    ov[label] = {'uniform': {'loc': float(u['lo']), 'scale': max(float(u['hi']) - float(u['lo']), 1e-9)}}
                    note = f'{u["lo"]:.4g} – {u["hi"]:.4g} mM'
                what = 'concentration'
            else:
                label = f'{name}_lorentzLB'
                role = self.t2_role()
                if u['mode'] == 'fixed':
                    ov[label] = {'fixed': round(db.d_from_T2(float(u['value'])), 6)}
                    note = f'{role} {u["value"]:.4g} ms'
                else:
                    dlo, dhi = db.d_from_T2(float(u['hi'])), db.d_from_T2(float(u['lo']))
                    ov[label] = {'uniform': {'loc': round(dlo, 6), 'scale': round(max(dhi - dlo, 1e-9), 6)}}
                    note = f'{role} {u["lo"]:.4g} – {u["hi"]:.4g} ms'
                what = 'T2'
            if q == 'T2' and self.b0_warning(u):
                self.mismatch.append(label)
            prov[label] = {'from': 'database', 'metabolite': m['name'], 'quantity': q, 'what': what,
                           'variant': self.vname(v, q, m, k), 'cites': db.refs_name(refs), 'refs': refs, 'note': note,
                           'b0_T': self.t2_b0(v) if q == 'T2' else None,
                           'group': m['moieties'][u.get('moiety', 0)]['group'] if q == 'T2' else None}
            done.append(label)
        return done

    def _report_sources(self):
        """Fill the MRSsynMRS concentration / T2 source fields (if empty) with the DOIs used."""
        cites = self.d['meta'].get('citations', {})
        rep = self.s.cfg.setdefault('report', {})
        prov = self.s.cfg['sampling'].get('provenance', {})
        for q, field in (('conc', 'concentration_source'), ('T2', 't2_source')):
            refs = []
            for p in prov.values():
                if p.get('quantity') == q:
                    refs += [n for n in p['refs'] if n not in refs]
            dois = [db.BUILTIN_REFS['mrssim']['doi'] if n == 'mrssim' else cites[n]['doi'] or cites[n]['text'][:60]
                    for n in refs if n in cites or n == 'mrssim']
            mine = (rep.get(field) or '').startswith('database:')
            if dois and (mine or not (rep.get(field) or '').strip()):
                rep[field] = 'database: ' + '; '.join(dois)

    def send(self, mets, use=None):
        written = []
        self.mismatch = []
        for m in mets:
            written += self._apply(m, use or self.use)
        if not written:
            ui.notify('Nothing sent: no selected values for a component of this basis set.', type='warning')
            return
        self._report_sources()
        if self.on_send:
            self.on_send()
        ui.notify(f'Sent to Design: {", ".join(written[:6])}{" …" if len(written) > 6 else ""}', type='positive')
        if self.mismatch:
            ui.notify(f'T2 from another field strength than the simulation\'s ({self.sim_b0():.2f} T): '
                      f'{", ".join(self.mismatch[:6])}{" …" if len(self.mismatch) > 6 else ""}', type='warning')

    def send_all(self):
        """The current card settings (sources, modes) for every basis component in the database."""
        sent = []
        self.mismatch = []
        for m in self.d['metabolites']:
            if not self.basis_name(m)[1]:
                continue
            use = {}
            for q, u in self.use.items():
                if not u.get('on'):
                    continue
                rows = self._t2_rows(m) if q == 'T2' else [0]
                if not rows:
                    continue
                opts = self._options(q, m, rows[0])
                cur = next((x for x in self.variants(q) if x['id'] == u['variant']), None)
                v = next((o for o in opts if o['id'] == u['variant']), None) or \
                    next((o for o in opts if cur and o['source'] == cur['source']), None) or \
                    next((o for o in opts if o['source'] == 'rec'), None) or (opts[0] if opts else None)
                if not v:
                    continue
                lo, hi, typ = self.vrange(q, m, rows[0], v)
                use[q] = {'on': True, 'mode': u['mode'], 'variant': v['id'], 'moiety': rows[0],
                          'lo': lo, 'hi': hi, 'value': typ}
            if use:
                sent.append(m)
                self._apply(m, use)
        if not sent:
            ui.notify('No basis component has database values.', type='warning')
            return
        self._report_sources()
        if self.on_send:
            self.on_send()
        ui.notify(f'Sent database values for {len(sent)} components to Design', type='positive')
        if self.mismatch:
            ui.notify(f'{len(self.mismatch)} T2 values are from another field strength than the simulation\'s '
                      f'({self.sim_b0():.2f} T).', type='warning')

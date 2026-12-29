"""Database tab, "Pathologies" view: healthy concentrations (the NMR database or Gudmundson 2023 by age group),
optionally scaled by a pathology's concentration ratios from the Gudmundson 2023 meta-analysis
(src/pathology.py). Only the metabolites the pathology reports change; the result goes to the Design tab
like the NMR database view's values, with provenance and the citation."""
import html

from nicegui import run, ui

from .. import database as db
from .. import pathology as pa

HEALTHY = None   # "pathology" key of the healthy entry


def _esc(x):
    return html.escape(str(x)) if x is not None else ''


def _rng(lo, hi):
    return f'{lo:.3g} – {hi:.3g}'


class PathologyView:
    def __init__(self, tab):
        self.t = tab                 # the DatabaseTab: state, metabolites, basis names, send helpers
        self.group = 'Dementia'
        self.base = 'db:rec'
        self.spread = 'sd'
        self.by = 'mean'
        self.method = 'published'
        self.sig_only = False
        self.query = ''
        self.sel = 'NAA'
        self.mode = 'uniform'
        self.edit = {}               # user edits of the selected metabolite's values: lo, hi, value

    # ------------------------------------------------------------------ data
    @property
    def d(self):
        return pa.load()

    def doi_refs(self):
        """Citation numbers of the NMR database sheet that are the Gudmundson 2023 paper."""
        return [n for n, c in self.t.d['meta'].get('citations', {}).items() if (c.get('doi') or '').lower() == pa.DOI]

    def base_options(self):
        opts = {f'db:{v["id"]}': f'NMR database · {db.variant_name(v, "conc")}' for v in self.t.d['variants'].get('conc', [])}
        for g, lab in pa.HEALTHY_GROUPS.items():
            opts[f'gud:{g}'] = f'Gudmundson 2023 · healthy {lab.lower()}'
        return opts

    def _base(self, m):
        """(low, high, typical, note, refs, fallback) of one database metabolite, or None."""
        if self.base.startswith('gud:'):
            h = pa.healthy(self.base[4:], self.spread).get(m['abbr'])
            if h:
                lo, hi, mean, name, n = h
                spread = {'sd': '± SD', '2sd': '± 2 SD', 'ci': '95 % CI'}[self.spread]
                return lo, hi, mean, f'healthy {pa.HEALTHY_GROUPS[self.base[4:]].lower()} ({name}, mean {spread})', \
                    self.doi_refs(), False
            vid = 'rec'   # no value for this metabolite in the age group: the recommended range
        else:
            vid = self.base[3:]
        v = next((x for x in self.t.d['variants'].get('conc', []) if x['id'] == vid), None)
        r = db.value_range(m['moieties'][0]['row'], v) if v else None
        if not r or r[0] is None:
            return None
        lo, hi, typ = r
        return lo, hi, typ if typ is not None else (lo + hi) / 2, db.variant_name(v, 'conc'), \
            db.cite_refs(v['source'], 'conc'), self.base.startswith('gud:')

    def rows(self) -> list:
        ratios = pa.ratios(self.group, self.method) if self.group else {}
        out = []
        for m in self.t.d['metabolites']:
            r = ratios.get(m['abbr'])
            if self.group and not r:
                continue
            b = self._base(m)
            if b is None:
                continue
            lo, hi, typ, bnote, brefs, fallback = b
            applied = bool(r) and (pa.significant(r) or not self.sig_only)
            if applied:
                olo, ohi = pa.scale(lo, hi, r, self.by)
                otyp = typ * r['ratio']
            else:
                olo, ohi, otyp = lo, hi, typ
            name, inb = self.t.basis_name(m)
            out.append({'m': m, 'name': name, 'inb': inb, 'r': r, 'applied': applied, 'base': (lo, hi, typ),
                        'out': (olo, ohi, otyp), 'bnote': bnote, 'brefs': brefs, 'fallback': fallback})
        return out

    def row(self, abbr):
        return next((x for x in self.rows() if x['m']['abbr'] == abbr), None)

    def group_name(self):
        return pa.GROUP_NAMES.get(self.group, self.group) if self.group else 'Healthy'

    # ------------------------------------------------------------------ layout (called inside DatabaseTab's columns)
    def left(self):
        meta = self.d['meta']
        with ui.column().classes('panel w-full gap-2'):
            ui.label('Pathology meta-analysis').classes('label-caps')
            ui.label('Gudmundson et al. 2023: concentration ratios of clinical groups to their matched controls, '
                     'and healthy values by age group.').style('font-size: 12px')
            ui.label(f"agudmundson/mrs-database · MIT · {meta.get('commit', 'no snapshot')[:7]} · synced "
                     f"{meta.get('synced', 'never')}").classes('mono muted').style('font-size: 11px')
            with ui.row().classes('w-full gap-2 no-wrap'):
                self.sync_btn = ui.button('Sync', icon='sync', on_click=self.sync).props('outline dense no-wrap') \
                    .style('flex: none; padding: 0 10px')
                ui.button('Repository', icon='open_in_new',
                          on_click=lambda: ui.navigate.to(meta.get('repository', 'https://github.com/' + pa.GITHUB),
                                                          new_tab=True)).props('outline dense no-wrap').style('flex: 1')
        with ui.column().classes('panel w-full gap-1'):
            ui.label('Target').classes('label-caps')
            ui.input(placeholder='Search pathologies', value=self.query, on_change=self.set_query) \
                .props('dense outlined clearable debounce=200').classes('w-full')
            q = self.query.lower().strip()
            items = [(HEALTHY, 'Healthy (no pathology)', None, None)] + pa.pathologies()
            for key, label, n, sig in items:
                if q and key is not HEALTHY and q not in label.lower():
                    continue
                on = key == self.group
                with ui.row().classes('w-full items-baseline no-wrap gap-2 cursor-pointer') \
                        .style('padding: 6px 8px; border-radius: 7px;' +
                               ('background: var(--raised); color: var(--text)' if on else 'color: var(--muted)')) \
                        .on('click', lambda k=key: self.set_group(k)).mark(f'path-{label}'):
                    ui.label(label).style('font-size: 12px; flex: 1')
                    if n is not None:
                        ui.label(f'{n} · {sig}').classes('mono').style('font-size: 11px') \
                            .tooltip(f'{n} metabolites reported, {sig} with a 95 % CI that excludes 1')

    def center(self):
        rows = self.rows()
        with ui.column().classes('panel w-full gap-3').style('min-height: 100%'):
            with ui.row().classes('w-full items-baseline gap-3'):
                ui.label(self.group_name()).classes('text-base font-semibold')
                if self.group:
                    n_rep = len(self.d['published'][self.d['published'].Groups == self.group])
                    ui.label(f'vs. matched healthy controls · {n_rep} metabolites reported').classes('muted')
                ui.space()
                changed = sum(r['applied'] for r in rows)
                ui.label(f'{changed} database metabolites change' if self.group else f'{len(rows)} metabolites') \
                    .classes('mono').style('color: var(--accent); font-size: 11px')
            # every control: a caption on top, then a 40 px slot (the height of a dense select) centring the control,
            # so captions line up and toggles / switches sit level with the selects
            with ui.row().classes('w-full items-start gap-3'):
                with self._control('Healthy values' + (' to scale' if self.group else '')):
                    ui.select(self.base_options(), value=self.base, on_change=lambda e: self._set('base', e.value)) \
                        .props('dense outlined options-dense').style('width: 280px').mark('path-base')
                if self.base.startswith('gud:'):
                    with self._control('Range'):
                        ui.select({'sd': 'mean ± SD', '2sd': 'mean ± 2 SD', 'ci': '95 % CI of the mean'},
                                  value=self.spread, on_change=lambda e: self._set('spread', e.value)) \
                            .props('dense outlined options-dense').style('width: 170px')
                if self.group:
                    with self._control('Scale by'):
                        ui.toggle({'mean': 'Mean ratio', 'ci': '95 % CI bounds'}, value=self.by,
                                  on_change=lambda e: self._set('by', e.value)) \
                            .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
                    with self._control('Combined metabolites'):
                        ui.select({'published': 'As published (composite ratio)',
                                   'component': 'NAA, Glu, PCh from their own reports'},
                                  value=self.method, on_change=lambda e: self._set('method', e.value)) \
                            .props('dense outlined options-dense').style('width: 270px') \
                            .tooltip('The paper pools tNAA with NAA and Glx with Glu. The second option pools only '
                                     'the studies that report NAA, Glu or PCh on their own, when there are at least 3.')
                    with self._control('Filter'):
                        ui.switch('Only CI excluding 1', value=self.sig_only,
                                  on_change=lambda e: self._set('sig_only', e.value)).props('dense')
            self.table_html = ui.html(self.table(rows), sanitize=False).classes('w-full') \
                .style('overflow: auto; border: 1px solid var(--border); border-radius: 9px; max-height: calc(100vh - 290px)')
            self.table_html.on('click', self.row_clicked, js_handler=(
                '(e) => { const tr = e.target.closest("tr[data-a]"); if (tr) emit(tr.dataset.a); }'))
            ui.label(self.footnote()).classes('muted').style('font-size: 11px')

    @staticmethod
    def _control(caption):
        col = ui.column().classes('gap-0')
        with col:
            ui.label(caption).classes('muted').style('font-size: 11px; line-height: 16px')
            slot = ui.row().classes('items-center no-wrap').style('height: 40px')
        return slot

    def footnote(self):
        if not self.group:
            return ('Healthy values only. Gudmundson values are institutional units (≈ mM) from the meta-analysis; a '
                    'metabolite without a value for the age group uses the recommended range (marked †).')
        how = ('low × CI low, high × CI high' if self.by == 'ci' else 'low and high × the mean ratio')
        return (f'Ratio = {self.group_name()} / matched controls, pooled as in the paper (fixed effect up to 8 '
                'comparisons, random effects above). "Comparisons" counts clinical-control pairs per unit system '
                f'(/tCr, IU, mM), as the paper does. Ranges: {how}. Filled dots: 95 % CI excludes 1. Composite '
                'ratios apply to each member: tNAA → NAA; tCr → Cr, PCr; tCho → GPC, PCh, Ch; Glx → Glu; a member '
                'with its own ratio (NAAG, Gln) uses it. Metabolites the paper does not report keep their Design '
                'values.')

    def table(self, rows) -> str:
        css = ('<style>.pt{border-collapse:separate;border-spacing:0;font-size:12px;width:100%}'
               '.pt th,.pt td{padding:5px 10px;text-align:left;vertical-align:middle;white-space:nowrap}'
               '.pt thead{position:sticky;top:0;z-index:1}'
               '.pt thead th{background:var(--raised);color:var(--muted);font-weight:600;border-bottom:1px solid var(--border)}'
               '.pt .num{text-align:right}.pt td.num{font-family:"JetBrains Mono",monospace}'
               '.pt tbody tr td{border-top:1px solid var(--border)}'
               '.pt tr[data-a]{cursor:pointer}.pt tr[data-a]:hover td{background:color-mix(in srgb,var(--raised) 70%,transparent)}'
               '.pt tr.sel td{background:color-mix(in srgb,var(--accent) 14%,transparent)!important}'
               '.pt .ctr{text-align:center}.pt td.ctr.mono{font-family:"JetBrains Mono",monospace}'
               '.pt td svg{display:inline-block;vertical-align:middle}'
               '.pt .dim{color:var(--muted)}'
               '.pt .pill{display:inline-block;padding:0 7px;border-radius:5px;font-size:11px;'
               'border:1px solid var(--border);color:var(--muted)}'
               '.pt .pill.on{color:var(--accent);border-color:color-mix(in srgb,var(--accent) 45%,transparent)}'
               '</style>')
        if self.group:
            head = ('<th>Metabolite</th><th class="ctr">Abbr.</th><th class="ctr">From</th><th class="ctr">Ratio</th>'
                    '<th class="ctr">95 % CI</th><th class="ctr">Comparisons</th><th class="ctr">Change (0.6 – 1.4)</th>'
                    '<th class="num">Healthy (mM)</th><th class="num">Pathology (mM)</th><th>Basis set</th>')
        else:
            head = '<th>Metabolite</th><th class="ctr">Abbr.</th><th>Source</th><th class="num">Low (mM)</th><th class="num">High (mM)</th>' \
                   '<th class="num">Typical (mM)</th><th>Basis set</th>'
        body = []
        for x in rows:
            m, r = x['m'], x['r']
            sel = ' class="sel"' if m['abbr'] == self.sel else ''
            name = f'<b>{self.t.name_html(m)}</b>'   # on the lines the NMR database shows it on
            abbr = f'<span class="mono">{_esc(db.show_abbr(m["abbr"]))}</span>'
            basis = f'<span class="pill {"on" if x["inb"] else ""}">{_esc(x["name"])} {"✓" if x["inb"] else "· not in basis"}</span>'
            dag = ' †' if x['fallback'] else ''
            if self.group:
                up = r['ratio'] >= 1
                arrow = f'<span style="color:{"var(--amber, #F4A259)" if up else "var(--violet, #A58BF7)"}">{"▲" if up else "▼"}</span>'
                fx = lambda v: max(0.0, min(120.0, (v - 0.6) / 0.8 * 120))   # noqa: E731
                col = 'var(--accent)' if pa.significant(r) else 'var(--muted)'
                fill = col if pa.significant(r) else 'none'
                svg = (f'<svg width="124" height="14" viewBox="-2 0 124 14" role="img" aria-label="ratio {r["ratio"]:.3f}, '
                       f'95 % CI {r["lo"]:.3f} to {r["hi"]:.3f}"><line x1="60" y1="0" x2="60" y2="14" '
                       f'stroke="var(--muted)" stroke-dasharray="2 2"/><line x1="{fx(r["lo"]):.1f}" y1="7" '
                       f'x2="{fx(r["hi"]):.1f}" y2="7" stroke="{col}" stroke-width="2"/><circle cx="{fx(r["ratio"]):.1f}" '
                       f'cy="7" r="3.5" fill="{fill}" stroke="{col}" stroke-width="1.5"/></svg>')
                src = _esc(r['source'])
                out = _rng(*x['out'][:2]) if x['applied'] else '<span class="dim">unchanged</span>'
                cells = [name, abbr, f'<span title="{_esc(r["how"])}">{src}</span>',
                         f'{arrow} {r["ratio"]:.3f}', f'{r["lo"]:.3f} – {r["hi"]:.3f}', str(r['n']), svg,
                         _rng(*x['base'][:2]) + dag, f'<b>{out}</b>' if x['applied'] else out, basis]
                cls = ['', 'ctr', 'ctr mono', 'ctr mono', 'ctr mono', 'ctr mono', 'ctr', 'num', 'num', '']
            else:
                cells = [name, abbr, _esc(x['bnote']) + dag, f'{x["base"][0]:.3g}', f'{x["base"][1]:.3g}',
                         f'{x["base"][2]:.3g}', basis]
                cls = ['', 'ctr', '', 'num', 'num', 'num', '']
            body.append(f'<tr data-a="{_esc(m["abbr"])}"{sel}>' +
                        ''.join(f'<td class="{c}">{v}</td>' for c, v in zip(cls, cells)) + '</tr>')
        if not body:
            body.append('<tr><td class="dim">No values for this selection.</td></tr>')
        return f'{css}<table class="pt"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'

    def right(self):
        x = self.row(self.sel) or next(iter(self.rows()), None)
        with ui.column().classes('panel w-full gap-3'):
            if x is None:
                ui.label('Select a metabolite.').classes('muted')
                return
            m, r = x['m'], x['r']
            self.sel = m['abbr']
            ui.label(m['name']).classes('text-base font-semibold')
            sub = f'{x["name"]} · {"in basis set" if x["inb"] else "not in basis set"}'
            if r:
                sub += f' · {r["source"]} ×{r["ratio"]:.3f} · {r["n"]} comparisons'
            ui.label(sub).classes('mono').style(f'color: {"var(--accent)" if x["inb"] else "var(--muted)"}; font-size: 11px')
            self.t.nmr_plot(m)
            ui.html(self.bars(x), sanitize=False).classes('w-full')
            if r and r['how'] != 'own':
                ui.label(f'From {r["how"]}.').classes('muted').style('font-size: 11px')
        with ui.column().classes('panel w-full gap-3'):
            ui.label('Use in simulation').classes('label-caps')
            lo, hi, typ = self._values(x)
            with ui.column().classes('w-full gap-2').style('border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px'):
                with ui.row().classes('w-full items-center justify-between no-wrap'):
                    ui.label(f'Concentration → {x["name"]}_ampl').style('font-weight: 600')
                    ui.toggle({'uniform': 'Uniform', 'fixed': 'Fixed'}, value=self.mode,
                              on_change=lambda e: self._set('mode', e.value)) \
                        .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
                with ui.row().classes('w-full gap-2 no-wrap'):
                    if self.mode == 'uniform':
                        for k, lab, v in (('lo', 'low', lo), ('hi', 'high', hi)):
                            ui.number(value=round(v, 4), format='%.4g', prefix=lab, suffix='mM',
                                      on_change=lambda e, k=k: self.edit.__setitem__(k, e.value)) \
                                .props('dense outlined').style('flex: 1')
                    else:
                        ui.number(value=round(typ, 4), format='%.4g', prefix='value', suffix='mM',
                                  on_change=lambda e: self.edit.__setitem__('value', e.value)) \
                            .props('dense outlined').style('flex: 1')
                ui.label(self.provenance(x)['variant']).classes('muted').style('font-size: 11px')
            n = len(self.to_send())
            with ui.column().classes('w-full gap-2'):
                ui.button(f'Send {x["name"]} to Design', icon='east', on_click=lambda: self.send([x], single=True)) \
                    .props('' if x['inb'] else 'disable').mark('path-send')
                ui.button(f'Send all {n} {"changes" if self.group else "values"} to Design', icon='done_all',
                          on_click=lambda: self.send(self.to_send())).props('outline' + ('' if n else ' disable')) \
                    .mark('path-send-all')
                ui.label(('Only the metabolites the pathology changes are sent; every other one keeps its Design '
                          'setting.' if self.group else 'Every basis component with a value is sent.') +
                         f' Mode: {self.mode}.').classes('muted').style('font-size: 11px')

    def bars(self, x) -> str:
        lo, hi = x['base'][:2]
        olo, ohi = x['out'][:2]
        top = max(hi, ohi) * 1.1 or 1
        sc = lambda v: v / top * 330   # noqa: E731
        rows = [('Healthy', lo, hi, 'var(--muted)', 0.45)]
        if self.group:
            rows.append((self.group_name(), olo, ohi, 'var(--accent)', 1.0))
        svg = [f'<svg viewBox="0 0 340 {22 + 30 * len(rows)}" width="100%" role="img" aria-label="concentration ranges">']
        for i, (lab, a, b, col, op) in enumerate(rows):
            y = 4 + 30 * i
            svg.append(f'<text x="0" y="{y + 9}" font-size="10" fill="var(--muted)">{_esc(lab)} · {_rng(a, b)} mM</text>'
                       f'<rect x="{sc(a):.1f}" y="{y + 13}" width="{max(sc(b) - sc(a), 1.5):.1f}" height="9" rx="3" '
                       f'fill="{col}" fill-opacity="{op}"/>')
        y = 8 + 30 * len(rows)
        svg.append(f'<line x1="0" y1="{y}" x2="330" y2="{y}" stroke="var(--border)"/>'
                   f'<text x="0" y="{y + 11}" font-size="9" fill="var(--muted)">0</text>'
                   f'<text x="330" y="{y + 11}" font-size="9" text-anchor="end" fill="var(--muted)">{top:.3g} mM</text></svg>')
        return ''.join(svg)

    # ------------------------------------------------------------------ events
    def _set(self, key, value):
        setattr(self, key, value)
        self.edit = {}
        self.t.refresh()

    def set_group(self, key):
        self.group = key
        self.edit = {}
        self.t.refresh()

    def set_query(self, e):
        self.query = e.value or ''
        self.t.left.refresh()

    def row_clicked(self, e):
        self.sel = str(e.args)
        self.edit = {}
        self.t.center.refresh()
        self.t.right.refresh()

    async def sync(self):
        self.sync_btn.props('loading')
        lines = []
        try:
            await run.io_bound(pa.sync, lines.append)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Sync failed: {type(e).__name__}: {e}', type='negative', multi_line=True)
            return
        finally:
            self.sync_btn.props(remove='loading')
        ui.notify(lines[-1] if lines else 'synced', type='positive')
        self.t.refresh()

    # ------------------------------------------------------------------ send
    def _values(self, x):
        lo, hi, typ = x['out']
        return self.edit.get('lo', lo), self.edit.get('hi', hi), self.edit.get('value', typ)

    def to_send(self):
        return [x for x in self.rows() if x['inb'] and (x['applied'] or not self.group)]

    def provenance(self, x) -> dict:
        r = x['r']
        refs = list(x['brefs'])
        if x['applied']:
            refs += [n for n in self.doi_refs() if n not in refs]
            how = 'CI bounds' if self.by == 'ci' else 'mean ratio'
            variant = f'{self.group_name()} ×{r["ratio"]:.3f} ({r["source"]}, {how}) on {x["bnote"]}'
        else:
            variant = x['bnote'] + (' (unchanged)' if self.group else '')
        return {'variant': variant, 'refs': refs}

    def send(self, rows, single=False):
        smp = self.t.s.cfg['sampling']
        ov, prov = smp['parameters'], smp.setdefault('provenance', {})
        done = []
        for x in rows:
            if not x['inb']:
                continue
            lo, hi, typ = self._values(x) if single else x['out']
            label = f'{x["name"]}_ampl'
            if self.mode == 'fixed':
                ov[label] = {'fixed': float(typ)}
                note = f'{typ:.4g} mM'
            else:
                ov[label] = {'uniform': {'loc': float(lo), 'scale': max(float(hi) - float(lo), 1e-9)}}
                note = f'{lo:.4g} – {hi:.4g} mM'
            p = self.provenance(x)
            prov[label] = {'from': 'database', 'metabolite': x['m']['name'], 'quantity': 'conc', 'what': 'concentration',
                           'variant': p['variant'], 'cites': db.refs_name(p['refs']), 'refs': p['refs'], 'note': note,
                           'group': None, 'pathology': self.group}
            done.append(label)
        if not done:
            ui.notify('Nothing sent: no component of this basis set has a value here.', type='warning')
            return
        if self.group and not self.doi_refs():
            ui.notify('The NMR database sheet has no citation with the Gudmundson 2023 DOI; sync it to cite the paper.',
                      type='warning')
        self.t._report_sources()
        if self.t.on_send:
            self.t.on_send()
        ui.notify(f'Sent to Design ({self.group_name()}): {", ".join(done[:6])}{" …" if len(done) > 6 else ""}',
                  type='positive')

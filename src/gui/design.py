"""Design tab: basis set, reporting fields, components, parameter sources, artifacts, outputs, preview."""
import copy
import re
import json
import time
from pathlib import Path

import numpy as np
from nicegui import run, ui
from scipy import stats

from .. import engine
from ..distributions import CUSTOM, default_spec, resolve
from .. import signal_model as sm
from . import theme
from .state import (BASIS_DIR, CONFIG_DIR, REPORT_MAIN, REPORT_MORE, REPO, basis_info, is_mm, labels_for,
                    list_basis_sets)
from .dropzone import drop_target
from .widgets import FilePicker, dict_editor, rel

DISTS = ['uniform', 'norm', 'lognorm', 'truncnorm', 'halfnorm', 'gamma', 'beta', 'weibull_min',
         'nakagami', 'cauchy', 'expon', 'vonmises', 'truncnorm_gamma', 'uniform_gamma']
UNITS = {'ampl': '[a.u.]', 'lorentzLB': 's⁻¹', 'freqShift': 'Hz', 'gaussLB': 's⁻²', 'gaussLB_MM': 's⁻²',
         'global_freqShift': 'Hz', 'ph0': '°', 'ph1': '°', 'SNR': '—'}

with open(CONFIG_DIR / 'config_template.json') as _f:
    TEMPLATE = json.load(_f)
TEMPLATE_CRLB = {'ppm_range': [0.2, 4.2], 'spline': 'bspline', 'knot_spacing': 0.4,
                 'include': ['amp', 'd', 'g', 'fshift', 'phi0', 'phi1', 'beta'], 'chunk_size': 8}

# name, flag in config, short description
ARTIFACTS = [
    ('Noise', 'noise', 'complex Gaussian'),
    ('Baseline', 'baseline', 'baseline_cfg'),
    ('Residual water', 'reswater', 'resWater_cfg'),
    ('Line broadening', 'broadening', 'Voigt'),
    ('Zero-order phase', 'phi0', 'φ0'),
    ('First-order phase', 'phi1', 'φ1'),
    ('Global shift', 'fshift_g', 'all lines'),
    ('Line-level shifts', 'fshift_i', 'per line'),
    ('Eddy currents', 'eddy', 'FID-A model (A, tc)'),
    ('B0 inhomogeneity', 'b0', 'voxel field map'),
    ('Transients', 'transients', 'coils · averages'),
    ('Apodization', 'apodize', 'time domain'),
    ('Zero filling', 'zero_fill', 'points'),
]


def _spec_fields(spec):
    """(name, kwargs) -> list of (label, key, value) for the editor."""
    name, kw = next(iter(spec.items()))
    if name == 'uniform':
        lo = kw.get('loc', 0.0)
        return [('low', 'low', lo), ('high', 'high', lo + kw.get('scale', 1.0))]
    dist = resolve(name)
    shapes = [s.strip() for s in (dist.shapes or '').split(',') if s.strip()]
    keys = shapes if name in CUSTOM else shapes + ['loc', 'scale']   # MRS-Sim mixtures: loc 0, scale 1 fixed
    return [(k, k, kw.get(k, 1.0 if k in shapes else (0.0 if k == 'loc' else 1.0))) for k in keys]


def _spec_set(spec, key, value):
    name, kw = next(iter(spec.items()))
    if name == 'uniform':
        lo, hi = kw.get('loc', 0.0), kw.get('loc', 0.0) + kw.get('scale', 1.0)
        lo, hi = (value, hi) if key == 'low' else (lo, value)
        kw['loc'], kw['scale'] = lo, max(hi - lo, 1e-12)
    else:
        kw[key] = value


def _default_spec(name, like=None):
    if name == 'uniform':
        return {'uniform': {'loc': 0.0, 'scale': 1.0}}
    if name in CUSTOM:
        return default_spec(name, 1.0 if like is None else like)
    dist = resolve(name)
    shapes = [s.strip() for s in (dist.shapes or '').split(',') if s.strip()]
    kw = {s: 1.0 for s in shapes}
    kw.update(loc=0.0, scale=1.0)
    if like is not None:
        kw.update(loc=float(like), scale=max(abs(float(like)) * 0.1, 1e-3))
    return {name: kw}


# The signal model's Eq. 1a is rendered twice, on one line and on two; this shows the one-line version when it
# fits the panel (checked after every re-render and on resize).
SMOD_FIT_JS = """<script>
(() => {
  const fit = () => document.querySelectorAll('.smod-fit').forEach(box => {
    const one = box.querySelector('.smod-one'), two = box.querySelector('.smod-two');
    one.style.display = ''; two.style.display = 'none';
    const eq = one.querySelector('.smod-eq'), math = one.querySelector('math');
    if (eq && math && math.getBoundingClientRect().width > eq.clientWidth + 1) {
      one.style.display = 'none'; two.style.display = '';
    }
  });
  let queued = false;
  const later = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; fit(); }); } };
  new MutationObserver(later).observe(document.body, {childList: true, subtree: true});
  window.addEventListener('resize', later);
})();
</script>"""


def _tex_name(name, suffix='_signal_model.tex'):
    """'my run' -> 'my_run_signal_model.tex' (a typed .tex or the suffix itself is not doubled)."""
    stem = re.sub(r'[^\w.\-]+', '_', (name or '').strip()) or 'mrssim'
    for end in (suffix, '.tex'):
        if stem.endswith(end):
            stem = stem[: -len(end)]
    return stem + suffix


def _median(spec):
    try:
        name, kw = next(iter(spec.items()))
        return float(resolve(name)(**kw).median())
    except Exception:  # noqa: BLE001
        return 0.0


def _real(x):
    """Real channel of one signal ([transients,] re/im, Ns); transients are averaged."""
    x = np.asarray(x)
    while x.ndim > 2:
        x = x.mean(axis=0)
    return x[0]


class DesignTab:
    def __init__(self, state, status):
        self.s = state
        self.status = status
        self.expanded = {'ampl': False, 'lorentzLB': False, 'freqShift': False}
        self.preview_data = None
        self.sm_labels = True    # underbrace labels in the signal model (as in the paper)

    # ------------------------------------------------------------------ layout
    def build(self):
        ui.add_body_html(SMOD_FIT_JS)
        with ui.row().classes('w-full workspace gap-3 no-wrap items-stretch'):
            with ui.column().classes('col-scroll gap-3').style('width: 320px; flex: none'):
                self.left()
            with ui.column().classes('col-scroll gap-3').style('flex: 1; min-width: 0'):
                self.center()
            with ui.column().classes('col-scroll gap-3').style('width: 400px; flex: none'):
                self.right()

    def refresh(self):
        self.left_body.refresh()
        self.params_table.refresh()
        self.signal_model.refresh()
        self.artifacts.refresh()
        self.outputs.refresh()
        self.copula_row.refresh()
        self.signal_model.refresh()

    # ------------------------------------------------------------------ left
    def left(self):
        with ui.column().classes('panel w-full gap-4'):
            self.left_body()

    @ui.refreshable_method
    def left_body(self):
        cfg = self.s.cfg
        info = self.s.basis()
        ui.label('Basis set').classes('label-caps')
        options = list_basis_sets()
        cur = cfg.get('PM_basis_set')
        if cur and cur not in options:
            options.append(cur)
        with ui.column().classes('w-full gap-0') as zone:
            ui.select(options, value=cur, with_input=True, on_change=lambda e: self.set_basis(e.value)) \
                .props('dense outlined options-dense').classes('w-full mono')
            ui.label('Pick one, or drop a basis set (.mat) here').classes('muted').style('font-size: 11px')
        drop_target(zone, 'basis', self.basis_dropped)
        if info.get('error'):
            ui.label(f'Could not read basis set: {info["error"]}').classes('muted')
        hdr = info.get('header', {})

        def num(label, key, fmt='%.4g', suffix=None):
            with ui.column().classes('gap-0'):
                ui.label(label).classes('muted').style('font-size: 11px')
                ui.number(value=cfg.get(key), format=fmt, suffix=suffix,
                          on_change=lambda e, key=key: self.set(key, e.value)).props('dense outlined')

        with ui.grid(columns=2).classes('w-full gap-2'):
            num('B0', 'B0', '%.4f', 'T')
            with ui.column().classes('gap-0'):
                ui.label('Carrier freq.').classes('muted').style('font-size: 11px')
                self.carrier = ui.label(f'{self.s.carrier_MHz():.2f} MHz').classes('mono').style('padding: 6px 0')
            num('Reference freq.', 'ppm_ref', '%.3f', 'ppm')
            num('Spectral width', 'spectralwidth', '%.0f', 'Hz')
            num('Points', 'spectrum_length', '%.0f')
            num('TE', 'TE', '%.3g', 'ms')
            with ui.column().classes('gap-0'):
                ui.label('Vendor').classes('muted').style('font-size: 11px')
                ui.input(value=cfg.get('vendor', ''), on_change=lambda e: self.set('vendor', e.value)).props('dense outlined')
            with ui.column().classes('gap-0'):
                ui.label('Fit window').classes('muted').style('font-size: 11px')
                cr = cfg.get('cropRange', [0.2, 4.2])
                ui.input(value=f'{cr[0]}, {cr[1]}', on_change=self.set_crop).props('dense outlined suffix=ppm')
        if hdr:
            bits = [f"{k} {hdr[k]}" for k in ('B0', 'spectralwidth', 'Ns', 'TE', 'vendor', 'centerFreq') if k in hdr]
            ui.label('Basis header: ' + ' · '.join(map(str, bits))).classes('muted').style('font-size: 11px')

        # Reporting fields
        with ui.row().classes('w-full items-baseline justify-between'):
            ui.label('Sequence & reporting').classes('label-caps')
            ui.label('MRSsynMRS').style('font-size: 10px; font-weight: 600; color: var(--violet)')
        rep = cfg.setdefault('report', {})

        def field(key, label, ph):
            with ui.row().classes('w-full items-center justify-between no-wrap gap-2'):
                ui.label(label).style('font-size: 12px')
                ui.input(value=str(rep.get(key, '')), placeholder=ph,
                         on_change=lambda e, key=key: rep.__setitem__(key, e.value)) \
                    .props('dense outlined').style('width: 160px')
        for k, (label, ph) in REPORT_MAIN.items():
            field(k, label, ph)
        with ui.expansion('Basis set, RF pulses, gradients, sources…').classes('w-full').props('dense'):
            for k, (label, ph) in REPORT_MORE.items():
                field(k, label, ph)
        ui.label('Editing fields appear once editing can be simulated.').classes('muted').style('font-size: 11px')

        # Components
        comps = info.get('components') or []
        chosen = cfg.setdefault('metabolites', [])
        chosen_l = {m.lower() for m in chosen}
        with ui.row().classes('w-full items-baseline justify-between'):
            ui.label('Components').classes('label-caps')
            ui.label(f'{sum(c.lower() in chosen_l for c in comps)} / {len(comps)}').classes('mono muted')
        with ui.row().classes('w-full gap-1'):
            for c in comps:
                on = c.lower() in chosen_l
                cls = 'chip ' + ('chip-on' if on else 'chip-off') + (' chip-mm' if is_mm(c) else '')
                ui.label(c).classes(cls).on('click', lambda c=c: self.toggle_component(c))

        self.series_panel()

    # ------------------------------------------------------------------ center
    def center(self):
        with ui.column().classes('panel w-full gap-3'):
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('Parameters').classes('label-caps')
                self.copula_row()
            self.params_table()
            self.signal_model()
            ui.label('Artifacts & components').classes('label-caps q-mt-sm')
            self.artifacts()
            self.outputs()

    @ui.refreshable_method
    def copula_row(self):
        cop = self.s.cfg['sampling'].get('copula')
        with ui.row().classes('items-center gap-2'):
            ui.label('Copula').classes('muted')
            if cop:
                n = len(self.s.copula)
                ui.label(f"{Path(cop['distributions']).parent.name} · {n} labels") \
                    .classes('mono').style('padding: 3px 8px; border: 1px solid var(--border); border-radius: 6px') \
                    .tooltip(f"{cop['distributions']}\n{cop.get('corr_matrix')}")
            else:
                ui.label('none').classes('mono muted')
            ui.button('Choose…', on_click=self.choose_copula).props('outline dense')
            if cop:
                ui.button('None', on_click=self.clear_copula).props('flat dense')

    async def choose_copula(self):
        p = await FilePicker(REPO / 'dataset', suffixes={'.json'}, title='Distributions JSON (findParamDist)')
        if not p:
            return
        corr = str(Path(p).parent / 'correlation_matrix.mat')
        if not Path(corr).exists():
            c2 = await FilePicker(p, suffixes={'.mat'}, title='Labelled correlation matrix (.mat)')
            if not c2:
                return
            corr = c2
        self.s.cfg['sampling']['copula'] = {'distributions': rel(p), 'corr_matrix': rel(corr)}
        self.s.reload_copula()
        self.copula_row.refresh()
        self.params_table.refresh()
        self.signal_model.refresh()

    def clear_copula(self):
        self.s.cfg['sampling']['copula'] = None
        self.s.reload_copula()
        self.copula_row.refresh()
        self.params_table.refresh()
        self.signal_model.refresh()

    @ui.refreshable_method
    def signal_model(self):
        """Live view of the model these settings simulate (MRS-Sim paper notation, Eq. 1a–1c)."""
        m = sm.model(self.s.cfg)
        with ui.row().classes('w-full items-center justify-between q-mt-sm'):
            with ui.row().classes('items-baseline gap-3'):
                ui.label('Signal model').classes('label-caps')
                ui.label(f'from {m["source"]} · notation of LaMaster et al. 2025, Eq. 1') \
                    .classes('muted').style('font-size: 11px')
            with ui.row().classes('items-center gap-1'):
                ui.switch('Labels', value=self.sm_labels, on_change=self.set_sm_labels).props('dense') \
                    .mark('sm-labels').tooltip('The labels under the terms, as in the paper')
                ui.button('Copy LaTeX', icon='content_copy', on_click=self.copy_latex).props('flat dense no-caps size=sm') \
                    .mark('sm-copy')
                ui.button('Download .tex', icon='download', on_click=self.download_latex) \
                    .props('flat dense no-caps size=sm').mark('sm-download')
        def html_rows(eq, one_line):
            out = []
            for i, tex in enumerate(sm.latex(eq, self.sm_labels, one_line)):
                tag = f'({eq.tag})' if i == 0 else ''
                cont = ' style="padding-left: 3.6em"' if i else ''   # continuation lines start under the sum
                out.append(f'<div class="smod-row"><div class="smod-eq"{cont}>{sm.mathml(tex)}</div>'
                           f'<div class="smod-tag mono">{tag}</div></div>')
            return ''.join(out)

        rows = []
        for eq in m['equations']:
            if len(eq.lines) > 1:   # one line if it fits the panel, else the paper's two (chosen in the browser)
                rows.append(f'<div class="smod-fit"><div class="smod-one">{html_rows(eq, True)}</div>'
                            f'<div class="smod-two" style="display:none">{html_rows(eq, False)}</div></div>')
            else:
                rows.append(html_rows(eq, False))
        css = ('<style>.smod{border:1px solid var(--border);border-radius:9px;padding:6px 14px;overflow-x:auto}'
               '.smod-row{display:flex;align-items:center;gap:12px}.smod-eq{flex:1;min-width:0}'
               '.smod-eq{padding:4px 0}.smod-eq math{font-size:15px;math-style:normal}.smod-tag{color:var(--muted);font-size:11px}'
               '.smod munder>mo,.smod munder>mrow>mo{color:var(--muted)}</style>')
        ui.html(css + '<div class="smod">' + ''.join(rows) + '</div>', sanitize=False).classes('w-full') \
            .mark('signal-model')
        comps = m['components']
        with ui.expansion(f'Symbols · N = {len(comps)} components').classes('w-full').props('dense'):
            items = ''.join(f'<tr><td>{sm.mathml(x, block=False)}</td><td>{d}</td></tr>' for x, d in m['where'])
            ui.html('<table style="font-size:12px;border-spacing:10px 2px">' + items + '</table>', sanitize=False)
            ui.label('Components: ' + (', '.join(comps) or 'none selected')).classes('muted').style('font-size: 11px')
        for n in m['notes']:
            ui.label(n).classes('muted').style('font-size: 11px')

    def set_sm_labels(self, e):
        self.sm_labels = bool(e.value)
        self.signal_model.refresh()

    def latex_text(self) -> str:
        return sm.latex_document(sm.model(self.s.cfg), self.sm_labels)

    def copy_latex(self):
        ui.clipboard.write(self.latex_text())
        ui.notify('LaTeX of the signal model copied', type='positive')

    def download_latex(self):
        """Ask for a file name; '_signal_model.tex' is appended."""
        stem = (self.s.cfg.get('report') or {}).get('dataset_id') or Path(self.s.name).stem
        suffix = '_signal_model.tex'
        with ui.dialog() as dlg, ui.card().style('min-width: 380px'):
            ui.label('Download the signal model as LaTeX').classes('font-semibold')
            name = ui.input('File name', value=stem).props('dense outlined autofocus').classes('w-full') \
                .mark('sm-filename')
            ui.label().bind_text_from(name, 'value', lambda v: f'→ {_tex_name(v, suffix)}') \
                .classes('mono muted').style('font-size: 11px')

            def go():
                ui.download.content(self.latex_text(), _tex_name(name.value, suffix))
                dlg.close()
            name.on('keydown.enter', go)
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', on_click=dlg.close).props('flat dense')
                ui.button('Download', icon='download', on_click=go).props('dense').mark('sm-download-go')
        dlg.open()

    def _enabled(self, key):
        c = self.s.cfg
        return {'ph0': c.get('phi0'), 'ph1': c.get('phi1'), 'global_freqShift': c.get('fshift_g'),
                'freqShift': c.get('fshift_i'), 'lorentzLB': c.get('broadening', True),
                'gaussLB': c.get('broadening', True), 'gaussLB_MM': c.get('broadening', True),
                'SNR': c.get('noise', True)}.get(key, True)

    @ui.refreshable_method
    def params_table(self):
        mets = self.s.cfg.get('metabolites', [])
        groups = labels_for(mets)
        has_mm = any(is_mm(m) for m in mets)
        with ui.element('div').classes('w-full').style('overflow-x: auto; border: 1px solid var(--border); border-radius: 9px'):
            with ui.element('table').classes('ptable w-full').style('border-collapse: collapse; min-width: 640px'):
                with ui.element('tr'):
                    for h in ('Parameter', 'Source', 'Distribution & parameters', 'Unit'):
                        with ui.element('th').style('text-align: right' if h == 'Unit' else ''):
                            ui.label(h)
                for fam, title in (('ampl', 'Amplitudes'), ('lorentzLB', 'Lorentzian LB')):
                    self.group_row(fam, f'{title} ({len(groups[fam])})', groups[fam], mets)
                self.row('gaussLB', 'Gaussian LB, metabolites' if has_mm else 'Gaussian LB', 'gaussLB')
                if has_mm:
                    self.row('gaussLB_MM', 'Gaussian LB, MM / lipids', 'gaussLB_MM')
                self.group_row('freqShift', f'Line shifts ({len(groups["freqShift"])})', groups['freqShift'], mets)
                self.row('global_freqShift', 'Global shift', 'global_freqShift')
                self.row('ph0', 'Zero-order phase', 'ph0')
                self.row('ph1', 'First-order phase', 'ph1')
                self.row('SNR', f"SNR (re {self.s.cfg.get('snr_metab', 'Cr')})", 'SNR')
        ui.label('Copula = joint draw from the fitted distributions; Distribution = independent draw; '
                 'Default = range from the metabolite database / "parameters".').classes('muted').style('font-size: 11px')

    def group_row(self, fam, title, labels, mets):
        on = self._enabled(fam)
        srcs = {self.s.source(l) for l in labels}
        specs = {json.dumps(self.s.overrides.get(l), sort_keys=True) for l in labels}
        common = srcs.pop() if len(srcs) == 1 else None
        with ui.element('tr').classes('' if on else 'off'):
            with ui.element('td').style('white-space: nowrap; font-weight: 600'):
                with ui.row().classes('items-center gap-1 no-wrap'):
                    icon = 'expand_more' if self.expanded[fam] else 'chevron_right'
                    ui.button(icon=icon, on_click=lambda: self.toggle_group(fam)).props('flat dense round size=sm')
                    ui.label(title)
            with ui.element('td'):
                if not on:
                    ui.label('Fixed').classes('mono muted')
                else:
                    self.source_toggle(labels, common)
            with ui.element('td'):
                if not on:
                    ui.label('0 · component off').classes('mono muted')
                elif common in ('Distribution', 'Fixed') and len(specs) == 1:
                    self.spec_editor(labels)
                elif common is None:
                    counts = {}
                    for l in labels:
                        counts[self.s.source(l)] = counts.get(self.s.source(l), 0) + 1
                    ui.label(' · '.join(f'{v} {k.lower()}' for k, v in counts.items())).classes('mono muted')
                else:
                    ui.label('per component; expand to edit' if common == 'Distribution' else
                             ('best fit per component' if common == 'Copula' else 'database range')).classes('mono muted')
                n_db = sum(l in (self.s.cfg['sampling'].get('provenance') or {}) for l in labels)
                if on and n_db:
                    ui.label(f'{n_db} of {len(labels)} from the database').classes('mono') \
                        .style('font-size: 11px; color: var(--accent)')
            with ui.element('td').style('text-align: right'):
                ui.label(UNITS[fam]).classes('muted')
        if self.expanded[fam]:
            for m, l in zip(mets, labels):
                self.row(l, m, fam, child=True)

    def row(self, label, title, unit_key, child=False):
        fam = unit_key
        on = self._enabled(fam)
        src = self.s.source(label)
        with ui.element('tr').classes(('child ' if child else '') + ('' if on else 'off')):
            with ui.element('td').style(f'white-space: nowrap; padding-left: {40 if child else 12}px; font-weight: {400 if child else 500}'):
                ui.label(title)
            with ui.element('td'):
                if not on:
                    ui.label('Fixed').classes('mono muted')
                else:
                    self.source_toggle([label], src)
            with ui.element('td'):
                if not on:
                    ui.label('0 · component off').classes('mono muted')
                elif src in ('Distribution', 'Fixed'):
                    self.spec_editor([label])
                    p = (self.s.cfg['sampling'].get('provenance') or {}).get(label)
                    if p:
                        src = p.get('variant', '')
                        if src.startswith('Recommended') and p.get('cites'):
                            src += f" (from {p['cites']})"
                        ui.label(f"database · {p.get('note', '')} · {src}") \
                            .classes('mono').style('font-size: 11px; color: var(--accent); padding-top: 3px') \
                            .tooltip(f"{p.get('metabolite', '')}{' ' + p['group'] if p.get('group') else ''}")
                elif src == 'Copula':
                    name, kw = next(iter(self.s.copula[label].items()))
                    ui.label(name + '  ' + '  '.join(f'{k} {v:.3g}' for k, v in kw.items())).classes('mono muted')
                elif label == 'gaussLB_MM':
                    ui.label('same draw as metabolites').classes('mono muted')
                else:
                    ui.label('database range').classes('mono muted')
            with ui.element('td').style('text-align: right'):
                ui.label(UNITS.get(fam, '')).classes('muted')

    def source_toggle(self, labels, current):
        opts = ['Copula', 'Distribution', 'Fixed'] if all(l in self.s.copula for l in labels) \
            else ['Distribution', 'Fixed']
        ui.toggle(opts, value=current if current in opts else None,
                  on_change=lambda e: self.set_source(labels, e.value)) \
            .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')

    def set_source(self, labels, src):
        ov = self.s.overrides
        prov = self.s.cfg['sampling'].get('provenance') or {}
        for l in labels:
            prov.pop(l, None)   # no longer the database's values
            fitted = self.s.copula.get(l)
            if src == 'Copula' or src is None:
                ov.pop(l, None)
            elif src == 'Distribution':
                if not (l in ov and 'fixed' not in ov[l]):
                    ov[l] = copy.deepcopy(fitted) if fitted else _default_spec('uniform')
            elif src == 'Fixed':
                if not (l in ov and 'fixed' in ov[l]):
                    ov[l] = {'fixed': round(_median(fitted), 6) if fitted else 0.0}
        self.params_table.refresh()

    def spec_editor(self, labels):
        """Edit one spec; with several labels the same spec is written to all of them."""
        ov = self.s.overrides
        spec = ov[labels[0]]
        name = next(iter(spec))

        def write(fn):
            fn(spec)
            for l in labels[1:]:
                ov[l] = copy.deepcopy(spec)

        with ui.row().classes('items-center gap-x-2 gap-y-1'):
            if name == 'fixed':
                ui.number(value=spec['fixed'], format='%.4g',
                          on_change=lambda e: write(lambda sp: sp.__setitem__('fixed', e.value or 0.0))) \
                    .props('dense outlined').style('width: 96px')
                return
            opts = DISTS if name in DISTS else DISTS + [name]
            ui.select(opts, value=name, on_change=lambda e: self.change_dist(labels, e.value)) \
                .props('dense outlined options-dense').style('width: 130px')
            for lab, key, val in _spec_fields(spec):
                with ui.row().classes('items-center gap-1 no-wrap'):
                    ui.label(lab).classes('muted').style('font-size: 11px')
                    ui.number(value=round(float(val), 6), format='%.4g',
                              on_change=lambda e, key=key: e.value is not None and write(
                                  lambda sp, key=key, v=e.value: _spec_set(sp, key, float(v)))) \
                        .props('dense outlined').style('width: 84px')

    def change_dist(self, labels, name):
        for l in labels:
            (self.s.cfg['sampling'].get('provenance') or {}).pop(l, None)
        old = self.s.overrides[labels[0]]
        like = _median(old)
        new = _default_spec(name, like)
        if name == 'uniform':
            new = {'uniform': {'loc': like - abs(like) * 0.2, 'scale': max(abs(like) * 0.4, 1e-3)}}
        for l in labels:
            self.s.overrides[l] = copy.deepcopy(new)
        self.params_table.refresh()

    def toggle_group(self, fam):
        self.expanded[fam] = not self.expanded[fam]
        self.params_table.refresh()

    # ------------------------------------------------------------------ artifacts
    def _is_on(self, flag):
        c = self.s.cfg
        if flag == 'transients':
            return int(c.get('num_coils', 1) or 1) > 1
        return bool(c.get(flag, False))

    def toggle_artifact(self, flag):
        c = self.s.cfg
        if flag == 'transients':
            c['num_coils'] = 1 if self._is_on(flag) else 8
        else:
            c[flag] = not self._is_on(flag)
            if flag == 'baseline' and c[flag] and not c.get('baseline_cfg'):
                c['baseline_cfg'] = copy.deepcopy(TEMPLATE['baseline_cfg'])
            if flag == 'reswater' and c[flag] and not c.get('resWater_cfg'):
                c['resWater_cfg'] = copy.deepcopy(TEMPLATE['resWater_cfg'])
            if flag == 'zero_fill' and c[flag]:
                c['zero_fill'] = int(c.get('spectrum_length', 2048)) * 2
        self.artifacts.refresh()
        self.params_table.refresh()
        self.signal_model.refresh()

    @ui.refreshable_method
    def artifacts(self):
        c = self.s.cfg
        with ui.grid().classes('w-full gap-2').style('grid-template-columns: repeat(auto-fill, minmax(165px, 1fr))'):
            for name, flag, sub in ARTIFACTS:
                with ui.row().classes('art items-center gap-2 no-wrap' + (' art-on' if self._is_on(flag) else '')) \
                        .on('click', lambda flag=flag: self.toggle_artifact(flag)).mark(f'art-{flag}'):
                    ui.element('span').classes('dot')
                    with ui.column().classes('gap-0'):
                        ui.label(name).style('font-weight: 500')
                        ui.label(sub).classes('muted').style('font-size: 10px')

        def panel(title, key, body):
            with ui.column().classes('raised w-full gap-2').style('padding: 14px'):
                with ui.row().classes('w-full items-baseline justify-between'):
                    ui.label(title).classes('font-semibold')
                    ui.label(key).classes('mono muted')
                body()

        if self._is_on('baseline'):
            panel('Baseline', 'baseline_cfg', lambda: dict_editor(c['baseline_cfg']))
        if self._is_on('reswater'):
            panel('Residual water', 'resWater_cfg', lambda: dict_editor(c['resWater_cfg']))
        if self._is_on('transients'):
            def tr():
                with ui.row().classes('items-center gap-4'):
                    ui.number('Transients (coils or averages)', value=c.get('num_coils', 8), format='%.0f', min=2,
                              on_change=lambda e: (c.__setitem__('num_coils', int(e.value or 2)), self.signal_model.refresh())).props('dense outlined')
                    ui.select(['both', 'coil', 'combined'], value=c.get('snr_combo', 'both'), label='SNR applies to',
                              on_change=lambda e: c.__setitem__('snr_combo', e.value)).props('dense outlined').style('width: 160px')
                    for k, lab in (('coil_sens', 'Sensitivity'), ('coil_fshift', 'Frequency drift'), ('coil_phi0', 'Phase drift')):
                        ui.switch(lab, value=bool(c.get(k)), on_change=lambda e, k=k: (c.__setitem__(k, e.value), self.signal_model.refresh())).props('dense')
            panel('Transients', 'num_coils · coil_*', tr)
        if self._is_on('broadening'):
            panel('Line broadening', 'lineshape', lambda: ui.select(['voigt', 'lorentzian', 'gaussian'],
                  value=c.get('lineshape', 'voigt'), on_change=lambda e: (c.__setitem__('lineshape', e.value), self.signal_model.refresh()))
                  .props('dense outlined').style('width: 180px'))
        for flag, title, keys in (('eddy', 'Eddy currents', ('eddyCurrents_A', 'eddyCurrents_tc')),
                                  ('b0', 'B0 inhomogeneity', ('b0', 'b0_dir'))):
            if self._is_on(flag):
                params = c.setdefault('parameters', {})
                for k in keys:
                    params.setdefault(k, copy.deepcopy(TEMPLATE['parameters'].get(k, [0, 1])))
                sub = {k: params[k] for k in keys}
                panel(title, 'parameters: ' + ', '.join(keys),
                      lambda sub=sub, params=params: dict_editor(sub, on_change=lambda: params.update(sub)))
        if self._is_on('zero_fill'):
            panel('Zero filling', 'zero_fill', lambda: ui.number('Total points', value=c.get('zero_fill'), format='%.0f',
                  on_change=lambda e: (c.__setitem__('zero_fill', int(e.value or 0)), self.signal_model.refresh())).props('dense outlined'))

    @ui.refreshable_method
    def outputs(self):
        c = self.s.cfg
        ui.label('Outputs').classes('label-caps q-mt-sm')
        with ui.row().classes('items-center gap-6'):
            ui.switch('CRLBs', value=bool(c.get('crlb')), on_change=lambda e: (c.__setitem__('crlb', e.value),
                      c.setdefault('crlb_cfg', copy.deepcopy(TEMPLATE_CRLB)), self.outputs.refresh())).props('dense')
            ui.switch('Magnitude spectra', value=bool(c.get('magnitude')),
                      on_change=lambda e: c.__setitem__('magnitude', e.value)).props('dense')
            ui.switch('Metabolite-level SNRs', value=bool(c.get('metab_snr', True)),
                      on_change=lambda e: c.__setitem__('metab_snr', e.value)).props('dense') \
                .tooltip('Spectral and power SNR of every component, saved in the .mat ("SNR") and as '
                         'dataset_spectra_<n>_SNR.csv')
        if c.get('crlb'):
            with ui.column().classes('raised w-full gap-2').style('padding: 14px'):
                with ui.row().classes('w-full items-baseline justify-between'):
                    ui.label('Cramér-Rao lower bounds').classes('font-semibold')
                    ui.label('crlb_cfg').classes('mono muted')
                dict_editor(c.setdefault('crlb_cfg', copy.deepcopy(TEMPLATE_CRLB)))

    # ------------------------------------------------------------------ right
    def right(self):
        with ui.column().classes('panel w-full gap-3'):
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('Preview · 4 draws').classes('label-caps')
                self.preview_btn = ui.button('Simulate preview', icon='refresh', on_click=self.make_preview).props('outline dense')
            self.plot = ui.plotly(self.figure()).classes('w-full').style('height: 300px')
            self.preview_stats = ui.column().classes('w-full gap-0')
            ui.label('The preview uses this config with 4 spectra; nothing is written to disk.') \
                .classes('muted').style('font-size: 11px')

    def figure(self):
        # an explicit, reversed ppm range: with no data yet plotly would ignore autorange='reversed' and show 0 … 6
        lo, hi = (self.preview_data or {}).get('cropRange') or self.s.cfg.get('cropRange') or [0.2, 4.2]
        lay = theme.plot_layout(self.s.dark, self.s.accent,
                                xaxis=dict(range=[hi, lo], autorange=False, title='ppm'), height=300)
        c = theme.colors(self.s.dark, self.s.accent)
        data = []
        d = self.preview_data
        if d is not None:
            ppm = d['ppm']
            lo, hi = d['cropRange']
            m = (ppm >= lo) & (ppm <= hi)
            for i in range(d['spectra'].shape[0]):
                data.append(dict(x=ppm[m].tolist(), y=_real(d['spectra'][i, 0])[m].tolist(), mode='lines',
                                 line=dict(color=c['accent'], width=1.4 if i == 0 else 1),
                                 opacity=1.0 if i == 0 else 0.45, name=f'draw {i + 1}'))
            data.append(dict(x=ppm[m].tolist(), y=_real(d['fit'][0, 1])[m].tolist(), mode='lines',
                             line=dict(color=c['violet'], width=1.6), name='noise-free'))
            if d.get('baseline') is not None and np.size(d['baseline']):
                data.append(dict(x=ppm[m].tolist(), y=d['baseline'][0, 0, 0, m].tolist(), mode='lines',
                                 line=dict(color=c['amber'], width=1.4, dash='dash'), name='baseline'))
        return {'data': data, 'layout': lay, 'config': {'displaylogo': False, 'responsive': True}}

    async def make_preview(self):
        self.preview_btn.props('loading')
        self.status('simulating preview…')
        t0 = time.time()
        try:
            self.preview_data = await run.cpu_bound(engine.preview, copy.deepcopy(self.s.cfg), 4)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Preview failed: {type(e).__name__}: {e}', type='negative', multi_line=True)
            self.status('preview failed')
            return
        finally:
            self.preview_btn.props(remove='loading')
        self.plot.update_figure(self.figure())
        self.preview_stats.clear()
        with self.preview_stats:
            snr = ' · '.join(f'{v:.1f}' for v in self.preview_data['snr'])
            for k, v in ((f"SNR ({self.s.cfg.get('snr_metab', 'Cr')}), draws 1–4", snr),
                         ('Labels from copula', f"{sum(self.s.source(l) == 'Copula' for l in self.s.copula)} / {len(self.s.copula)}"),
                         ('Preview time', f'{time.time() - t0:.1f} s')):
                with ui.row().classes('w-full justify-between').style('padding: 6px 0; border-top: 1px solid var(--border)'):
                    ui.label(k).classes('muted')
                    ui.label(v).classes('mono')
        self.status('preview ready')

    def restyle(self):
        self.plot.update_figure(self.figure())

    # ------------------------------------------------------------------ setters
    def set(self, key, value):
        if value is None:
            return
        if key in ('spectrum_length', 'spectralwidth'):
            value = int(value)
        self.s.cfg[key] = value
        if key == 'B0':
            self.carrier.text = f'{self.s.carrier_MHz():.2f} MHz'

    def set_crop(self, e):
        try:
            lo, hi = [float(x) for x in str(e.value).replace(' ', '').split(',')]
            self.s.cfg['cropRange'] = [lo, hi]
        except ValueError:
            pass

    # ------------------------------------------------------------------ spectral series
    def series_panel(self):
        c = self.s.cfg
        ser = c.setdefault('series', {'members': [], 'same_baseline': True})
        ser.setdefault('members', [])
        with ui.column().classes('w-full gap-2').style('border: 1px dashed var(--border); border-radius: 9px; padding: 12px') as box:
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('Spectral series').classes('font-semibold')
                ui.label('Beta').classes('badge-planned')
            ui.label('This config is the series reference. Every sampled draw is simulated again with each basis '
                     'set below (multi-TE, flip angle, …): concentrations, line widths, shifts, phases and SNR are '
                     'shared.').classes('muted').style('font-size: 12px')
            ref_te = c.get('TE')
            ui.label(f"reference · {Path(c.get('PM_basis_set') or '').name} · TE {ref_te} ms").classes('mono') \
                .style('font-size: 11px')
            chosen = {m.lower() for m in c.get('metabolites', [])}
            for i, m in enumerate(ser['members']):
                info = basis_info(m['PM_basis_set'])
                comps = {x.lower() for x in info.get('components', [])}
                missing = sorted(chosen - comps)
                te = info.get('header', {}).get('TE')
                with ui.column().classes('w-full gap-0 raised').style('padding: 6px 8px'):
                    with ui.row().classes('w-full items-center no-wrap gap-2'):
                        ui.input(value=m.get('label', ''), on_change=lambda e, m=m: m.__setitem__('label', e.value)) \
                            .props('dense borderless').classes('mono').style('width: 72px; font-weight: 600')
                        opts = list_basis_sets()
                        if m['PM_basis_set'] not in opts:
                            opts.append(m['PM_basis_set'])
                        ui.select(opts, value=m['PM_basis_set'], with_input=True,
                                  on_change=lambda e, m=m: self.set_member_basis(m, e.value)) \
                            .props('dense borderless options-dense').classes('mono').style('flex: 1; min-width: 0; font-size: 11px')
                        ui.button(icon='close', on_click=lambda i=i: self.remove_member(i)).props('flat dense round size=sm')
                    detail = f'TE {te} ms' if te is not None else 'TE unknown'
                    if missing:
                        ui.label(f'{detail} · missing {", ".join(missing[:6])}' + (' …' if len(missing) > 6 else '')) \
                            .style('font-size: 11px; color: var(--amber)')
                    else:
                        ui.label(f'{detail} · all {len(chosen)} components present').classes('muted').style('font-size: 11px')
            ui.switch('Same baseline, residual water and noise draws across the series',
                      value=bool(ser.get('same_baseline', True)),
                      on_change=lambda e: ser.__setitem__('same_baseline', e.value)).props('dense')
            ui.button('+ Add basis set to series', on_click=self.add_member).props('outline dense') \
                .style('border-style: dashed')
            ui.label('…or drop a basis set (.mat) here. Output: <dataset>/series/<label>/ and series.json.') \
                .classes('muted').style('font-size: 11px')
        drop_target(box, 'basis', self.members_dropped)

    def _new_member(self, relpath):
        ser = self.s.cfg['series']
        te = basis_info(relpath).get('header', {}).get('TE')
        label = f'TE{te:g}' if isinstance(te, (int, float)) else f'member{len(ser["members"]) + 1}'
        taken = {m.get('label') for m in ser['members']}
        base, k = label, 2
        while label in taken:
            label, k = f'{base}_{k}', k + 1
        ser['members'].append({'label': label, 'PM_basis_set': relpath})

    def add_member(self):
        opts = [b for b in list_basis_sets() if b != self.s.cfg.get('PM_basis_set')]
        self._new_member(opts[0] if opts else self.s.cfg.get('PM_basis_set'))
        self.refresh()

    def members_dropped(self, paths):
        for p in paths:
            basis_info.cache_clear()
            self._new_member(Path(p).relative_to(BASIS_DIR).as_posix())
        self.refresh()

    def set_member_basis(self, m, relpath):
        if relpath:
            m['PM_basis_set'] = relpath
            self.refresh()

    def remove_member(self, i):
        self.s.cfg['series']['members'].pop(i)
        self.refresh()

    def basis_dropped(self, paths):
        if not paths:
            return
        relpath = Path(paths[-1]).relative_to(BASIS_DIR).as_posix()
        basis_info.cache_clear()
        self.set_basis(relpath)
        ui.notify(f'Basis set {Path(relpath).name} added to src/basis_sets/uploaded', type='positive')

    def set_basis(self, relpath):
        c = self.s.cfg
        c['PM_basis_set'] = relpath
        info = basis_info(relpath)
        h = info.get('header', {})
        for src, dst in (('B0', 'B0'), ('spectralwidth', 'spectralwidth'), ('TE', 'TE'), ('vendor', 'vendor')):
            if src in h:
                c[dst] = h[src]
        if 'Ns' in h:
            c['basis_fcn_length'] = int(h['Ns'])
        comps = info.get('components') or []
        keep = [m for m in c.get('metabolites', []) if m.lower() in {x.lower() for x in comps}]
        c['metabolites'] = keep or comps
        self.refresh()

    def toggle_component(self, name):
        mets = self.s.cfg.setdefault('metabolites', [])
        low = [m.lower() for m in mets]
        if name.lower() in low:
            mets.pop(low.index(name.lower()))
        else:
            order = [x.lower() for x in self.s.basis().get('components', [])]
            mets.append(name)
            mets.sort(key=lambda m: order.index(m.lower()) if m.lower() in order else 999)
        self.left_body.refresh()
        self.params_table.refresh()
        self.signal_model.refresh()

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
from .. import ties as tie_mod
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

# per-transient artifacts (artifact list, after Transients; usable once it is on): config flag, label; their
# ranges (config['parameters'][flag]) are set in the Transients panel
COIL_OPTIONS = [('coil_sens', 'Sensitivity'), ('coil_fshift', 'Frequency drift'), ('coil_phi0', 'Zero-order phase drift'),
                ('coil_phi1', 'First-order phase drift')]
SNR_COMBO = {'combined': 'Coil-combined spectrum', 'transient': 'Each transient'}

APODIZE_DEFAULT = 1.0   # Hz of line broadening

# name, flag in config, short description
ARTIFACTS = [
    ('Noise', 'noise', 'complex Gaussian'),
    ('Spectral baseline', 'baseline', 'baseline_cfg'),
    ('Residual water', 'reswater', 'resWater_cfg'),
    ('Line broadening', 'broadening', 'Voigt'),
    ('Zero-order phase', 'phi0', 'φ0'),
    ('First-order phase', 'phi1', 'φ1'),
    ('Global shift', 'fshift_g', 'all lines'),
    ('Line-level shifts', 'fshift_i', 'per line'),
    ('Eddy currents', 'eddy', 'FID-A model (A, tc)'),
    ('B0 inhomogeneity', 'b0', 'voxel field map'),
    ('Transients', 'transients', 'coils · averages'),
    ('Coil sensitivity', 'coil_sens', 'per transient'),
    ('Frequency drift', 'coil_fshift', 'per transient'),
    ('Zero-order phase drift', 'coil_phi0', 'per transient'),
    ('First-order phase drift', 'coil_phi1', 'per transient'),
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


def _spec_extent(spec):
    """Largest |value| a spec is likely to give (fixed value, uniform bounds, else loc + 2 scale)."""
    name, kw = next(iter(spec.items()))
    if name == 'fixed':
        return abs(float(kw))
    if name == 'uniform':
        lo = float(kw.get('loc', 0.0))
        return max(abs(lo), abs(lo + float(kw.get('scale', 1.0))))
    if 'loc' in kw or 'scale' in kw:
        return abs(float(kw.get('loc', 0.0))) + 2 * abs(float(kw.get('scale', 0.0)))
    return abs(_median(spec))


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
        self.sm_compact = False  # Eq. 1a-1c nested into one equation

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
        self.report_body.refresh()
        self.params_table.refresh()
        self.refresh_sm()
        self.artifacts.refresh()
        self.ties_block.refresh()
        self.artifact_settings.refresh()
        self.nuisance_params.refresh()
        self.outputs.refresh()
        self.copula_row.refresh()
        self.refresh_sm()

    # ------------------------------------------------------------------ left
    def left(self):
        with ui.column().classes('panel w-full gap-4'):
            self.left_body()
        with ui.column().classes('panel w-full gap-3'):
            self.report_body()

    @ui.refreshable_method
    def report_body(self):
        """MRSsynMRS reporting fields (a block of their own, below the basis set and components)."""
        cfg = self.s.cfg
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


    # ------------------------------------------------------------------ center
    def center(self):
        with ui.column().classes('panel w-full gap-3'):
            # what is simulated first (model, then the switches that shape it), then the parameter values
            self.signal_model()
            ui.label('Artifacts & components').classes('label-caps q-mt-sm')
            self.artifacts()
            with ui.row().classes('w-full items-center justify-between q-mt-sm'):
                ui.label('Parameters').classes('label-caps')
                self.copula_row()
            self.params_table()
            self.ties_block()
            self.artifact_settings()
            self.nuisance_params()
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
        self.refresh_sm()

    def clear_copula(self):
        self.s.cfg['sampling']['copula'] = None
        self.s.reload_copula()
        self.copula_row.refresh()
        self.params_table.refresh()
        self.refresh_sm()

    def signal_model(self):
        """Live view of the model these settings simulate (MRS-Sim paper notation, Eq. 1a–1c). Built once;
        refresh_sm() replaces its contents in place, so the page does not jump when a setting changes."""
        with ui.row().classes('w-full items-center justify-between q-mt-sm'):
            with ui.row().classes('items-baseline gap-3'):
                ui.label('Signal model').classes('label-caps')
                self._sm_source = ui.label().classes('muted').style('font-size: 11px')
            with ui.row().classes('items-center gap-1'):
                ui.switch('Compact', value=self.sm_compact, on_change=self.set_sm_compact).props('dense') \
                    .mark('sm-compact').style('margin-right: 6px') \
                    .tooltip('One equation: 1a-1c nested into each other')   # margin: spaced like Copy LaTeX and its icon
                ui.switch('Labels', value=self.sm_labels, on_change=self.set_sm_labels).props('dense') \
                    .mark('sm-labels').style('margin-right: 3px') \
                    .tooltip('The labels under the terms, as in the paper')   # (the button adds its own padding)
                ui.button('Copy LaTeX', icon='content_copy', on_click=self.copy_latex).props('flat dense no-caps size=sm') \
                    .mark('sm-copy')
                ui.button('Download .tex', icon='download', on_click=self.download_latex) \
                    .props('flat dense no-caps size=sm').mark('sm-download')
        self._sm_html = ui.html('', sanitize=False).classes('w-full').mark('signal-model')
        with ui.expansion('Symbols').classes('w-full').props('dense') as self._sm_exp:
            self._sm_syms = ui.html('', sanitize=False)
            self._sm_comps = ui.label().classes('muted').style('font-size: 11px')
        self._sm_notes = ui.column().classes('w-full gap-0')
        self.refresh_sm()

    def refresh_sm(self):
        if not hasattr(self, '_sm_html'):   # not built yet
            return
        m = sm.model(self.s.cfg)
        self._sm_source.text = f'from {m["source"]} · notation of LaMaster et al. 2025, Eq. 1'

        def html_rows(eq, one_line):
            out = []
            for i, tex in enumerate(sm.latex(eq, self.sm_labels, one_line)):
                tag = f'({eq.tag})' if i == 0 else ''
                cont = ' style="padding-left: 3.6em"' if i else ''   # continuation lines start under the sum
                out.append(f'<div class="smod-row"><div class="smod-eq"{cont}>{sm.mathml(tex)}</div>'
                           f'<div class="smod-tag mono">{tag}</div></div>')
            return ''.join(out)

        rows = []
        for eq in ([sm.compact(m, self.sm_labels)] if self.sm_compact else m['equations']):
            if len(eq.lines) > 1:   # one line if it fits the panel, else the paper's two (chosen in the browser)
                rows.append(f'<div class="smod-fit"><div class="smod-one">{html_rows(eq, True)}</div>'
                            f'<div class="smod-two" style="display:none">{html_rows(eq, False)}</div></div>')
            else:
                rows.append(html_rows(eq, False))
        css = ('<style>.smod{border:1px solid var(--border);border-radius:9px;padding:6px 14px;overflow-x:auto}'
               '.smod-row{display:flex;align-items:center;gap:12px}.smod-eq{flex:1;min-width:0}'
               '.smod-eq{padding:4px 0}.smod-eq math{font-size:15px;math-style:normal}.smod-tag{color:var(--muted);font-size:11px}'
               '.smod munder>mo,.smod munder>mrow>mo{color:var(--muted)}'
               '.smod-syms td:first-child{white-space:nowrap;padding-right:18px;vertical-align:top}</style>')
        self._sm_html.content = css + '<div class="smod">' + ''.join(rows) + '</div>'
        comps = m['components']
        self._sm_exp.text = f'Symbols · N = {len(comps)} components'
        items = ''.join(f'<tr><td>{sm.mathml(x, block=False)}</td><td>{d}</td></tr>' for x, d in m['where'])
        self._sm_syms.content = ('<table class="smod-syms" style="font-size:12px;border-spacing:0 3px">'
                                 + items + '</table>')
        self._sm_comps.text = 'Components: ' + (', '.join(comps) or 'none selected')
        self._sm_notes.clear()
        with self._sm_notes:
            for n in m['notes']:
                ui.label(n).classes('muted').style('font-size: 11px')

    def set_sm_compact(self, e):
        self.sm_compact = bool(e.value)
        self.refresh_sm()

    def set_sm_labels(self, e):
        self.sm_labels = bool(e.value)
        self.refresh_sm()

    def latex_text(self) -> str:
        return sm.latex_document(sm.model(self.s.cfg), self.sm_labels, one_equation=self.sm_compact)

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
                self.row('SNR', 'SNR', 'SNR')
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
                n_tied = sum(bool(self.tied_by(l)) for l in labels)
                if on and n_tied:
                    ui.label(f'{n_tied} of {len(labels)} set by ties (Combined metabolites)').classes('mono') \
                        .style('font-size: 11px; color: var(--accent)')
            with ui.element('td').style('text-align: right'):
                self.unit_cell(fam, labels if on else [])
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
                if label == 'SNR':
                    self.snr_reference(src)
            with ui.element('td'):
                if not on:
                    ui.label('Fixed').classes('mono muted')
                else:
                    self.source_toggle([label], src)
            with ui.element('td'):
                if not on:
                    ui.label('0 · component off').classes('mono muted')
                elif self.tied_by(label):
                    ui.label(f'set by the tie {self.tied_by(label)} (Combined metabolites)').classes('mono') \
                        .style('font-size: 11px; color: var(--accent)')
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
                    name, kw = next(iter(self.s.copula_spec(label).items()))
                    ui.label(name + '  ' + '  '.join(f'{k} {v:.3g}' for k, v in kw.items())).classes('mono muted')
                elif label == 'gaussLB_MM':
                    ui.label('same draw as metabolites').classes('mono muted')
                else:
                    ui.label('database range').classes('mono muted')
            with ui.element('td').style('text-align: right'):
                if child and fam in engine.FSHIFT_FAMILIES:
                    ui.label(self.fshift_unit(fam)).classes('muted')
                else:
                    self.unit_cell(fam, [label] if on else [])

    def snr_reference(self, src):
        """What the SNR is measured on: metabolite(s) or the whole spectrum, real part or magnitude. A
        copula's SNR keeps the definition it was measured with."""
        c = self.s.cfg
        if src == 'Copula':
            label = engine.copula_snr_label(c)
            met = engine.copula_snr_metab(c)
            ui.label(f're {met or label} · real (as fitted)').classes('mono muted').style('font-size: 11px') \
                .tooltip(f'The copula samples {label}; the simulation measures the SNR the same way: the peak of '
                         'the real spectrum of that metabolite over the noise SD.')
            return
        mets = list(c.get('metabolites') or [])
        cur = [m for m in str(c.get('snr_metab') or c.get('wrt_metab') or 'Cr').split(',') if m]
        whole = any(m.lower() in ('all', 'spectrum') for m in cur)
        opts = {'all': 'Whole spectrum', **{m: m for m in mets}}
        value = ['all'] if whole else [m for m in cur if m in mets]
        with ui.row().classes('items-center gap-1 no-wrap q-mt-xs').style('font-weight: 400'):
            ui.label('re').classes('muted').style('font-size: 11px')
            ui.select(opts, value=value, multiple=True, on_change=lambda e: self.set_snr_metab(e.value)) \
                .props('dense outlined options-dense').style('width: 120px').mark('snr-metab') \
                .tooltip('Signal: the peak of the summed spectrum of these components (or of every component)')
            ui.toggle({'real': 'Real', 'magnitude': 'Mag.'}, value=c.get('snr_part', 'real'),
                      on_change=lambda e: c.__setitem__('snr_part', e.value)) \
                .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle').mark('snr-part')

    def set_snr_metab(self, value):
        value = list(value or [])
        if 'all' in value:   # the whole spectrum replaces any metabolites, and vice versa
            value = ['all'] if value[-1] == 'all' else [v for v in value if v != 'all']
        if value:
            self.s.cfg['snr_metab'] = ','.join(value)
        self.params_table.refresh()

    def tied_by(self, label):
        """Name of the tie that overwrites this amplitude, line width or shift, if any."""
        sampling = self.s.cfg['sampling']
        for t in engine.copula_ties(sampling.get('copula')) + (sampling.get('ties') or []):
            members = t.get('members') or []
            if len(members) < 2:
                continue
            followers = members[1:]
            if label in {f'{m}_ampl' for m in (members if tie_mod.mode_of(t) == 'split' else followers)}:
                return t.get('name')
            for fam in ('lorentzLB', 'freqShift'):
                if t.get(f'tie_{fam}') and label in {f'{m}_{fam}' for m in followers}:
                    return t.get('name')
        return None

    def unit_cell(self, fam, labels):
        """The unit; line and global shifts get a Hz / ppm choice for their distributions and fixed values
        (copula draws are always Hz)."""
        if fam not in engine.FSHIFT_FAMILIES:
            ui.label(UNITS.get(fam, '')).classes('muted')
            return
        unit = self.fshift_unit(fam)
        with ui.column().classes('items-end gap-0'):
            ui.toggle(['Hz', 'ppm'], value=unit, on_change=lambda e: self.set_fshift_unit(fam, e.value)) \
                .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle').mark(f'unit-{fam}') \
                .tooltip('Unit of the distribution and fixed values. Copula draws are always in Hz.')
            ov = self.s.overrides
            ext = [_spec_extent(ov[l]) for l in labels if l in ov]
            if ext:
                self.unit_hint(unit, max(ext))

    def source_toggle(self, labels, current):
        opts = ['Copula', 'Distribution', 'Fixed'] if all(self.s.copula_spec(l) for l in labels) \
            else ['Distribution', 'Fixed']
        ui.toggle(opts, value=current if current in opts else None,
                  on_change=lambda e: self.set_source(labels, e.value)) \
            .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')

    def set_source(self, labels, src):
        ov = self.s.overrides
        prov = self.s.cfg['sampling'].get('provenance') or {}
        for l in labels:
            prov.pop(l, None)   # no longer the database's values
            fitted = self.s.copula_spec(l)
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
        if flag in dict(COIL_OPTIONS) and not self._is_on('transients'):
            return False
        return bool(c.get(flag, False))

    def toggle_artifact(self, flag):
        c = self.s.cfg
        if flag in dict(COIL_OPTIONS):   # its range in the Transients panel shows / hides by binding
            if self._is_on('transients'):
                c[flag] = not c.get(flag, False)
                self.artifacts.refresh()
                self.refresh_sm()
            return
        if flag == 'transients':
            c['num_coils'] = 1 if self._is_on(flag) else 8
        else:
            c[flag] = not self._is_on(flag)
            if flag == 'baseline' and c[flag] and not c.get('baseline_cfg'):
                c['baseline_cfg'] = copy.deepcopy(TEMPLATE['baseline_cfg'])
            if flag == 'reswater' and c[flag] and not c.get('resWater_cfg'):
                c['resWater_cfg'] = copy.deepcopy(TEMPLATE['resWater_cfg'])
            if flag == 'apodize' and c[flag]:
                c['apodize'] = APODIZE_DEFAULT
            if flag == 'zero_fill' and c[flag]:
                c['zero_fill'] = int(c.get('spectrum_length', 2048)) * 2
        self.artifacts.refresh()
        self.params_table.refresh()
        self.artifact_settings.refresh()
        self.nuisance_params.refresh()
        self.refresh_sm()

    @ui.refreshable_method
    def artifacts(self):
        c = self.s.cfg
        with ui.grid().classes('w-full gap-2').style('grid-template-columns: repeat(auto-fill, minmax(165px, 1fr))'):
            for name, flag, sub in ARTIFACTS:
                off = flag in dict(COIL_OPTIONS) and not self._is_on('transients')   # greyed out until Transients
                with ui.row().classes('art items-center gap-2 no-wrap' + (' art-on' if self._is_on(flag) else '')
                                      + (' art-disabled' if off else '')) \
                        .on('click', lambda flag=flag: self.toggle_artifact(flag)).mark(f'art-{flag}'):
                    ui.element('span').classes('dot')
                    with ui.column().classes('gap-0'):
                        ui.label(name).style('font-weight: 500')
                        ui.label(sub).classes('muted').style('font-size: 10px')

    @ui.refreshable_method
    def artifact_settings(self):
        """Settings of the switched-on artifacts, in the order they are applied (Parameters section, below
        the table; the spectral baseline and residual water follow)."""
        c = self.s.cfg
        panel, captioned = self._panel, self._captioned
        if self._is_on('broadening'):
            def lb():
                with captioned('Line shape'):
                    ui.select(['voigt', 'lorentzian', 'gaussian'], value=c.get('lineshape', 'voigt'),
                              on_change=lambda e: (c.__setitem__('lineshape', e.value), self.refresh_sm())) \
                        .props('dense outlined').style('width: 180px')
            panel('Line broadening', 'lineshape', lb)
        params = c.setdefault('parameters', {})
        for flag, title, keys, labels, units in (
                ('eddy', 'Eddy currents', ('eddyCurrents_A', 'eddyCurrents_tc'),
                 {'eddyCurrents_A': 'Amplitude (A)', 'eddyCurrents_tc': 'Time constant (tc)'},
                 {'eddyCurrents_A': 'Hz', 'eddyCurrents_tc': 's'}),
                ('b0', 'B0 inhomogeneity', ('b0', 'b0_dir'), None, None)):
            if self._is_on(flag):
                for k in keys:
                    params.setdefault(k, copy.deepcopy(TEMPLATE['parameters'].get(k, [0, 1])))
                sub = {k: params[k] for k in keys}
                shown = 'A, tc' if flag == 'eddy' else ', '.join(keys)
                panel(title, 'parameters: ' + shown,
                      lambda sub=sub, labels=labels, units=units: dict_editor(
                          sub, on_change=lambda sub=sub: params.update(sub), labels=labels, units=units))
        if self._is_on('transients'):
            panel('Transients', 'num_coils · coil_*', self.transients_body)
        if self._is_on('apodize'):
            def apod():
                with captioned('Line broadening'):
                    ui.number(value=self._apod_rate(), format='%.4g', min=0, suffix='Hz',
                              on_change=lambda e: e.value is not None and c.__setitem__('apodize', float(e.value))) \
                        .props('dense outlined').style('width: 180px').mark('apodize-rate')
                ui.label('Multiplies the FID by exp(−π · LB · t): a Lorentzian of LB Hz (FWHM), as in FID-A '
                         'and Osprey.').classes('muted').style('font-size: 11px')
            panel('Apodization', 'apodize', apod)
        if self._is_on('zero_fill'):
            def zf():
                with captioned('Total points'):
                    ui.number(value=c.get('zero_fill'), format='%.0f',
                              on_change=lambda e: (c.__setitem__('zero_fill', int(e.value or 0)), self.refresh_sm())) \
                        .props('dense outlined').style('width: 180px')
            panel('Zero filling', 'zero_fill', zf)

    def transients_body(self):
        c = self.s.cfg
        params = c.setdefault('parameters', {})
        captioned = self._captioned
        with ui.row().classes('items-end gap-4'):
            with captioned('Transients (coils or averages)'):
                ui.number(value=c.get('num_coils', 8), format='%.0f', min=2,
                          on_change=lambda e: (c.__setitem__('num_coils', int(e.value or 2)), self.refresh_sm())) \
                    .props('dense outlined').style('width: 180px')
            with captioned('SNR is defined for'):
                cur = 'transient' if c.get('snr_combo') == 'transient' else 'combined'
                ui.select(SNR_COMBO, value=cur, on_change=lambda e: c.__setitem__('snr_combo', e.value)) \
                    .props('dense outlined').style('width: 240px').mark('snr-combo') \
                    .tooltip('Coil-combined: the SNR parameter is the SNR after combining the transients; each one '
                             'gets SNR/√N. Each transient: the SNR parameter is per transient and the combined SNR '
                             'is about √N higher.')
        # (the per-transient artifacts are switched on in the artifact list)
        # sampling ranges ([low, high]) of every option, shown while its switch is on (no re-render: the
        # page keeps its scroll position)
        units = {'coil_fshift': self.fshift_unit('coil_fshift'), 'coil_phi0': '°', 'coil_phi1': '°/ppm'}
        with ui.row().classes('w-full items-end gap-2'):
            for k, _ in COIL_OPTIONS:
                params.setdefault(k, copy.deepcopy(TEMPLATE['parameters'].get(k, engine.COIL_PHI1_DEFAULT
                                                                               if k == 'coil_phi1' else [0, 1])))
                with ui.column().classes('gap-1').style('width: 150px').bind_visibility_from(c, k, backward=bool):
                    ui.label(k).classes('mono muted').style('font-size: 11px')
                    inp = ui.input(value=', '.join(str(v) for v in params[k]),
                                   on_change=lambda e, k=k: self.set_coil_range(k, e.value)) \
                        .props('dense outlined').classes('w-full').mark(f'range-{k}')
                    if k in units:
                        inp.props(f'suffix="{units[k]}"')
                    if k == 'coil_fshift':
                        self._coil_fshift_input = inp
        with ui.row().classes('items-end gap-4').bind_visibility_from(c, 'coil_fshift', backward=bool):
            with captioned('Frequency drift unit'):
                ui.toggle(['Hz', 'ppm'], value=units['coil_fshift'],
                          on_change=lambda e: self.set_fshift_unit('coil_fshift', e.value)) \
                    .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle').mark('unit-coil_fshift')
            self.coil_hint()

    def set_coil_range(self, key, text):
        try:
            lo, hi = [float(x) for x in str(text).replace(' ', '').split(',')]
        except ValueError:
            return
        self.s.cfg.setdefault('parameters', {})[key] = [lo, hi]
        if key == 'coil_fshift':
            self.coil_hint.refresh()

    def _coil_unit_inputs(self):
        el = getattr(self, '_coil_fshift_input', None)
        return [el] if el is not None else []

    @ui.refreshable_method
    def coil_hint(self):
        rng = (self.s.cfg.get('parameters') or {}).get('coil_fshift')
        if rng is not None:
            self.unit_hint(self.fshift_unit('coil_fshift'), max(abs(float(v)) for v in rng))

    # ------------------------------------------------------------------ frequency-shift units
    def fshift_unit(self, fam):
        return engine.fshift_unit(self.s.cfg, fam, (self.s.cfg.get('parameters') or {}).get(
            engine.FSHIFT_FAMILIES[fam][0]) if fam == 'coil_fshift' else None)

    def set_fshift_unit(self, fam, unit):
        self.s.cfg.setdefault('fshift_units', {})[fam] = unit
        if fam == 'coil_fshift':
            for el in self._coil_unit_inputs():
                el.props(f'suffix="{unit}"')
            self.coil_hint.refresh()
        else:
            self.params_table.refresh()

    @staticmethod
    def unit_hint(unit, extent):
        """Line and drift shifts are rarely above 0.1 ppm: flag values that look like the other unit."""
        if unit == 'ppm' and extent > engine.FSHIFT_PPM_MAX:
            msg = f'values above {engine.FSHIFT_PPM_MAX:g} ppm are unusual: are these Hz?'
        elif unit == 'Hz' and 0 < extent <= engine.FSHIFT_PPM_MAX:
            msg = f'values of {engine.FSHIFT_PPM_MAX:g} Hz or less are tiny: are these ppm?'
        else:
            return
        ui.label(msg).style('font-size: 11px; color: var(--amber)')

    def _apod_rate(self):
        """The apodization line broadening (Hz); a bare True (older configs) behaves as 1 Hz."""
        v = self.s.cfg.get('apodize')
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 1.0

    @staticmethod
    def _captioned(caption):
        """A caption above an entry box (Quasar's floating labels sit on top of the value in dense boxes)."""
        col = ui.column().classes('gap-1')   # the same spacing as dict_editor's captions
        with col:
            ui.label(caption).classes('muted').style('font-size: 11px')
        return col

    @staticmethod
    def _panel(title, key, body):
        with ui.column().classes('raised w-full gap-2').style('padding: 14px'):
            with ui.row().classes('w-full items-baseline justify-between'):
                ui.label(title).classes('font-semibold')
                ui.label(key).classes('mono muted')
            body()

    # ------------------------------------------------------------------ metabolite ties
    @ui.refreshable_method
    def ties_block(self, fit_mets=None):
        """Combined metabolites: Glx = Glu + Gln, NAA + NAAG, ... sampled together (see src/ties.py).
        fit_mets (a function giving the metabolites of the fit results): the Fit Distributions copy of the same
        list, which ties the members before fitting; there the totals and fractions are fitted, so it has no
        sampling distributions. Both copies refresh together."""
        c = self.s.cfg
        fit = fit_mets is not None
        mk = 'fit-' if fit else ''   # markers of the two copies
        ties = c['sampling'].setdefault('ties', [])
        mets = (fit_mets() or c.get('metabolites', [])) if fit else c.get('metabolites', [])
        low = {m.lower(): m for m in mets}
        cop_ties = [] if fit else engine.copula_ties(c['sampling'].get('copula'))
        if not fit and not (ties or cop_ties or len(mets) > 1):
            return
        box = ui.column().classes('panel w-full gap-2') if fit else \
            ui.column().classes('raised w-full gap-2').style('padding: 14px')
        with box:
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('Combined metabolites').classes('label-caps' if fit else 'font-semibold')
                with ui.button('+ Add', icon='link').props('flat dense no-caps').mark(f'{mk}tie-add'):
                    with ui.menu():
                        taken = {t.get('name') for t in ties}
                        for name, members in tie_mod.PRESETS.items():
                            have = [low.get(m.lower()) for m in members]
                            if all(have) and name not in taken:
                                ui.menu_item(f'{name} ({" + ".join(have)})',
                                             on_click=lambda n=name, h=have: self.add_tie(n, h)).mark(f'{mk}tie-preset-{name}')
                        ui.menu_item('Custom…', on_click=lambda: self.add_tie(None, mets[:2]))
            if cop_ties:
                ui.label('Tied before the copula was fitted: ' + ', '.join(
                    f"{t.get('name')} ({' + '.join(t['members'])}, {tie_mod.mode_of(t)})" for t in cop_ties)
                    + '. The copula samples their totals and fractions; a tie below with the same name is ignored.') \
                    .classes('muted').style('font-size: 11px')
            if fit:
                ui.label('The same list as on the Design tab. The members\' amplitudes are replaced by the total '
                         'and fractions (or the ratios to the first member), which are fitted and correlated '
                         'instead.' + ('' if ties else ' None yet.')).classes('muted').style('font-size: 11px')
            elif not ties:
                ui.label('None. Tied metabolites are sampled together: by default a total (e.g. Glx) that is split '
                         'between the members; or as a ratio to the first member.').classes('muted').style('font-size: 11px')
            for i, t in enumerate(ties):
                self.tie_row(i, t, mets, fit)

    def tie_row(self, i, t, mets, fit=False):
        captioned = self._captioned
        mode = tie_mod.mode_of(t)
        with ui.column().classes('w-full gap-2').style('border-top: 1px solid var(--border); padding-top: 8px') \
                .mark(f'fit-tie-{i}' if fit else f'tie-{i}'):
            with ui.row().classes('w-full items-end gap-4'):
                with captioned('Name'):
                    ui.input(value=t.get('name', ''), on_change=lambda e: t.__setitem__('name', e.value)) \
                        .props('dense outlined').style('width: 90px')
                with captioned('Members (the first leads)'):
                    ui.select(mets, value=list(t['members']), multiple=True,
                              on_change=lambda e: self.set_tie_members(t, e.value)) \
                        .props('dense outlined options-dense').style('width: 200px')
                with captioned('Fitted as' if fit else 'Sampled as'):
                    ui.toggle({'split': 'Total & split', 'ratio': 'Ratio'}, value=mode,
                              on_change=lambda e: self.set_tie_mode(t, e.value)) \
                        .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
                ui.switch('Same Lorentzian LB', value=bool(t.get('tie_lorentzLB')),
                          on_change=lambda e: self.set_tie_flag(t, 'tie_lorentzLB', e.value)).props('dense').style('padding-bottom: 6px')
                ui.switch('Same line shift', value=bool(t.get('tie_freqShift')),
                          on_change=lambda e: self.set_tie_flag(t, 'tie_freqShift', e.value)).props('dense').style('padding-bottom: 6px')
                ui.space()
                ui.button(icon='close', on_click=lambda: self.remove_tie(i)).props('flat dense round size=sm')
            if fit:   # fitted, not sampled: no distributions to set
                return
            lead, followers = t['members'][0], t['members'][1:]
            with ui.row().classes('w-full items-start gap-6'):
                if mode == 'split':
                    with captioned(f"Total {t.get('name') or ''} [a.u.]"):
                        self.mini_spec(t, 'total')
                    for m in followers:
                        with captioned(f'Fraction {m} (0–1)'):
                            self.mini_spec(t.setdefault('fractions', {}), m)
                    if followers:
                        ui.label(f'{lead} gets the rest').classes('muted').style('font-size: 11px; padding-bottom: 8px') \
                            .classes('self-end')
                else:
                    for m in followers:
                        with captioned(f'Ratio {m} / {lead}'):
                            self.mini_spec(t.setdefault('ratios', {}), m)
                    ui.label(f'{lead} keeps its own amplitude row above').classes('muted self-end') \
                        .style('font-size: 11px; padding-bottom: 8px')

    def mini_spec(self, holder, key):
        """A spec editor (distribution + its parameters) for holder[key]."""
        spec = holder.setdefault(key, {'uniform': {'loc': 0.0, 'scale': 1.0}})
        name = next(iter(spec))
        with ui.row().classes('items-center gap-x-2 gap-y-1 no-wrap'):
            opts = ['fixed'] + DISTS
            ui.select(opts, value=name, on_change=lambda e: self.change_mini_spec(holder, key, e.value)) \
                .props('dense outlined options-dense').style('width: 120px')
            if name == 'fixed':
                ui.number(value=float(spec['fixed']), format='%.4g',
                          on_change=lambda e: e.value is not None and holder.__setitem__(key, {'fixed': float(e.value)})) \
                    .props('dense outlined').style('width: 84px')
                return
            for lab, k, val in _spec_fields(spec):
                with ui.row().classes('items-center gap-1 no-wrap'):
                    ui.label(lab).classes('muted').style('font-size: 11px')
                    ui.number(value=round(float(val), 6), format='%.4g',
                              on_change=lambda e, k=k: e.value is not None and _spec_set(holder[key], k, float(e.value))) \
                        .props('dense outlined').style('width: 76px')

    def change_mini_spec(self, holder, key, name):
        old = holder.get(key) or {}
        like = float(old['fixed']) if 'fixed' in old else _median(old)
        if name == 'fixed':
            holder[key] = {'fixed': round(like, 6)}
        elif name == 'uniform':
            holder[key] = {'uniform': {'loc': like - abs(like) * 0.2, 'scale': max(abs(like) * 0.4, 1e-3)}}
        else:
            holder[key] = _default_spec(name, like)
        self.ties_block.refresh()

    def _amp_median(self, met):
        label = f'{met}_ampl'
        spec = self.s.overrides.get(label) or self.s.copula.get(label)
        if spec:
            return float(spec['fixed']) if 'fixed' in spec else _median(spec)
        rng = TEMPLATE['parameters'].get(met.lower())
        return float(np.mean(rng)) if isinstance(rng, list) else 1.0

    def _tie_defaults(self, t):
        """Specs around the members' current amplitudes: uniform ±20 % (total, ratios), ±0.1 (fractions)."""
        med = [max(self._amp_median(m), 1e-6) for m in t['members']]
        total = sum(med)
        t['total'] = {'uniform': {'loc': round(0.8 * total, 4), 'scale': round(0.4 * total, 4)}}
        t['fractions'] = {m: {'uniform': {'loc': round(max(0.0, f - 0.1), 4),
                                          'scale': round(min(1.0, f + 0.1) - max(0.0, f - 0.1), 4)}}
                          for m, f in zip(t['members'][1:], [x / total for x in med[1:]])}
        t['ratios'] = {m: {'uniform': {'loc': round(0.8 * r, 4), 'scale': round(0.4 * r, 4)}}
                       for m, r in zip(t['members'][1:], [x / med[0] for x in med[1:]])}

    def add_tie(self, name, members):
        ties = self.s.cfg['sampling'].setdefault('ties', [])
        t = {'name': name or f'tie{len(ties) + 1}', 'members': list(members), 'mode': 'split',
             'tie_lorentzLB': False, 'tie_freqShift': False}
        self._tie_defaults(t)
        ties.append(t)
        self._ties_changed()

    def set_tie_members(self, t, members):
        if members:
            t['members'] = list(members)
            self._tie_defaults(t)
        self._ties_changed()

    def set_tie_mode(self, t, mode):
        t['mode'] = mode
        self._ties_changed()

    def remove_tie(self, i):
        self.s.cfg['sampling']['ties'].pop(i)
        self._ties_changed()

    def set_tie_flag(self, t, key, value):
        t[key] = bool(value)
        self.params_table.refresh()

    def _ties_changed(self):
        self.ties_block.refresh()
        self.params_table.refresh()   # tied rows say so

    @ui.refreshable_method
    def nuisance_params(self):
        """Spectral baseline and residual water settings (last in the Parameters section)."""
        c = self.s.cfg
        if self._is_on('baseline'):
            self._panel('Spectral baseline', 'baseline_cfg', lambda: dict_editor(c['baseline_cfg']))
        if self._is_on('reswater'):
            self._panel('Residual water', 'resWater_cfg', lambda: dict_editor(c['resWater_cfg']))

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
        self.ties_block.refresh()
        self.refresh_sm()

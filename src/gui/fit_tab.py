"""Fit distributions tab: run findParamDist on fitted in-vivo parameters and inspect the result.

Input: Osprey ``fitting_parameters.mat`` files (one per subject), given as files or folders.
Output per region: ``parameter_distributions_best_fit.json``, ``summary_of_<N>_best_fits.json``,
``correlation_matrix.mat`` (labelled) and one figure per variable, all written by
``src/findParamDist.py``, which runs in a separate process.
"""
import asyncio
import json
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as sio
from nicegui import run, ui
from scipy import stats

from . import theme
from .dropzone import drop_target
from .state import REPO
from .widgets import FilePicker, rel
from ..fitparams import mrssim_columns, read as read_fitparams
from ..distributions import resolve
from ..osprey_units import convert_spec, in_mrssim_units, is_line_shift

GROUPS = [('ampl', 'Amplitudes'), ('lorentzLB', 'Lorentzian LB'), ('freqShift', 'Line shifts'),
          ('other', 'Global')]
DEFAULT_OFF = {'residual_water_ampl'}     # excluded in the COWS fits
METRICS = {'sumsquare_error': 'sum sq. error', 'aic': 'AIC', 'bic': 'BIC', 'kl_div': 'KL divergence',
           'ks_statistic': 'KS statistic'}
CANDIDATES = {'common': 'common (10)', 'comprehensive': 'all scipy.stats (slow)', 'custom': 'custom list'}
NONNEG_FAMILIES = ('ampl', 'lorentzLB', 'gaussLB', 'SNR')
SAVED_RE = re.compile(r'Saved fitting parameter distributions at')


# ---------------------------------------------------------------------------- data
def expand_source(path: str) -> list:
    p = Path(path).expanduser()
    if p.is_dir():
        return sorted({str(f) for pat in ('*fitting_parameters.mat', '*desc-fitparams*.mat') for f in p.rglob(pat)})
    return [str(p)] if p.is_file() else []


@lru_cache(maxsize=16)
def read_values(files: tuple, spectrum: str | None = None) -> dict:
    """{label: (family, values[n_samples])} in findParamDist's order and naming. Reads mrs-fitparams
    files and Osprey's older exports alike (both converted to MRS-Sim units by fitparams)."""
    out = {}
    for f in files:
        fp = read_fitparams(f)
        names = fp.basis_names
        for k, v in mrssim_columns(fp, spectrum).items():   # v: [n_voxels, n_items]
            for j in range(v.shape[1]):
                fam = k if k in ('ampl', 'lorentzLB', 'freqShift') else 'other'
                label = f'{names[j] if j < len(names) else f"met_{j}"}_{k}' if v.shape[1] > 1 else k
                prev = out.get(label, (fam, np.empty(0)))[1]
                out[label] = (fam, np.concatenate([prev, v[:, j]]))
    return out


# Correlation colour scale: reversed matplotlib "coolwarm" (-1 red, +1 blue) with 0 set to pure white.
CORR_SCALE = [[0.0, '#b40426'], [0.1, '#d65244'], [0.2, '#ee8468'], [0.3, '#f7ac8e'], [0.4, '#f2cbb7'],
              [0.5, '#ffffff'], [0.6, '#c0d4f5'], [0.7, '#9ebeff'], [0.8, '#7b9ff9'], [0.9, '#5977e3'],
              [1.0, '#3b4cc0']]


def _short(path: str) -> str:
    parts = Path(path).parts
    return path if len(parts) <= 3 else '…/' + '/'.join(parts[-2:])


def family_of(label: str) -> str:
    for fam in ('ampl', 'lorentzLB', 'freqShift'):
        if label.endswith('_' + fam):
            return fam
    return label


def load_result(folder: str) -> dict:
    folder = Path(folder)
    res = {'folder': str(folder), 'best': {}, 'summary': {}, 'corr': None, 'labels': []}
    best = folder / 'parameter_distributions_best_fit.json'
    if best.exists():
        res['best'] = json.loads(best.read_text())
    summ = sorted(folder.glob('summary_of_*_best_fits.json'))
    if summ:
        res['summary'] = json.loads(summ[0].read_text())
    cm = folder / 'correlation_matrix.mat'
    if cm.exists():
        m = sio.loadmat(cm, simplify_cells=True)
        res['corr'] = np.asarray(m['corr'], dtype=float)
        res['labels'] = [str(x).strip() for x in np.atleast_1d(m.get('labels', []))]
    res['legacy'] = bool(res['best']) and not in_mrssim_units(str(best))
    if res['legacy']:   # fitted on Osprey's line shifts (rad/s, opposite sign): show them in Hz like the data
        res['best'] = {k: (convert_spec(v) if is_line_shift(k) else v) for k, v in res['best'].items()}
        if res['corr'] is not None and len(res['labels']) == len(res['corr']):
            sgn = np.array([-1.0 if is_line_shift(l) else 1.0 for l in res['labels']])
            res['corr'] = res['corr'] * np.outer(sgn, sgn)
    return res


def refit(name: str, data: np.ndarray) -> dict:
    """Fit one distribution (used for the runner-up curves only)."""
    dist = resolve(name)
    p = dist.fit(data)
    keys = (dist.shapes.split(', ') if dist.shapes else []) + ['loc', 'scale']
    return dict(zip(keys, p))


# ---------------------------------------------------------------------------- tab
class FitTab:
    def __init__(self, state, status, on_use=None, design=None):
        self.s, self.status, self.on_use, self.design = state, status, on_use, design
        f = state.fit = getattr(state, 'fit', None) or {
            'sources': [], 'mode': 'Each + pooled', 'outdir': str(REPO / 'dataset' / 'fits'),
            'candidates': 'common', 'custom': 'norm,lognorm,gamma,truncnorm', 'metric': 'sumsquare_error',
            'nbest': 5, 'bootstrap': True, 'boot_n': 50, 'boot_reps': 100, 'early_stop': True, 'timeout': 30, 'corr': True,
            'selected': None, 'filter': '', 'results': {}, 'view_tag': None, 'view_label': None}
        self.f = f
        self.procs = []
        self._stopped = False
        if not f['results']:
            cop = (state.cfg.get('sampling') or {}).get('copula') or {}
            if cop.get('distributions') and (REPO / cop['distributions']).exists():
                folder = (REPO / cop['distributions']).parent
                f['results'] = {folder.name: str(folder)}
                f['view_tag'] = folder.name

    # ------------------------------------------------------------------ layout
    def build(self):
        with ui.row().classes('w-full workspace gap-3 no-wrap items-stretch'):
            with ui.column().classes('col-scroll col-fill gap-3').style('width: 340px; flex: none'):
                self.left()
            with ui.column().classes('col-scroll gap-3').style('flex: 1; min-width: 0'):
                self.progress()
                with ui.column().classes('panel w-full gap-3'):
                    self.variables()
                if self.design is not None:   # the Design tab's Combined metabolites, while the tie switch is on
                    with ui.column().classes('w-full gap-3').bind_visibility_from(self.f, 'ties'):
                        self.design.ties_block(fit_mets=self.fit_mets)
            with ui.column().classes('col-scroll gap-3').style('width: 440px; flex: none'):
                with ui.column().classes('panel w-full gap-3'):
                    self.result()

    # ------------------------------------------------------------------ left
    def left(self):
        f = self.f
        with ui.column().classes('panel w-full gap-2') as panel:
            ui.label('Osprey fit results').classes('label-caps')
            self.sources()
            ui.button('+ Add fitting_parameters.mat or folder', on_click=self.add_source) \
                .props('outline dense').classes('w-full').style('border-style: dashed')
            ui.label('…or drop files / folders here').classes('muted').style('font-size: 11px; margin-top: -4px')
            drop_target(panel, 'fits', self.add_dropped)
            with ui.row().classes('w-full items-center justify-between no-wrap q-mt-sm'):
                ui.label('Fit regions').classes('muted')
                ui.toggle(['Each', 'Pooled', 'Each + pooled'], value=f['mode'],
                          on_change=lambda e: f.__setitem__('mode', e.value)) \
                    .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
            ui.label('Output folder').classes('muted q-mt-sm')
            with ui.row().classes('w-full items-center no-wrap gap-1'):
                self.outdir = ui.input(value=f['outdir'], on_change=lambda e: f.__setitem__('outdir', e.value)) \
                    .props('dense outlined').classes('mono').style('flex: 1')
                ui.button(icon='folder_open', on_click=self.pick_outdir).props('flat dense')
            ui.label('One sub-folder per region (its tag); pooled results go to ALL.') \
                .classes('muted').style('font-size: 11px')

        with ui.column().classes('panel w-full gap-2'):
            ui.label('Distribution search').classes('label-caps')

            def line(_name):
                return ui.row().classes('w-full items-center justify-between no-wrap')
            with line('Candidates'):
                ui.label('Candidates')
                ui.select(CANDIDATES, value=f['candidates'], on_change=lambda e: (f.__setitem__('candidates', e.value), self.custom_row.refresh())) \
                    .props('dense outlined options-dense').style('width: 170px')
            self.custom_row()
            with line('Metric'):
                ui.label('Selection metric')
                ui.select(METRICS, value=f['metric'], on_change=lambda e: f.__setitem__('metric', e.value)) \
                    .props('dense outlined options-dense').style('width: 170px')
            with line('Best'):
                ui.label('Best fits kept')
                ui.number(value=f['nbest'], min=1, max=20, format='%.0f',
                          on_change=lambda e: e.value and f.__setitem__('nbest', int(e.value))) \
                    .props('dense outlined').style('width: 170px')
            with line('Bootstrap').classes('items-end', remove='items-center'):
                # as tall as the boxes and aligned with their bottom: centred on the boxes, not on box + caption
                ui.switch('Bootstrap', value=f['bootstrap'], on_change=lambda e: f.__setitem__('bootstrap', e.value)) \
                    .props('dense').style('height: 30px')
                # as wide as the boxes above (170 px); captions above the boxes, as for the early-stopping criteria
                with ui.row().classes('items-end gap-1 no-wrap').style('width: 170px') \
                        .bind_visibility_from(f, 'bootstrap'):
                    with ui.column().classes('gap-1').style('flex: 1; min-width: 0'):
                        ui.label('Samples').classes('muted').style('font-size: 11px')
                        ui.number(value=f['boot_n'], min=1, format='%.0f', on_change=lambda e: e.value and f.__setitem__('boot_n', int(e.value))) \
                            .props('dense outlined').classes('w-full').tooltip('sample size per draw').mark('boot-n')
                    ui.label('×').classes('muted').style('padding-bottom: 6px')
                    with ui.column().classes('gap-1').style('flex: 1; min-width: 0'):
                        ui.label('Reps').classes('muted').style('font-size: 11px')
                        ui.number(value=f['boot_reps'], min=1, format='%.0f', on_change=lambda e: e.value and f.__setitem__('boot_reps', int(e.value))) \
                            .props('dense outlined').classes('w-full').tooltip('repetitions').mark('boot-reps')
            with line('Early stop'):
                ui.switch('Stop early when the ranking is stable', value=f.setdefault('early_stop', True), on_change=lambda e: f.__setitem__('early_stop', e.value)) \
                    .props('dense').bind_visibility_from(f, 'bootstrap') \
                    .tooltip('Fit the repetitions in rounds of 10 and stop once the 5 best distributions have '
                             'not changed for 3 rounds (never before 20 repetitions). Same result as the full '
                             'run when the ranking has settled; the log says how many repetitions were used.')
            with ui.column().classes('w-full gap-1') \
                    .bind_visibility_from(f, 'early_stop', backward=lambda v: bool(v and f.get('bootstrap'))):
                ui.label('Early-stopping criteria').classes('muted').style('font-size: 11px; font-weight: 600')
                with ui.row().classes('w-full items-end justify-between gap-1 no-wrap'):
                    for key, default, tip, cap, suf in (
                            ('es_round', 10, 'repetitions per round between checks', 'Round size', 'reps'),
                            ('es_patience', 3, 'rounds without a change before stopping', 'Patience', 'rounds'),
                            ('es_min', 20, 'never stop before this many repetitions', 'Minimum', 'reps')):
                        with ui.column().classes('gap-1').style('flex: 1; min-width: 0'):
                            ui.label(cap).classes('muted').style('font-size: 11px')
                            ui.number(value=f.setdefault(key, default), min=1, format='%.0f', suffix=suf,
                                      on_change=lambda e, key=key: e.value and f.__setitem__(key, int(e.value))) \
                                .props('dense outlined').classes('w-full').tooltip(tip)
            with line('Timeout'):
                ui.label('Timeout per fit')
                ui.number(value=f['timeout'], min=1, format='%.0f', suffix='s',
                          on_change=lambda e: e.value and f.__setitem__('timeout', float(e.value))) \
                    .props('dense outlined').style('width: 170px')
            with line('Corr'):
                ui.label('Correlation matrix (Gaussian copula)')
                ui.switch(value=f['corr'], on_change=lambda e: f.__setitem__('corr', e.value)).props('dense')
            with line('Ties'):
                ui.label('Tie metabolites before fitting')
                ui.switch(value=f.setdefault('ties', False), on_change=lambda e: f.__setitem__('ties', e.value)) \
                    .props('dense').mark('fit-ties') \
                    .tooltip('Combined metabolites (set below the variables; the same list as on the Design tab): '
                             'their totals and fractions (or ratios) are fitted and correlated instead of the '
                             'members. ties.json is saved with the fits, and simulations from this copula rebuild '
                             'the members from it.')
            ui.label('Amplitudes, linewidths and SNR are always fitted with non-negative candidates.') \
                .classes('muted').style('font-size: 11px')

    def fit_mets(self) -> list:
        """Metabolites with an amplitude in the added fit results (the members a tie can have)."""
        return [l[:-5] for l in self.available() if l.endswith('_ampl')]

    def progress(self):
        """Fit button, progress and log (top of the main column)."""
        with ui.column().classes('panel w-full gap-2'):
            with ui.row().classes('w-full justify-between'):
                self.prog_label = ui.label('idle').classes('muted')
                self.prog_count = ui.label('').classes('mono')
            self.bar = ui.linear_progress(value=0, show_value=False, size='8px').props('rounded')
            with ui.row().classes('w-full gap-2 no-wrap'):
                self.fit_btn = ui.button('Fit distributions', icon='insights', on_click=self.start, color=None) \
                    .classes('btn-run').style('flex: 1; height: 42px').mark('fit-start')
                self.stop_btn = ui.button('Stop', icon='stop', on_click=self.stop).props('outline disable').style('height: 42px').mark('fit-stop')
            with ui.expansion('Log').classes('w-full').props('dense'):
                self.log = ui.log(max_lines=2000).classes('w-full').style('height: 220px')

    def design_ties(self) -> list:
        return [t for t in ((self.s.cfg.get('sampling') or {}).get('ties') or []) if len(t.get('members') or []) > 1]

    @ui.refreshable_method
    def custom_row(self):
        if self.f['candidates'] == 'custom':
            ui.input('scipy.stats names, comma separated', value=self.f['custom'],
                     on_change=lambda e: self.f.__setitem__('custom', e.value)).props('dense outlined').classes('w-full mono')

    @ui.refreshable_method
    def sources(self):
        if not self.f['sources']:
            ui.label('No fit results added yet.').classes('muted')
        for i, src in enumerate(self.f['sources']):
            n = len(expand_source(src['path']))
            with ui.row().classes('w-full items-center no-wrap gap-2 raised').style('padding: 4px 6px'):
                ui.input(value=src['tag'], on_change=lambda e, s=src: s.__setitem__('tag', re.sub(r'\W+', '_', e.value) or 'region')) \
                    .props('dense borderless').classes('mono').style('width: 64px; font-weight: 600')
                ui.label(_short(src['path'])).classes('mono muted ellipsis').style('flex: 1; min-width: 0; font-size: 11px') \
                    .tooltip(src['path'])
                ui.label(f'{n} file' + ('s' if n != 1 else '')).classes('mono').style(
                    'font-size: 11px; color: ' + ('var(--accent)' if n else 'var(--amber)'))
                ui.button(icon='close', on_click=lambda i=i: self.remove_source(i)).props('flat dense round size=sm')

    async def add_source(self):
        start = self.f['sources'][-1]['path'] if self.f['sources'] else Path.home()
        p = await FilePicker(start, suffixes={'.mat'}, allow_folder=True,
                             title='fitting_parameters.mat, or a folder searched recursively')
        if p:
            self.add_path(p)

    def add_dropped(self, paths):
        for p in paths:
            p = Path(p)
            tag = p.name if p.is_dir() else p.stem
            if re.search(r'fitting_parameters$|desc-fitparams', tag):    # a lone file: its folder is only the upload batch
                tag = f"region{len(self.f['sources']) + 1}"
            self.add_path(str(p), tag=tag)

    def add_path(self, p, tag=None):
        files = expand_source(p)
        if not files:
            ui.notify(f'No fitting_parameters.mat found in {Path(p).name}.', type='warning')
            return
        if tag is None or re.search(r'fitting_parameters$|desc-fitparams', tag):
            tag = Path(p).name if Path(p).is_dir() else Path(p).parent.name
        tag = re.sub(r'[-_ ]?processed$', '', tag) or 'region'
        tag = re.sub(r'\W+', '_', tag)[:12]
        self.f['sources'].append({'tag': tag, 'path': p})
        self.f['selected'] = None
        self.sources.refresh()
        self.variables.refresh()
        self._refresh_ties()

    def _refresh_ties(self):
        if self.design is not None:   # the members on offer follow the fit results
            self.design.ties_block.refresh()

    def remove_source(self, i):
        self.f['sources'].pop(i)
        self.sources.refresh()
        self.variables.refresh()
        self._refresh_ties()

    async def pick_outdir(self):
        p = await FilePicker(self.f['outdir'] if Path(self.f['outdir']).exists() else REPO / 'dataset',
                             folder=True, title='Output folder for the fits')
        if p:
            self.f['outdir'] = p
            self.outdir.value = p

    # ------------------------------------------------------------------ variables
    def all_files(self):
        return tuple(f for s in self.f['sources'] for f in expand_source(s['path']))

    def available(self):
        files = self.all_files()
        if not files:
            return {}
        try:
            return read_values(files)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Could not read the fit results: {e}', type='negative')
            return {}

    @ui.refreshable_method
    def variables(self):
        f = self.f
        vals = self.available()
        if f['selected'] is None and vals:
            f['selected'] = [l for l in vals if l not in DEFAULT_OFF]
        with ui.row().classes('w-full items-center justify-between no-wrap'):
            ui.label('Variables to analyse').classes('label-caps')
            ui.input(placeholder='Filter, e.g. naa or freqShift', value=f['filter'],
                     on_change=lambda e: (f.__setitem__('filter', e.value), self.chips.refresh())) \
                .props('dense outlined clearable').style('width: 260px')
        if not vals:
            with ui.column().classes('w-full items-center q-pa-xl gap-2'):
                ui.icon('dataset', size='48px').classes('muted')
                ui.label('Add Osprey fitting_parameters.mat files or folders on the left.').classes('muted')
                ui.label('The variables they contain appear here; pick the ones to fit.').classes('muted')
            return
        self.chips()

    @ui.refreshable_method
    def chips(self):
        f = self.f
        vals = self.available()
        sel = set(f['selected'] or [])
        q = (f['filter'] or '').lower()
        for fam, title in GROUPS:
            labels = [l for l, (g, _) in vals.items() if g == fam]
            if not labels:
                continue
            shown = [l for l in labels if q in l.lower()]
            if not shown:
                continue
            n_on = sum(l in sel for l in labels)
            with ui.column().classes('w-full gap-2').style('border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px'):
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    ui.checkbox(value=n_on == len(labels), on_change=lambda e, labels=labels: self.set_many(labels, e.value)) \
                        .props('dense')
                    ui.label(title).classes('font-semibold')
                    ui.label(fam if fam != 'other' else 'phases · gaussLB · SNR · shifts').classes('mono muted').style('font-size: 11px')
                    ui.space()
                    ui.label(f'{n_on} / {len(labels)}').classes('mono muted')
                with ui.row().classes('w-full gap-1'):
                    for l in shown:
                        name = l[: -len(fam) - 1] if fam != 'other' else l
                        on = l in sel
                        cls = 'chip ' + ('chip-on' if on else 'chip-off') + (' chip-mm' if name.upper().startswith(('MM', 'LIP')) else '')
                        ui.label(name).classes(cls).on('click', lambda l=l: self.toggle(l)).tooltip(l)
        k = len(sel & set(vals))
        with ui.row().classes('items-baseline gap-1'):
            ui.label(f'{k} of {len(vals)}').classes('mono').style('color: var(--accent); font-weight: 600')
            ui.label('variables selected' + (f' → {k} × {k} correlation matrix, stored with its labels.' if self.f['corr'] else '.')).classes('muted')

    def toggle(self, label):
        sel = self.f['selected']
        sel.remove(label) if label in sel else sel.append(label)
        self.chips.refresh()

    def set_many(self, labels, on):
        sel = [l for l in self.f['selected'] if l not in labels]
        if on:
            sel += labels
        order = list(self.available())
        self.f['selected'] = sorted(sel, key=order.index)
        self.chips.refresh()

    # ------------------------------------------------------------------ running
    def jobs(self):
        srcs = self.f['sources']
        mode = self.f['mode']
        out = Path(self.f['outdir']).expanduser()
        jobs = []
        if mode in ('Each', 'Each + pooled'):
            jobs += [(s['tag'], expand_source(s['path']), out / s['tag']) for s in srcs]
        if mode in ('Pooled', 'Each + pooled') and (mode == 'Pooled' or len(srcs) > 1):
            jobs.append(('ALL', list(self.all_files()), out / 'ALL'))
        return jobs

    def command(self, files, savedir, labels, workers=1):
        f = self.f
        fams = sorted({family_of(l) for l in labels})
        cmd = [sys.executable, '-u', 'src/findParamDist.py', '--paramPath', ','.join(files),
               '--savedir', str(savedir) + os.sep, '--selectionMetric', f['metric'], '--Nbest', str(f['nbest']),
               '--timeout', str(f['timeout']), '--paramKeys', ','.join(fams), '--labels', ','.join(labels)]
        if f['candidates'] == 'common':
            cmd.append('--commonDist')
        elif f['candidates'] == 'comprehensive':
            cmd.append('--comprehensiveDist')
        else:
            cmd += ['--distributions', f['custom'].replace(' ', '')]
        if f['bootstrap']:
            cmd += ['--bootstrapping', f"{f['boot_n']},{f['boot_reps']}", '--workers', str(workers)]
            if f.get('early_stop'):
                cmd += ['--earlyStop', '--roundSize', str(f.get('es_round', 10)),
                        '--patience', str(f.get('es_patience', 3)), '--minReps', str(f.get('es_min', 20))]
        if f['corr']:
            cmd.append('--findCorr')
        if f.get('ties') and self.design_ties():
            keep = ('name', 'members', 'mode', 'tie_lorentzLB', 'tie_freqShift')
            cmd += ['--ties', json.dumps([{k: t[k] for k in keep if k in t} for t in self.design_ties()])]
        return cmd

    async def start(self):
        labels = [l for l in (self.f['selected'] or []) if l in self.available()]
        if not labels:
            ui.notify('Add fit results and select at least one variable.', type='warning')
            return
        if self.f.get('ties') and not self.design_ties():
            ui.notify('"Tie metabolites before fitting" is on, but no metabolites are combined yet: add them under '
                      'Combined metabolites, or switch it off.', type='warning', multi_line=True)
            return
        jobs = self.jobs()
        if not jobs:
            ui.notify('Nothing to fit.', type='warning')
            return
        existing = [str(d) for _, _, d in jobs if (d / 'parameter_distributions_best_fit.json').exists()]
        if existing:
            with ui.dialog() as dlg, ui.card().classes('panel'):
                ui.label('These folders already hold fits and will be overwritten:')
                for e in existing:
                    ui.label(rel(e)).classes('mono muted')
                with ui.row().classes('justify-end w-full'):
                    ui.button('Cancel', on_click=lambda: dlg.submit(False)).props('flat')
                    ui.button('Overwrite', on_click=lambda: dlg.submit(True), color=None).classes('btn-run')
            if not await dlg:
                return
        total = len(labels) * len(jobs)
        done = {'n': 0}
        t0 = time.time()
        self.log.clear()
        self.bar.value = 0
        self.fit_btn.props('loading')
        self.stop_btn.props(remove='disable')
        self.status('fitting distributions')
        self._stopped = False

        def tick():
            self.bar.value = done['n'] / total
            self.prog_count.text = f"{done['n']} / {total}"
            el = time.time() - t0
            left = el / done['n'] * (total - done['n']) if done['n'] else None
            self.prog_label.text = 'fitting · ' + ', '.join(t for t, _, _ in jobs) + \
                (f' · ≈ {left / 60:.0f} min left' if left else '')
        tick()

        async def one(tag, files, savedir):
            savedir.mkdir(parents=True, exist_ok=True)
            cmd = self.command(files, savedir, labels, workers=max(1, (os.cpu_count() or 1) // len(jobs)))
            self.log.push(f'[{tag}] {len(files)} files → {rel(str(savedir))}')
            p = await asyncio.create_subprocess_exec(*cmd, cwd=str(REPO), env={**os.environ, 'PYTHONUNBUFFERED': '1', 'MPLBACKEND': 'Agg'},
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            self.procs.append(p)
            tail = []

            async def read_out():
                while line := await p.stdout.readline():
                    t = line.decode(errors='replace').rstrip()
                    if SAVED_RE.search(t):
                        done['n'] += 1
                        tick()
                    elif t.startswith(('Saved correlation', 'corr.shape', 'bootstrap:')):
                        self.log.push(f'[{tag}] {t}')

            async def read_err():
                buf = b''
                while chunk := await p.stderr.read(4096):
                    buf += chunk
                    *lines, buf = re.split(rb'[\r\n]', buf)
                    for ln in lines:
                        t = ln.decode(errors='replace').strip()
                        if t and '%|' not in t and 'it/s' not in t:
                            tail.append(t)
                            del tail[:-40]
                            if 'Error' in t or 'Traceback' in t:
                                self.log.push(f'[{tag}] {t}')
            await asyncio.gather(read_out(), read_err())
            code = await p.wait()
            if code != 0 and not self._stopped:
                for t in tail[-15:]:
                    self.log.push(f'[{tag}] {t}')
            self.f['results'][tag] = str(savedir)
            return tag, code

        results = await asyncio.gather(*(one(*j) for j in jobs))
        self.procs = []
        self.fit_btn.props(remove='loading')
        self.stop_btn.props('disable')
        failed = [t for t, c in results if c != 0]
        el = time.time() - t0
        if self._stopped:
            self.prog_label.text = 'stopped'
            self.status('fit stopped')
        elif failed:
            self.prog_label.text = 'failed: ' + ', '.join(failed)
            self.status('fit failed')
            ui.notify('Fitting failed for ' + ', '.join(failed) + '; see the log.', type='negative')
        else:
            self.bar.value = 1
            self.prog_label.text = f'finished in {el / 60:.1f} min'
            self.status('fit finished')
            ui.notify('Distributions fitted', type='positive')
        self.f['view_tag'] = jobs[-1][0]
        self.result.refresh()

    def stop(self):
        self._stopped = True
        for p in self.procs:
            if p.returncode is None:
                p.terminate()
        self.log.push('stop requested')

    # ------------------------------------------------------------------ result
    @ui.refreshable_method
    def result(self):
        f = self.f
        with ui.row().classes('w-full items-center justify-between no-wrap'):
            ui.label('Result').classes('label-caps')
            ui.button('Open results…', icon='folder_open', on_click=self.open_result).props('flat dense')
        if not f['results']:
            ui.label('Fitted distributions appear here. You can also open an earlier findParamDist output folder.') \
                .classes('muted')
            return
        tags = list(f['results'])
        if f['view_tag'] not in tags:
            f['view_tag'] = tags[-1]
        if len(tags) > 1:
            ui.toggle(tags, value=f['view_tag'], on_change=lambda e: (f.__setitem__('view_tag', e.value), self.result.refresh())) \
                .props('dense no-caps unelevated toggle-color=primary').classes('src-toggle')
        res = load_result(f['results'][f['view_tag']])
        labels = list(res['best'])
        if not labels:
            ui.label(f"No parameter_distributions_best_fit.json in {rel(res['folder'])} yet.").classes('muted')
            return
        if f['view_label'] not in labels:
            f['view_label'] = 'NAA_ampl' if 'NAA_ampl' in labels else labels[0]
        # two views, so neither needs scrolling: the distributions (filled in while the fit runs) and the
        # correlation matrix (written when it finishes)
        pane = f.setdefault('view_pane', 'dist')
        ui.toggle({'dist': 'Distributions', 'corr': 'Correlation matrix'}, value=pane,
                  on_change=lambda e: (f.__setitem__('view_pane', e.value), self.result.refresh())) \
            .props('dense no-caps unelevated toggle-color=primary spread').classes('src-toggle w-full') \
            .style('flex: none; min-height: 30px').mark('fit-pane')
        if pane == 'dist':
            ui.select(labels, value=f['view_label'], with_input=True,
                      on_change=lambda e: (f.__setitem__('view_label', e.value), self.hist_view.refresh(res))) \
                .props('dense outlined options-dense').classes('w-full mono')
            self.hist_view(res)
        elif res['corr'] is not None:
            with ui.row().classes('w-full items-baseline justify-between'):
                ui.label(f"Correlation · {f['view_tag']}").classes('font-semibold')
                ui.label(f"{len(res['labels'])} × {len(res['labels'])} · −1 red · +1 blue").classes('muted').style('font-size: 11px')
            ui.plotly(self.corr_figure(res)).classes('w-full').style('height: 410px')
        else:
            ui.label('The correlation matrix is computed when the fit has finished (with the correlation switch on).') \
                .classes('muted')
        with ui.row().classes('w-full gap-2'):
            ui.button('Use as copula in Design', icon='east', on_click=lambda: self.use(res)).props('outline dense')
        ui.label(rel(res['folder'])).classes('mono muted').style('font-size: 11px')

    @ui.refreshable_method
    def hist_view(self, res):
        label = self.f['view_label']
        best = res['best'].get(label, {})
        summ = res['summary']
        metric = self.f['metric'] if self.f['metric'] in summ.get(label, {}) else 'sumsquare_error'
        ranking = sorted(summ.get(label, {}).get(metric, {}).items(), key=lambda kv: kv[1])
        data = None
        vals = self.available()
        if label in vals and self.f['view_tag'] in [s['tag'] for s in self.f['sources']] + ['ALL']:
            tag = self.f['view_tag']
            files = tuple(self.all_files()) if tag == 'ALL' else \
                tuple(expand_source(next(s['path'] for s in self.f['sources'] if s['tag'] == tag)))
            data = read_values(files).get(label, (None, None))[1]
        ui.plotly(self.hist_figure(label, best, ranking, data)).classes('w-full').style('height: 230px')
        c = theme.colors(self.s.dark, self.s.accent)
        colors = [c['violet'], c['amber'], c['muted'], c['muted'], c['muted']]
        with ui.column().classes('w-full gap-0'):
            for i, (name, err) in enumerate(ranking[: self.f['nbest']]):
                with ui.row().classes('w-full items-center no-wrap gap-2').style(
                        'padding: 5px 8px; border-radius: 6px;' + ('background: var(--raised)' if i == 0 else '')):
                    ui.element('span').style(f'width: 14px; height: 3px; background: {colors[min(i, 4)]}; flex: none')
                    ui.label(name).classes('mono').style('font-weight: 600' if i == 0 else '')
                    ui.space()
                    ui.label(f'{METRICS.get(metric, metric)} {err:.4g}').classes('mono muted').style('font-size: 11px')
        if best:
            name, kw = next(iter(best.items()))
            ui.label(f'best: {name}(' + ', '.join(f'{k}={v:.4g}' for k, v in kw.items()) + ')') \
                .classes('mono muted').style('font-size: 11px')

    def hist_figure(self, label, best, ranking, data):
        c = theme.colors(self.s.dark, self.s.accent)
        traces = []
        if best:
            name, kw = next(iter(best.items()))
            d0 = resolve(name)(**kw)
            lo, hi = (np.percentile(data, [0, 100]) if data is not None and len(data) else d0.ppf([0.005, 0.995]))
            pad = 0.1 * (hi - lo or 1)
            x = np.linspace(lo - pad, hi + pad, 300)
            if data is not None and len(data):
                traces.append(dict(type='histogram', x=data.tolist(), histnorm='probability density',
                                   marker=dict(color=c['accent'], opacity=0.35), name='fitted values', nbinsx=min(30, max(8, len(data) // 2))))
                for i, (n2, _) in enumerate(ranking[1:3]):
                    try:
                        kw2 = refit(n2, data)
                        traces.append(dict(x=x.tolist(), y=resolve(n2)(**kw2).pdf(x).tolist(), mode='lines', name=n2,
                                           line=dict(color=c['amber'] if i == 0 else c['muted'], width=1.4, dash=None if i == 0 else 'dot')))
                    except Exception:  # noqa: BLE001
                        pass
            traces.append(dict(x=x.tolist(), y=d0.pdf(x).tolist(), mode='lines', name=name, line=dict(color=c['violet'], width=2.4)))
        lay = theme.plot_layout(self.s.dark, self.s.accent, height=230, bargap=0.05,
                                xaxis=dict(title=label), yaxis=dict(title='density', showticklabels=False))
        return {'data': traces, 'layout': lay, 'config': {'displaylogo': False, 'responsive': True}}

    def corr_figure(self, res):
        lab = res['labels']
        lay = theme.plot_layout(self.s.dark, self.s.accent, height=410, margin=dict(l=10, r=10, t=10, b=10),
                                xaxis=dict(showticklabels=False, showgrid=False), yaxis=dict(showticklabels=False, showgrid=False, autorange='reversed', scaleanchor='x'))
        tr = dict(type='heatmap', z=np.round(res['corr'], 3).tolist(), x=lab, y=lab, zmin=-1, zmax=1, zmid=0, colorscale=CORR_SCALE,
                  colorbar=dict(thickness=10, len=0.9), hovertemplate='%{y} × %{x}<br>r = %{z}<extra></extra>')
        return {'data': [tr], 'layout': lay, 'config': {'displaylogo': False, 'responsive': True}}

    async def open_result(self):
        p = await FilePicker(self.f['outdir'] if Path(self.f['outdir']).exists() else REPO / 'dataset',
                             folder=True, title='findParamDist output folder')
        if not p:
            return
        if not (Path(p) / 'parameter_distributions_best_fit.json').exists():
            ui.notify('That folder has no parameter_distributions_best_fit.json.', type='warning')
            return
        tag = Path(p).name
        self.f['results'][tag] = p
        self.f['view_tag'] = tag
        self.result.refresh()

    def use(self, res):
        folder = Path(res['folder'])
        corr = folder / 'correlation_matrix.mat'
        if not corr.exists():
            ui.notify('This result has no correlation matrix; fit again with the correlation switch on.', type='warning')
            return
        self.s.cfg['sampling']['copula'] = {'distributions': rel(str(folder / 'parameter_distributions_best_fit.json')),
                                            'corr_matrix': rel(str(corr))}
        self.s.reload_copula()
        if self.on_use:
            self.on_use()
        ui.notify(f'Design now samples from the {folder.name} copula ({len(self.s.copula)} labels).', type='positive')

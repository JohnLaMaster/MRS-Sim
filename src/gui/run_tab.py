"""Run & export tab: job settings, a simulation in a separate process, progress, log, summary."""
import asyncio
import copy
import json
import os
import sys
import time
from pathlib import Path

from nicegui import run, ui

from .. import database as db
from ..engine import PROGRESS_PREFIX, detect_devices
from .state import REPO
from .widgets import FilePicker, rel


def _fmt_time(sec):
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f'{h} h {m:02d} min' if h else (f'{m} min {s:02d} s' if m else f'{s} s')


class RunTab:
    def __init__(self, state, status):
        self.s = state
        self.status = status
        self.devices = detect_devices()
        self.job = {'totalEntries': int(state.cfg.get('totalEntries', 1000) or 1000), 'stepSize': 1000,
                    'batchSize': 10000, 'seed': None, 'device': self.devices[-1],
                    'savedir': str(REPO / 'dataset' / 'gui_run'), 'report': True}
        self.proc = None
        self.t0 = None
        self.last = None

    def build(self):
        with ui.row().classes('w-full workspace gap-3 no-wrap items-stretch'):
            with ui.column().classes('col-scroll col-fill gap-3').style('width: 340px; flex: none'):
                self.left()
            with ui.column().classes('col-scroll gap-3').style('flex: 1; min-width: 0'):
                self.center()
            with ui.column().classes('col-scroll gap-3').style('width: 420px; flex: none'):
                self.right()

    # ------------------------------------------------------------------ left
    def left(self):
        j = self.job
        with ui.column().classes('panel w-full gap-3'):
            ui.label('Job').classes('label-caps')

            # two entries per row, captions above (as on the Design tab), so the column fits the window
            def cap(label):
                col = ui.column().classes('gap-1').style('flex: 1; min-width: 0')
                with col:
                    ui.label(label).classes('muted').style('font-size: 11px')
                return col

            def num(label, key, minimum=1):
                with cap(label):
                    ui.number(value=j[key], format='%.0f', min=minimum,
                              on_change=lambda e, key=key: j.__setitem__(key, int(e.value) if e.value else None)) \
                        .props('dense outlined').classes('w-full')
            with ui.row().classes('w-full gap-2 no-wrap'):
                num('Spectra', 'totalEntries')
                num('Step size', 'stepSize')
            with ui.row().classes('w-full gap-2 no-wrap'):
                num('Spectra per file', 'batchSize')
                with cap('Seed'):
                    ui.number(value=j['seed'], placeholder='random', format='%.0f',
                              on_change=lambda e: j.__setitem__('seed', int(e.value) if e.value is not None else None)) \
                        .props('dense outlined clearable').classes('w-full')
            with ui.row().classes('w-full gap-2 no-wrap'):
                with cap('Device'):
                    ui.select(self.devices, value=j['device'], on_change=lambda e: j.__setitem__('device', e.value)) \
                        .props('dense outlined').classes('w-full').tooltip(f"Detected: {', '.join(self.devices)}")
                ui.element('div').style('flex: 1')

            with cap('Output folder').classes('w-full').style('flex: none'), ui.row().classes('w-full items-center no-wrap gap-1'):
                self.savedir = ui.input(value=j['savedir'], on_change=lambda e: j.__setitem__('savedir', e.value)) \
                    .props('dense outlined').classes('mono').style('flex: 1')
                ui.button(icon='folder_open', on_click=self.pick_dir).props('flat dense')

            with ui.column().classes('w-full gap-1'):
                self.exports()
            with ui.column().classes('w-full gap-1').style('border: 1px dashed var(--border); border-radius: 9px; padding: 12px'):
                ui.checkbox('MRSsynMRS report (.xlsx + .pdf)', value=j['report'],
                            on_change=lambda e: (j.__setitem__('report', e.value), self.references.refresh())) \
                    .props('dense').mark('export-report')
                ui.label('Minimum Reporting Standards for Synthetic Data in MRS, filled in from this simulation; '
                         'sequence and population fields are on the Design tab.') \
                    .classes('muted').style('font-size: 11px')
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    self.report_btn = ui.button('Generate for a dataset…', icon='description', on_click=self.make_report) \
                        .props('outline dense').mark('report')
                self.report_links = ui.row().classes('w-full gap-2')

            with ui.row().classes('w-full gap-2 q-mt-sm no-wrap'):
                self.run_btn = ui.button('Run simulation', icon='play_arrow', on_click=self.start, color=None) \
                    .classes('btn-run').style('flex: 1; height: 42px').mark('run-start')
                self.stop_btn = ui.button('Stop', icon='stop', on_click=self.stop).props('outline disable') \
                    .style('height: 42px').mark('run-stop')
            self.check_exports()

    @ui.refreshable_method
    def exports(self):
        """Every export option in one place; the same config switches as on the Design tab."""
        c = self.s.cfg
        ui.label('Export').classes('muted').style('font-size: 11px')
        nifti = bool(c.get('NIfTIMRS'))
        if not nifti:
            c['save_mat'] = True   # the .mat can only be left out when NIfTI-MRS is written instead

        def mat(e):
            c['save_mat'] = bool(e.value)
            self.check_exports()
        ui.checkbox('Spectra, fits and parameters (.mat)', value=bool(c.get('save_mat', True)), on_change=mat) \
            .props('dense' + ('' if nifti else ' disable')).mark('export-save_mat') \
            .tooltip('Can be left out when NIfTI-MRS is written. The sampled parameters '
                     '(*_sampled_parameters.mat) are always saved.')

        def box(text, key, default=False, tip=None):
            def flip(e):
                c[key] = bool(e.value)
                if key == 'NIfTIMRS':
                    self.exports.refresh()   # enables / disables leaving out the .mat
                if key == 'crlb' and e.value:
                    from .design import TEMPLATE_CRLB
                    c.setdefault('crlb_cfg', copy.deepcopy(TEMPLATE_CRLB))
            cb = ui.checkbox(text, value=bool(c.get(key, default)), on_change=flip).props('dense').mark(f'export-{key}')
            if tip:
                cb.tooltip(tip)
        box('NIfTI-MRS', 'NIfTIMRS',
            tip='Noisy and noise-free FIDs, the ground-truth fit, and the baselines and residual water when '
                'simulated, as separate '
                'files. The SyntheticData header field lists the components and holds the ground-truth '
                'parameters, mSNRs and oracle CRLBs of every spectrum.')
        box('Magnitude spectra', 'magnitude')
        box('Metabolite-level SNRs (.mat + .csv)', 'metab_snr', True)
        box('CRLBs', 'crlb', tip='Cramér-Rao lower bounds; their settings are on the Design tab (Outputs)')
        self.check_exports()

    def exports_ok(self) -> bool:
        c = self.s.cfg
        return bool(c.get('save_mat', True) or c.get('NIfTIMRS'))

    def check_exports(self):
        """The run needs somewhere to put the spectra: .mat and/or NIfTI-MRS."""
        btn = getattr(self, 'run_btn', None)
        if btn is not None:
            btn.props(remove='disable') if self.exports_ok() else btn.props('disable')

    async def pick_dir(self):
        p = await FilePicker(self.job['savedir'] if Path(self.job['savedir']).exists() else REPO / 'dataset',
                             folder=True, title='Output folder')
        if p:
            self.job['savedir'] = p
            self.savedir.value = p

    # ------------------------------------------------------------------ center
    def center(self):
        with ui.column().classes('panel w-full gap-3').style('min-height: 100%'):
            ui.label('Progress').classes('label-caps')
            with ui.row().classes('w-full items-baseline gap-3'):
                self.count = ui.label('0').classes('mono').style('font-size: 34px; font-weight: 600')
                self.of = ui.label('/ — spectra').classes('mono muted').style('font-size: 16px')
                ui.space()
                self.timing = ui.label('idle').classes('muted')
            self.bar = ui.linear_progress(value=0, show_value=False, size='10px').props('rounded')
            ui.label('Log').classes('muted')
            self.log = ui.log(max_lines=3000).classes('w-full').style('height: 46vh')

    # ------------------------------------------------------------------ right
    def right(self):
        with ui.column().classes('panel w-full gap-3'):
            ui.label('Last run').classes('label-caps')
            self.summary = ui.column().classes('w-full gap-0')
            with self.summary:
                ui.label('No run yet in this session.').classes('muted')
        self.references()

    @ui.refreshable_method
    def references(self):
        refs = db.references_for(self.s.cfg, report=self.job['report'])
        with ui.column().classes('panel w-full gap-2'):
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('References').classes('label-caps')
                ui.button('references.bib', icon='download', on_click=self.download_bib).props('flat dense no-caps')
            ui.label('Written as references.bib next to the dataset. MRS-Sim is always cited; the MRSsynMRS report '
                     'adds the synthetic-data reporting paper; the copula adds Augmentrum and Osprey; values sent '
                     'from the Database tab add their sources.') \
                .classes('muted').style('font-size: 11px')
            for r in db.reference_rows(refs):
                fixed = r['title'] == 'MRS-Sim'
                with ui.row().classes('w-full items-start no-wrap gap-2').style('border-top: 1px solid var(--border); padding-top: 6px'):
                    ui.checkbox(value=r['selected'], on_change=lambda e, ks=r['keys']: self.toggle_ref(ks, e.value)) \
                        .props('dense' + (' disable' if fixed else ''))
                    with ui.column().classes('gap-0').style('min-width: 0'):
                        ui.label(r['title']).style('font-weight: 600')
                        ui.label(r['sub']).classes('muted').style('font-size: 11px')
            sel = [r for r in refs if r['selected']]
            with ui.expansion(f'BibTeX ({len(sel)} entries)').classes('w-full').props('dense'):
                ui.code('\n\n'.join(r['bibtex'] for r in sel), language='bibtex').classes('w-full') \
                    .style('max-height: 320px; overflow: auto; font-size: 11px')
            if not refs:
                ui.label('No references: sync the database on the Database tab.').classes('muted')

    def toggle_ref(self, keys, on):
        excl = self.s.cfg.setdefault('report', {}).setdefault('references_exclude', [])
        for key in keys:
            if on and key in excl:
                excl.remove(key)
            elif not on and key not in excl:
                excl.append(key)
        self.references.refresh()

    def download_bib(self):
        refs = [r for r in db.references_for(self.s.cfg, report=self.job['report']) if r['selected']]
        ui.download.content('\n\n'.join(r['bibtex'] for r in refs) + '\n', 'references.bib')

    def _summary(self, rows):
        self.summary.clear()
        with self.summary:
            for k, v, ok in rows:
                with ui.row().classes('w-full justify-between no-wrap').style('padding: 7px 0; border-top: 1px solid var(--border)'):
                    ui.label(k).classes('muted')
                    ui.label(str(v)).classes('mono').style(f"color: {'var(--accent)' if ok else 'var(--text)'}; text-align: right; word-break: break-all")

    # ------------------------------------------------------------------ running
    async def start(self):
        j, cfg = self.job, self.s.cfg
        out = Path(j['savedir']).expanduser()
        if not self.exports_ok():
            ui.notify('Select .mat and/or NIfTI-MRS to save the spectra.', type='warning')
            return
        if not cfg.get('metabolites'):
            ui.notify('Select at least one component on the Design tab.', type='warning')
            return
        if (out / 'dataset_spectra_0.mat').exists() or (out / 'dataset_spectra_0.nii.gz').exists():
            with ui.dialog() as dlg, ui.card().classes('panel'):
                ui.label(f'{out} already holds a dataset. Overwrite it?')
                with ui.row().classes('justify-end w-full'):
                    ui.button('Cancel', on_click=lambda: dlg.submit(False)).props('flat')
                    ui.button('Overwrite', on_click=lambda: dlg.submit(True), color=None).classes('btn-run')
            if not await dlg:
                return
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / 'config_input.json'
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=2)
        cmd = [sys.executable, '-u', '-m', 'src.engine', '--config', str(cfg_path), '--savedir', str(out),
               '--totalEntries', str(j['totalEntries']), '--stepSize', str(j['stepSize']),
               '--batchSize', str(j['batchSize']), '--device', j['device']]
        if j['seed'] is not None:
            cmd += ['--seed', str(j['seed'])]
        if j['report']:
            cmd.append('--report')

        self.log.clear()
        self.log.push('$ ' + ' '.join(cmd[2:]))
        self.bar.value, self.count.text, self.of.text = 0, '0', f"/ {j['totalEntries']:,} spectra".replace(',', ' ')
        self.run_btn.props('loading')
        self.stop_btn.props(remove='disable')
        self.status('running')
        self.t0 = time.time()
        env = {**os.environ, 'PYTHONUNBUFFERED': '1'}
        self.proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(REPO), env=env,
                                                         stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.STDOUT)
        done_msg = None
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                break
            text = line.decode(errors='replace').rstrip()
            if text.startswith(PROGRESS_PREFIX):
                msg = json.loads(text[len(PROGRESS_PREFIX):])
                done_msg = msg if msg['kind'] == 'done' else done_msg
                self.handle(msg)
            elif text:
                self.log.push(text)
        code = await self.proc.wait()
        self.proc = None
        self.run_btn.props(remove='loading')
        self.stop_btn.props('disable')
        if code == 0 and done_msg:
            self.status('finished')
            ui.notify('Simulation finished', type='positive')
        elif code in (-15, -9, 1) and done_msg is None and self._stopped:
            self.status('stopped')
            self._summary([('Status', 'stopped by user', False), ('Folder', str(out), False)])
        else:
            self.status('failed')
            ui.notify(f'Simulation failed (exit code {code}); see the log.', type='negative')
        self._stopped = False

    _stopped = False

    def handle(self, msg):
        k = msg['kind']
        if k == 'progress':
            done, total = msg['done'], msg['total']
            self.bar.value = done / max(total, 1)
            self.count.text = f'{done:,}'.replace(',', ' ')
            el = msg['elapsed']
            eta = el / max(done, 1) * (total - done)
            self.timing.text = f'elapsed {_fmt_time(el)} · about {_fmt_time(eta)} left'
        elif k == 'log':
            self.log.push('» ' + msg['message'])
        elif k == 'error':
            self.log.push('ERROR ' + msg['message'])
        elif k == 'done':
            self.bar.value = 1
            self.timing.text = f"finished in {_fmt_time(msg['elapsed'])}"
            src = ', '.join(f'{v} {k_}' for k_, v in msg.get('sources', {}).items())
            folder = str(Path(msg['path']).parent)
            self._summary([('Spectra', self.count.text, False),
                           ('Non-finite values', 'none' if msg['nonfinite'] == 0 else msg['nonfinite'], msg['nonfinite'] == 0),
                           ('Parameter sources', src or '—', False),
                           ('Run time', _fmt_time(msg['elapsed']), False),
                           ('Folder', rel(folder), False),
                           ('Config used', 'config_used.json', False)])
            self.last = folder
            if self.job['report']:
                self.show_report_links(folder)

    def show_report_links(self, folder):
        self.report_links.clear()
        with self.report_links:
            for ext, icon in (('pdf', 'picture_as_pdf'), ('xlsx', 'table_view')):
                f = Path(folder) / f'MRSsynMRS.{ext}'
                if f.exists():
                    ui.button(f'MRSsynMRS.{ext}', icon=icon, on_click=lambda f=f: ui.download.file(f)) \
                        .props('flat dense no-caps')

    async def make_report(self):
        start = self.last or self.job['savedir']
        p = await FilePicker(start if Path(start).exists() else REPO / 'dataset', folder=True,
                             title='Dataset folder (with config_used.json)')
        if not p:
            return
        if not (Path(p) / 'config_used.json').exists():
            ui.notify('No config_used.json there: pick a folder written by this GUI or src.engine.', type='warning')
            return
        self.report_btn.props('loading')
        try:
            from ..mrssynmrs import generate
            out = await run.cpu_bound(generate, p)
        except Exception as e:  # noqa: BLE001
            ui.notify(f'Report failed: {type(e).__name__}: {e}', type='negative', multi_line=True)
            return
        finally:
            self.report_btn.props(remove='loading')
        ui.notify('MRSsynMRS report written: ' + ', '.join(Path(o).name for o in out), type='positive')
        self.show_report_links(p)

    def stop(self):
        if self.proc and self.proc.returncode is None:
            self._stopped = True
            self.proc.terminate()
            self.log.push('» stop requested')

    def sync(self):
        """Called when the Design tab may have changed settings shown here."""
        self.exports.refresh()
        self.references.refresh()

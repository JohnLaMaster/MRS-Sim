"""Spectral series tab: simulate every sampled draw again with further basis sets (multi-TE, flip angle, ...).

A placeholder layout until the series workflow is planned; the config format is the engine's
``"series": {"members": [...], "same_baseline": bool}``.
"""
from pathlib import Path

from nicegui import ui

from .dropzone import drop_target
from .state import BASIS_DIR, basis_info, list_basis_sets


class SeriesTab:
    def __init__(self, state, status):
        self.s = state
        self.status = status

    def build(self):
        with ui.row().classes('w-full workspace gap-3 no-wrap items-stretch'):
            with ui.column().classes('col-scroll gap-3').style('flex: 1; min-width: 0; max-width: 760px'):
                with ui.column().classes('panel w-full gap-3'):
                    self.body()

    def refresh(self):
        self.body.refresh()

    @ui.refreshable_method
    def body(self):
        c = self.s.cfg
        ser = c.setdefault('series', {'members': [], 'same_baseline': True})
        ser.setdefault('members', [])
        with ui.column().classes('w-full gap-2') as box:
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('Spectral series').classes('label-caps')
                ui.label('Alpha').classes('badge-planned')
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
        self.body.refresh()

    def members_dropped(self, paths):
        for p in paths:
            basis_info.cache_clear()
            self._new_member(Path(p).relative_to(BASIS_DIR).as_posix())
        self.body.refresh()

    def set_member_basis(self, m, relpath):
        if relpath:
            m['PM_basis_set'] = relpath
            self.body.refresh()

    def remove_member(self, i):
        self.s.cfg['series']['members'].pop(i)
        self.body.refresh()


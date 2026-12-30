"""
MRSsynMRS report (Minimum Reporting Standards for Synthetic Data in MRS) for an MRS-Sim dataset.

    python -m src.mrssynmrs ./dataset/my_run            # writes MRSsynMRS.xlsx and MRSsynMRS.pdf there

Inputs, all written by ``src.engine.run`` into the dataset folder:
  * ``config_used.json``        the config, including the user's "report" fields
  * ``parameter_summary.json``  ranges of the sampled parameters (rebuilt from
                                ``*_sampled_parameters.mat`` if missing)

The item numbers follow the MRSsynMRS template. Items that do not apply to the simulation
(e.g. editing, T1 relaxation, motion, out-of-voxel signals when they are not simulated) are left
out, so gaps in the numbering are intentional.
"""
import argparse
import datetime as _dt
import glob
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MRSSIM_URL = 'https://github.com/JohnLaMaster/MRS-Sim'
NOT_REPORTED = 'not reported'

# Names used by the template; components not listed keep their own name.
FULL_NAMES = {
    '2HG': '2-hydroxyglutarate (2HG)', 'Ace': 'Acetate (Ace)', 'Ala': 'Alanine (Ala)', 'Asc': 'Ascorbate (Asc)',
    'Asp': 'Aspartate (Asp)', 'BHB': 'Beta-hydroxybutyrate (BHB)', 'Cr': 'Creatine (Cr)',
    'CrCH2': 'Creatine CH2 (CrCH2)', 'GABA': 'Gamma-aminobutyric acid (GABA)', 'Glc': 'Glucose (Glc)',
    'Glu': 'Glutamate (Glu)', 'Gln': 'Glutamine (Gln)', 'GPC': 'Glycerophosphocholine (GPC)',
    'GSH': 'Glutathione (GSH)', 'Gly': 'Glycine (Gly)', 'Lac': 'Lactate (Lac)', 'mI': 'myo-Inositol (mI)',
    'NAA': 'N-acetylaspartate (NAA)', 'NAAG': 'N-acetylaspartylglutamate (NAAG)',
    'PE': 'Phosphorylethanolamine (PE)', 'PCh': 'Phosphocholine (PCho)', 'PCho': 'Phosphocholine (PCho)',
    'PCr': 'Phosphocreatine (PCr)', 'Ser': 'Serine (Ser)', 'sI': 'scyllo-Inositol (sI)', 'Tau': 'Taurine (Tau)',
    'fCho': 'Free choline (fCho)', 'Cho': 'Choline (Cho)',
}
MOIETY = {'Cr': 'CH3, 3.03 ppm', 'PCr': 'CH3, 3.03 ppm', 'NAA': 'CH3, 2.01 ppm', 'Cho': 'N(CH3)3, 3.2 ppm',
          'GPC': 'N(CH3)3, 3.2 ppm', 'PCh': 'N(CH3)3, 3.2 ppm', 'H2O': '4.65 ppm'}


# ---------------------------------------------------------------------------- helpers
def _num(x, digits=3):
    if x is None:
        return ''
    ax = abs(x)
    if ax and (ax >= 1e4 or ax < 1e-3):
        return f'{x:.{digits}e}'
    return f'{x:.{digits}g}'


def _range(st: dict, unit: str = '') -> str:
    """'a – b (95 %: c – d; mean ± sd)' from a parameter_summary stats dict."""
    if not st:
        return ''
    u = f' {unit}' if unit else ''
    if st['max'] - st['min'] <= 1e-12 * max(1.0, abs(st['max'])):
        return f"fixed {_num(st['min'])}{u}"
    return (f"{_num(st['min'])} – {_num(st['max'])}{u} "
            f"(central 95 %: {_num(st['p2.5'])} – {_num(st['p97.5'])}; mean {_num(st['mean'])} ± {_num(st['std'])})")


def _source(info: dict, label: str, over: dict = None) -> str:
    if over and label in over:
        return _spec(over[label])
    s = info.get(label)
    if s is None:
        return 'uniform within the MRS-Sim default range'
    if s == 'copula':
        return 'Gaussian copula (fitted marginal)'
    if s == 'fixed':
        return 'fixed'
    return f'{s} distribution'


def _spec(spec: dict) -> str:
    name, kw = next(iter(spec.items()))
    if name == 'fixed':
        return f'fixed {kw}'
    if name == 'uniform':
        return f"uniform({_num(kw['loc'])}, {_num(kw['loc'] + kw['scale'])})"
    return f"{name}(" + ', '.join(f'{k}={_num(v)}' for k, v in kw.items()) + ')'


def _cfg_text(d: dict) -> str:
    return '; '.join(f'{k}={v}' for k, v in d.items() if not isinstance(v, dict))


def _git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO, capture_output=True,
                              text=True, timeout=5).stdout.strip() or 'unknown'
    except Exception:  # noqa: BLE001
        return 'unknown'


# ---------------------------------------------------------------------------- inputs
def load_run(folder, config=None) -> tuple:
    folder = Path(folder)
    cfg_path = Path(config) if config else folder / 'config_used.json'
    if not cfg_path.exists():
        raise FileNotFoundError(f'{cfg_path} not found: is this an MRS-Sim dataset folder?')
    cfg = json.loads(cfg_path.read_text())
    summ_path = folder / 'parameter_summary.json'
    if summ_path.exists():
        summary = json.loads(summ_path.read_text())
    else:
        summary = _rebuild_summary(folder, cfg)
        summ_path.write_text(json.dumps(summary, indent=1))
    return cfg, summary


def _rebuild_summary(folder: Path, cfg: dict) -> dict:
    """For datasets made before parameter_summary.json existed: rebuild it from the sampled parameters."""
    import scipy.io as sio
    from . import engine
    files = sorted(glob.glob(str(folder / '*_sampled_parameters.mat')))
    if not files:
        raise FileNotFoundError(f'No parameter_summary.json or *_sampled_parameters.mat in {folder}')
    params = sio.loadmat(files[0])['params']
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        built = engine.build(cfg)
    finally:
        os.chdir(cwd)
    # sources are not stored for such datasets: infer them from the config
    samp = engine._sampling_section(cfg)
    info = {}
    cop = samp.get('copula') or {}
    if cop.get('distributions') and (REPO / cop['distributions']).exists():
        info = {k: 'copula' for k in json.loads((REPO / cop['distributions']).read_text())}
    for k, spec in samp.get('parameters', {}).items():
        info[k] = next(iter(spec))
    out = engine.parameter_summary(params, built, cfg, info)
    out['sources_inferred'] = True
    return out


# ---------------------------------------------------------------------------- content
def build_rows(cfg: dict, summary: dict, folder: str = '') -> list:
    """
    Rows of (kind, number, label, unit, value). kind: sec | item | sub | list | subsub.
    Only the parts that apply to this simulation are included.
    """
    rep = cfg.get('report') or {}
    run = cfg.get('_run') or {}
    comps = summary.get('components', {})
    glob_ = summary.get('global', {})
    info = summary.get('sources', {})
    samp = cfg.get('sampling') or {}
    cop = samp.get('copula') or {}
    over = samp.get('parameters') or {}
    mets = [m for m, c in comps.items() if not c.get('mm')]
    mms = [m for m, c in comps.items() if c.get('mm')]
    rows = []

    def R(kind, num, label, value='', unit=''):
        rows.append((kind, num, label, unit, '' if value is None else str(value)))

    def r(key, default=''):
        v = str(rep.get(key, '') or '').strip()
        return v or default

    # 1. Experiment
    R('sec', '1.', 'Experiment')
    R('item', 'a.', 'ID', r('experiment_id', Path(folder).name if folder else ''))
    R('item', 'b.', 'Nucleus', r('nucleus', '1H'))

    # 2. Software
    R('sec', '2.', 'Software')
    R('item', 'a.', 'Basis Set Simulation')
    R('sub', 'i.', 'Name', r('basis_simulation_software', NOT_REPORTED))
    R('sub', 'ii.', 'Repository (Link, DOI, or RRID)', r('basis_simulation_repository', NOT_REPORTED))
    R('item', 'b.', 'Signal Model')
    R('sub', 'i.', 'Name', f'MRS-Sim (commit {_git_commit()})')
    R('sub', 'ii.', 'Repository (Link, DOI, or RRID)', MRSSIM_URL)
    if r('additional_code_name'):
        R('item', 'c.', 'Additional Code')
        R('sub', 'i.', 'Name', r('additional_code_name'))
        R('sub', 'ii.', 'Repository (Link, DOI, or RRID)', r('additional_code_repository', NOT_REPORTED))
        R('sub', 'iii.', 'Purpose', r('additional_code_purpose', NOT_REPORTED))

    # 3. Pulse sequence
    R('sec', '3.', 'Pulse Sequence')
    R('item', 'a.', 'Field Strength', _num(cfg.get('B0'), 5), 'T')
    loc = r('localization', NOT_REPORTED)
    if r('sequence_name') and r('sequence_name') != loc:
        loc = f"{loc} (sequence: {r('sequence_name')})"
    R('item', 'b.', 'Localization', loc)
    R('item', 'c.', 'Spectral Width', cfg.get('spectralwidth'), 'Hz')
    R('item', 'd.', 'Voxel Size (X, Y, Z)', r('voxel_size_mm', NOT_REPORTED), 'mm')
    R('item', 'e.', 'Sequence Timing(s)')
    R('sub', 'i.', 'Repetition Times(s)', r('TR_ms', NOT_REPORTED), 'ms')
    R('sub', 'ii.', 'Echo Time(s)', cfg.get('TE'), 'ms')
    if r('mixing_time_ms') or 'steam' in r('localization').lower():
        R('sub', 'iii.', 'Mixing Time(s)', r('mixing_time_ms', NOT_REPORTED), 'ms')
    if r('inversion_time_ms'):
        R('sub', 'iv.', 'Inversion Time(s)', r('inversion_time_ms'), 'ms')
    R('item', 'f.', 'Water Suppression')
    R('sub', 'i.', 'Method', r('water_suppression_method', NOT_REPORTED))
    R('sub', 'ii.', 'Bandwidth(s)', r('water_suppression_bandwidth_Hz', NOT_REPORTED), 'Hz')
    R('item', 'g.', 'Shimming Method', r('shimming_method', NOT_REPORTED))
    R('item', 'h.', 'Radio Frequency Pulse(s)')
    R('sub', 'i.', 'Shape', r('rf_pulse_shape', NOT_REPORTED))
    R('sub', 'ii.', 'Duration(s)', r('rf_pulse_duration_ms', NOT_REPORTED), 'ms')
    R('sub', 'iii.', 'Delay(s)', r('rf_pulse_delay_ms', NOT_REPORTED), 'ms')
    R('item', 'i.', 'Slice-Select Gradients')
    R('sub', 'i.', 'Shape', r('slice_gradient_shape', NOT_REPORTED))
    R('sub', 'ii.', 'Duration(s)', r('slice_gradient_duration_ms', NOT_REPORTED), 'ms')
    R('sub', 'iii.', 'Delay(s)', r('slice_gradient_delay_ms', NOT_REPORTED), 'ms')
    R('item', 'j.', 'Crusher/Rephasing Gradients')
    R('sub', 'i.', 'Shape', r('crusher_gradient_shape', NOT_REPORTED))
    R('sub', 'ii.', 'Duration(s)', r('crusher_gradient_duration_ms', NOT_REPORTED), 'ms')
    R('sub', 'iii.', 'Delay(s)', r('crusher_gradient_delay_ms', NOT_REPORTED), 'ms')
    # 3.k Editing: not simulated by MRS-Sim yet -> omitted

    # 4. Metabolites
    R('sec', '4.', 'Metabolites')
    R('item', 'a.', 'Population')
    R('sub', 'i.', 'Age Range', r('age_range', NOT_REPORTED), 'yrs')
    R('sub', 'ii.', 'Sex', r('sex', NOT_REPORTED))
    R('sub', 'iii.', 'Healthy included', r('healthy_included', NOT_REPORTED))
    R('sub', 'iv.', 'Clinical included', r('clinical_included', NOT_REPORTED))
    if r('pathology') or r('clinical_included').lower().startswith('y'):
        R('subsub', '1.', 'Pathology', r('pathology', NOT_REPORTED))
    R('item', 'b.', 'Region of interest', r('region', NOT_REPORTED))
    dist = []
    if cop.get('distributions'):
        n_cop = sum(v == 'copula' for v in info.values())
        dist.append(f"Gaussian copula over {n_cop} fitted marginal distributions "
                    f"({cop['distributions']}; correlation matrix {cop.get('corr_matrix')})")
    for k, spec in over.items():
        dist.append(f'{k}: {_spec(spec)}')
    dist.append('all other parameters: uniform within the MRS-Sim default ranges')
    R('item', 'c.', 'Distribution', '; '.join(dist))
    R('item', 'd.', 'Component dropout probability', cfg.get('drop_prob', 0.0))
    wrt = cfg.get('wrt_metab') or ''
    R('item', 'e.', 'Units', f'a.u. (amplitudes relative to {wrt})' if wrt else 'a.u.')
    R('item', 'f.', 'Sources of Parameter Values')
    fitted = 'fitted to in vivo estimates (findParamDist): ' + str(Path(cop['distributions']).parent) \
        if cop.get('distributions') else ''
    R('sub', 'i.', 'Concentration Ranges (Link or DOI)', r('concentration_source', fitted or NOT_REPORTED))
    if cfg.get('broadening', True):
        R('sub', 'ii.', 'T2 Relaxation Ranges (Link or DOI)', r('t2_source', fitted or NOT_REPORTED))
    # T1 relaxation is not modelled -> 4.f.iii and 4.i omitted
    R('item', 'g.', 'Concentration Ranges')
    for m in mets:
        R('list', '–', FULL_NAMES.get(m, m), f"{_range(comps[m]['ampl'])}; {_source(info, f'{m}_ampl', over)}", 'a.u.')
    if cfg.get('broadening', True):
        R('item', 'h.', 'T2 Relaxation Ranges')
        for m in mets:
            R('list', '–', FULL_NAMES.get(m, m),
              f"{_range(comps[m]['T2_ms'])}; T2 = 1/d of the Lorentzian damping exp(−d·t); "
              f"{_source(info, f'{m}_lorentzLB', over)}", 'ms')
    if cfg.get('fshift_i'):
        R('item', 'j.', 'Metabolite-Level Frequency Shifts')
        for m in mets:
            R('list', '–', FULL_NAMES.get(m, m),
              f"{_range(comps[m]['freqShift_Hz'])}; {_source(info, f'{m}_freqShift', over)}", 'Hz')

    # 5. Components
    R('sec', '5.', 'Components')
    n_coils = int(cfg.get('num_coils', 1) or 1)
    avg = r('averages') or (str(n_coils) if n_coils > 1 else '1 (single averaged spectrum)')
    R('item', 'a.', 'Number Spectral Averages', avg)
    if r('acquisitions_per_excitation'):
        R('item', 'b.', 'Number of Acquisitions per Excitation', r('acquisitions_per_excitation'))
    # 5.c Dynamic experiments (diffusion, fMRS): not simulated -> omitted
    if mms:
        R('item', 'd.', 'Macromolecule')
        R('sub', 'i.', 'Available in Isolation', 'No (included in spectra and spectral_fit)')
        R('sub', 'ii.', 'Simulated, Modeled, Experimental, or Mixture', r('mm_origin', NOT_REPORTED))
        desc = r('mm_description') or f"{len(mms)} basis components: {', '.join(mms)}"
        R('sub', 'iii.', 'Description', desc + '; amplitudes ' + '; '.join(
            f"{m} {_range(comps[m]['ampl'])}" for m in mms))
    if cfg.get('baseline'):
        R('item', 'e.', 'Spectral Baseline - nonMMBG')
        R('sub', 'i.', 'Model Used (Equation, Description, or DOI)',
          'MRS-Sim random smooth baseline; baseline_cfg: ' + _cfg_text(cfg.get('baseline_cfg') or {}))
        R('sub', 'ii.', 'Available in Isolation', 'Yes (baselines in dataset_spectra_*.mat)')
        R('sub', 'iii.', 'Applied', 'Yes')
    if cfg.get('noise', True):
        R('item', 'f.', 'Noise')
        R('sub', 'i.', 'Available in Isolation', 'No (noise-free spectral_fit is stored)')
        R('sub', 'ii.', 'Distribution', 'complex white Gaussian')
        R('sub', 'iii.', 'Amplitude Scaling', f"scaled to the target linear SNR of {cfg.get('snr_metab', 'Cr')} (7.a)")
    if cfg.get('b0'):
        R('item', 'g.', 'B0 Map')
        R('sub', 'i.', 'B0 Map Model Used', 'MRS-Sim voxel B0 field map; image_resolution '
          f"{cfg.get('image_resolution')}; spectral_resolution {cfg.get('spectral_resolution')}; "
          f"{_range(glob_.get('b0', {}))}")
        R('sub', 'ii.', 'Available in Isolation', 'No')
        R('sub', 'iii.', 'Applied', 'Yes')
    # 5.h Tissue segmentation: not simulated -> omitted

    # 6. Artifacts
    arts = [k for k in ('phi0', 'phi1', 'fshift_g', 'reswater', 'eddy') if cfg.get(k)] + (['lip'] if any(
        m.lower().startswith('lip') for m in mms) else [])
    if arts:
        R('sec', '6.', 'Artifacts')
    if cfg.get('phi0'):
        R('item', 'a.', 'Zero-Order Phase')
        R('sub', 'i.', 'Phase Range', f"{_range(glob_.get('ph0_deg', {}), '°')}; {_source(info, 'ph0', over)}")
        R('sub', 'ii.', 'Applied', 'Yes')
    if cfg.get('phi1'):
        R('item', 'b.', 'First-Order Phase')
        R('sub', 'i.', 'Phase Range', f"{_range(glob_.get('ph1_deg_per_ppm', {}), '°/ppm')}; {_source(info, 'ph1', over)}")
        R('sub', 'iii.', 'PPM Reference', cfg.get('ppm_ref', 4.65), 'ppm')
        R('sub', 'iv.', 'Applied', 'Yes')
    if cfg.get('fshift_g'):
        R('item', 'c.', 'Frequency Shifts - Global')
        R('sub', 'i.', 'Frequency Shift Range', f"{_range(glob_.get('global_freqShift_Hz', {}), 'Hz')}; "
          f"{_source(info, 'global_freqShift', over)}")
        R('sub', 'ii.', 'Applied', 'Yes')
    if cfg.get('reswater'):
        rw = cfg.get('resWater_cfg') or {}
        R('item', 'd.', 'Residual Water')
        R('sub', 'i.', 'Model Used (Equation, Description, or DOI)', 'MRS-Sim analytical residual water model')
        R('subsub', '1.', 'If Analytical, Parameter Ranges', 'resWater_cfg: ' + _cfg_text(rw))
        R('sub', 'ii.', 'Available in Isolation', 'Yes (residual_water in dataset_spectra_*.mat)')
        R('sub', 'iii.', 'Applied', 'Yes')
        if rw.get('cropRange_water'):
            R('sub', 'iv.', 'Chemical Shift', ' – '.join(map(str, rw['cropRange_water'])), 'ppm')
        if rw.get('scale') is not None:
            R('sub', 'vi.', 'Amplitude Scaling', rw.get('scale'), 'a.u.')
    if 'lip' in arts:
        R('item', 'f.', 'Lipid')
        R('sub', 'i.', 'Model Used (Equation, Description, or DOI)', 'lipid basis components: ' +
          ', '.join(m for m in mms if m.lower().startswith('lip')))
        R('sub', 'ii.', 'Available in Isolation', 'No')
        R('sub', 'iii.', 'Applied', 'Yes')
    if cfg.get('eddy'):
        R('item', 'g.', 'Eddy Currents')
        R('sub', 'i.', 'Model Used (Equation, Description, or DOI)', 'Klose model (MRS-Sim)')
        ecc = glob_.get('ecc') or []
        R('subsub', '1.', 'If Analytical, Parameter Ranges', '; '.join(_range(e) for e in ecc))
        R('sub', 'ii.', 'Available in Isolation', 'No')
        R('sub', 'iii.', 'Applied', 'Yes')
    # 6.e unsuppressed water, 6.h out-of-voxel, 6.i motion: not simulated -> omitted

    # 7. Data quality
    R('sec', '7.', 'Data Quality')
    snr_m = cfg.get('snr_metab', 'Cr')
    if cfg.get('noise', True):
        R('item', 'a.', 'Signal Noise Ratio Range', f"{_range(glob_.get('SNR', {}))}; {_source(info, 'SNR', over)}", 'a.u.')
        # JTL 30.12.26: the metabolite-level SNRs are recorded when metab_snr is on (the default)
        # R('sub', 'i.', 'Metabolite-level SNRs recorded', f'No; SNR of {snr_m} per spectrum (SNR in dataset_spectra_*.mat)')
        if cfg.get('metab_snr', True):
            R('sub', 'i.', 'Metabolite-level SNRs recorded',
              'Yes; per component, linear: spectral max|Re S_m| / sigma_f and power '
              'sqrt(mean_k |y_m[k]|^2) / sigma_t (SNR in dataset_spectra_*.mat, dataset_spectra_*_SNR.csv)')
        else:
            R('sub', 'i.', 'Metabolite-level SNRs recorded', f'No; SNR of {snr_m} per spectrum (SNR in dataset_spectra_*.mat)')
        part = 'abs' if cfg.get('snr_part') == 'magnitude' else 'real'
        what = 'the whole noiseless spectrum' if str(snr_m).lower() in ('all', 'spectrum') else f'{snr_m} alone'
        R('sub', 'ii.', 'Definition of SNR used',
          f'linear: max({part}(spectrum of {what})) / standard deviation of the frequency-domain noise (real part)'
          + ('; SNR of each transient' if cfg.get('snr_combo') == 'transient' and int(cfg.get('num_coils', 1) or 1) > 1
             else ''))
    R('item', 'b.', 'Linewidths')
    R('sub', 'i.', 'Metabolite-level Linewidths recorded',
      'Yes (Lorentzian d and Gaussian g per component in *_sampled_parameters.mat)')
    ref = snr_m if snr_m in comps else (mets[0] if mets else '')
    R('sub', 'ii.', 'Reference Metabolite and Moiety', f"{ref} ({MOIETY.get(ref, 'main peak')})" if ref else NOT_REPORTED)
    if ref:
        R('sub', 'iii.', 'Reference Metabolite Linewidth Range',
          _range(comps[ref]['fwhm_Hz']) + '; Voigt FWHM of exp(−(d+1)·t)·exp(−g·t²), '
          'including the exp(−t) pre-broadening MRS-Sim applies to every basis function', 'Hz')

    # Provenance (not part of the template)
    rows.append(('note', '', 'Generated by MRS-Sim', '',
                 f"{_dt.datetime.now():%Y-%m-%d %H:%M}; {summary.get('n', cfg.get('totalEntries'))} spectra; "
                 f"seed {run.get('seed')}; basis set {cfg.get('PM_basis_set')}; config_used.json in the dataset folder"))
    return rows


# ---------------------------------------------------------------------------- writers
TITLE = 'Minimum Reporting Standards for Synthetic Data in MRS (MRSsynMRS)'
COLS = {'sec': 0, 'item': 1, 'sub': 2, 'list': 2, 'subsub': 3}   # column of the number (A=0)


def write_xlsx(rows: list, path) -> str:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side

    wb = Workbook()
    ws = wb.active
    ws.title = 'MRSsynMRS'
    ws.append([TITLE])
    ws.merge_cells('A1:G1')
    ws['A1'].font = Font(bold=True, size=13, color='FFFFFF')
    ws['A1'].fill = PatternFill('solid', fgColor='015498')
    ws['A1'].alignment = Alignment(vertical='center')
    ws.row_dimensions[1].height = 24
    ws.append(['', '', '', '', '', 'Units', 'Value'])
    for c in ('F2', 'G2'):
        ws[c].font = Font(bold=True, color='58616E')
    sec_fill = PatternFill('solid', fgColor='EEF1F5')
    thin = Border(bottom=Side(style='thin', color='D9DEE5'))
    for kind, num, label, unit, value in rows:
        row = [''] * 7
        if kind == 'note':
            ws.append([])
            row[0], row[6] = label, value
        else:
            c = COLS[kind]
            row[c], row[c + 1] = num, label
            row[5] = f'[ {unit} ]' if unit else ''
            row[6] = value
        ws.append(row)
        r = ws.max_row
        for cell in ws[r]:
            cell.alignment = Alignment(vertical='top', wrap_text=cell.column == 7)
            cell.border = thin
        if kind == 'sec':
            for cell in ws[r]:
                cell.fill = sec_fill
                cell.font = Font(bold=True)
        elif kind == 'item':
            ws.cell(r, 3).font = Font(bold=True)
        if value == NOT_REPORTED:
            ws.cell(r, 7).font = Font(italic=True, color='9AA4B1')
    for col, w in zip('ABCDEFG', (4, 4, 5, 34, 26, 10, 90)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = 'A3'
    wb.save(path)
    return str(path)


def write_pdf(rows: list, path, subtitle: str = '') -> str:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    blue, muted, line, band = colors.HexColor('#015498'), colors.HexColor('#58616E'), \
        colors.HexColor('#D9DEE5'), colors.HexColor('#EEF1F5')
    base = ParagraphStyle('b', fontName='Helvetica', fontSize=8, leading=10)
    bold = ParagraphStyle('bb', parent=base, fontName='Helvetica-Bold')
    mute = ParagraphStyle('m', parent=base, textColor=muted, fontName='Helvetica-Oblique')
    small = ParagraphStyle('s', parent=base, textColor=muted, fontSize=7)

    def esc(t):
        return str(t).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

    data, style = [['No.', 'Item', 'Value', 'Unit']], [
        ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 8), ('TEXTCOLOR', (0, 0), (-1, 0), muted),
        ('LINEBELOW', (0, 0), (-1, -1), 0.3, line), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]
    sec = item = sub = ''
    indent = {'sec': 0, 'item': 0, 'sub': 10, 'list': 10, 'subsub': 20}
    for kind, num, label, unit, value in rows:
        if kind == 'note':
            continue
        if kind == 'sec':
            sec, item = num.rstrip('.'), ''
            data.append([Paragraph(esc(num), bold), Paragraph(esc(label), bold), '', ''])
            style += [('BACKGROUND', (0, len(data) - 1), (-1, len(data) - 1), band),
                      ('SPAN', (1, len(data) - 1), (-1, len(data) - 1))]
            continue
        if kind == 'item':
            item = num.rstrip('.')
            ref = f'{sec}.{item}'
        elif kind == 'list':
            ref = ''
        elif kind == 'sub':
            sub = num.rstrip('.')
            ref = f'{sec}.{item}.{sub}'
        else:
            ref = f'{sec}.{item}.{sub}.{num.rstrip(".")}'
        lab = ParagraphStyle('l', parent=bold if kind == 'item' else base, leftIndent=indent[kind])
        val = Paragraph(esc(value), mute if value == NOT_REPORTED else base)
        data.append([Paragraph(ref, small), Paragraph(esc(label), lab), val, Paragraph(esc(unit), small)])
    table = Table(data, colWidths=[14 * mm, 58 * mm, 100 * mm, 14 * mm], repeatRows=1)
    table.setStyle(TableStyle(style))

    note = next((r for r in rows if r[0] == 'note'), None)

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 7)
        canvas.setFillColor(muted)
        canvas.drawString(12 * mm, 8 * mm, 'MRSsynMRS · generated with MRS-Sim · ' + MRSSIM_URL)
        canvas.drawRightString(A4[0] - 12 * mm, 8 * mm, f'page {doc.page}')
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=12 * mm, bottomMargin=14 * mm, title='MRSsynMRS report',
                            author='MRS-Sim')
    story = []
    logo = REPO / 'src' / 'gui' / 'assets' / 'logo_mark.png'
    head = [Paragraph(TITLE, ParagraphStyle('t', fontName='Helvetica-Bold', fontSize=12.5, leading=15, textColor=blue)),
            Paragraph(esc(subtitle), small)]
    if logo.exists():
        story.append(Table([[Image(str(logo), 11 * mm, 11 * mm), head]], colWidths=[14 * mm, 172 * mm],
                           style=[('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('LEFTPADDING', (0, 0), (-1, -1), 0)]))
    else:
        story += head
    story.append(Spacer(1, 4 * mm))
    story.append(table)
    if note:
        story += [Spacer(1, 4 * mm), Paragraph(f'<b>{esc(note[2])}:</b> {esc(note[4])}', small),
                  Paragraph('Item numbers follow the MRSsynMRS template; items that do not apply to this '
                            'simulation are omitted.', small)]
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return str(path)


def generate(folder, stem: str = 'MRSsynMRS', config=None) -> list:
    """Write <folder>/MRSsynMRS.xlsx and .pdf. Returns both paths.
    config: config JSON for datasets made without src.engine (default <folder>/config_used.json)."""
    folder = Path(folder)
    cfg, summary = load_run(folder, config)
    rows = build_rows(cfg, summary, str(folder))
    sub = f"Dataset: {folder.name} · {summary.get('n', '?')} spectra · B0 {_num(cfg.get('B0'), 4)} T · " \
          f"TE {cfg.get('TE')} ms · basis {Path(str(cfg.get('PM_basis_set'))).name}"
    out = [write_xlsx(rows, folder / f'{stem}.xlsx'), write_pdf(rows, folder / f'{stem}.pdf', sub)]
    add_report_reference(folder / 'references.bib')
    return out


def add_report_reference(path) -> bool:
    """Add the paper that defines MRSsynMRS (LaMaster et al., NMR Biomed 2026, doi:10.1002/nbm.70427) to a
    dataset's references.bib, unless it is there already. Returns whether it was added."""
    try:
        from .database import bibliography, bib_key, load
    except ImportError:
        from database import bibliography, bib_key, load
    key = load()['meta'].get('builtin', {}).get('synmrs')
    entry = bibliography().get(key) if key else None
    if not entry:
        return False
    path = Path(path)
    text = path.read_text() if path.exists() else ''
    if any(bib_key(c) == key for c in re.split(r'\n(?=@)', text.strip()) if c):
        return False
    path.write_text((text.rstrip('\n') + '\n\n' if text.strip() else '') + entry + '\n')
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description='Write the MRSsynMRS report (.xlsx + .pdf) for an MRS-Sim dataset folder.')
    ap.add_argument('folder', help='dataset folder containing config_used.json')
    ap.add_argument('--config', default=None, help='config JSON, for datasets without config_used.json')
    a = ap.parse_args(argv)
    for p in generate(a.folder, config=a.config):
        print(p)


if __name__ == '__main__':
    main()

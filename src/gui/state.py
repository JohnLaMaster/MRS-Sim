"""Config state shared by the GUI tabs. The GUI only ever edits this JSON-able dict."""
import copy
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as sio

from ..osprey_units import convert_spec, in_mrssim_units, is_line_shift

REPO = Path(__file__).resolve().parents[2]
BASIS_DIR = REPO / 'src' / 'basis_sets'
CONFIG_DIR = REPO / 'src' / 'config'
GAMMA_1H = 42.577  # MHz/T

DISPLAY = {'asc': 'Asc', 'asp': 'Asp', 'cr': 'Cr', 'crch2': 'CrCH2', 'fcho': 'fCho', 'gaba': 'GABA',
           'gpc': 'GPC', 'gsh': 'GSH', 'glc': 'Glc', 'gln': 'Gln', 'glu': 'Glu', 'gly': 'Gly',
           'mi': 'mI', 'lac': 'Lac', 'naa': 'NAA', 'naag': 'NAAG', 'pcr': 'PCr', 'pe': 'PE',
           'si': 'sI', 'tau': 'Tau', 'pch': 'PCh', 'ch': 'Ch', 'cho': 'Cho', 'h2o': 'H2O',
           'ala': 'Ala', 'ace': 'Ace', 'ser': 'Ser', 'bhb': 'BHB', '2hg': '2HG'}

# Reporting fields (MRSsynMRS). Key -> (label, placeholder). Everything the simulation itself
# knows (field strength, TE, ranges, artifacts, ...) is filled in automatically.
REPORT_MAIN = {
    'experiment_id': ('Dataset ID', 'e.g. COWS_ALL_v1'),
    'sequence_name': ('Sequence name', 'e.g. sLASER'),
    'localization': ('Localization', 'e.g. sLASER'),
    'TR_ms': ('TR', 'ms'),
    'mixing_time_ms': ('Mixing time', 'ms (STEAM)'),
    'inversion_time_ms': ('Inversion time', 'ms'),
    'voxel_size_mm': ('Voxel size', 'x, y, z mm'),
    'averages': ('Averages', 'count'),
    'region': ('Region', 'e.g. OCC, PAR, PFC'),
    'age_range': ('Age range', 'yrs, e.g. 20-35'),
    'sex': ('Sex', 'e.g. 10 F / 20 M'),
    'healthy_included': ('Healthy included', 'yes / no'),
    'clinical_included': ('Clinical included', 'yes / no'),
    'pathology': ('Pathology', 'if clinical'),
}
REPORT_MORE = {
    'nucleus': ('Nucleus', '1H'),
    'basis_simulation_software': ('Basis-set software', 'e.g. MARSS, FID-A'),
    'basis_simulation_repository': ('Basis-set software link', 'URL / DOI / RRID'),
    'water_suppression_method': ('Water suppression', 'e.g. VAPOR'),
    'water_suppression_bandwidth_Hz': ('WS bandwidth', 'Hz'),
    'shimming_method': ('Shimming', 'e.g. FASTMAP'),
    'rf_pulse_shape': ('RF pulse shape(s)', ''),
    'rf_pulse_duration_ms': ('RF pulse duration(s)', 'ms'),
    'rf_pulse_delay_ms': ('RF pulse delay(s)', 'ms'),
    'slice_gradient_shape': ('Slice-select gradient shape', ''),
    'slice_gradient_duration_ms': ('Slice-select gradient duration', 'ms'),
    'slice_gradient_delay_ms': ('Slice-select gradient delay', 'ms'),
    'crusher_gradient_shape': ('Crusher gradient shape', ''),
    'crusher_gradient_duration_ms': ('Crusher gradient duration', 'ms'),
    'crusher_gradient_delay_ms': ('Crusher gradient delay', 'ms'),
    'acquisitions_per_excitation': ('Acquisitions per excitation', 'count'),
    'mm_origin': ('Macromolecules', 'simulated / modeled / experimental / mixture'),
    'mm_description': ('MM description', 'e.g. measured metabolite-nulled, 10 Voigt lines'),
    'concentration_source': ('Concentration source', 'DOI / link'),
    't2_source': ('T2 source', 'DOI / link'),
    'additional_code_name': ('Additional code', 'name'),
    'additional_code_repository': ('Additional code link', 'URL / DOI'),
    'additional_code_purpose': ('Additional code purpose', ''),
}


def display_name(key: str) -> str:
    k = key.lower()
    if k in DISPLAY:
        return DISPLAY[k]
    if k.startswith('mm'):
        return 'MM' + key[2:]
    if k.startswith('lip'):
        return 'Lip' + key[3:]
    return key


def is_mm(name: str) -> bool:
    return name.lower().startswith(('mm', 'lip'))


def list_basis_sets():
    out = []
    for p in sorted(BASIS_DIR.rglob('*.mat')):
        rel = p.relative_to(BASIS_DIR).as_posix()
        if p.name in ('artifacts.mat',) or p.name.startswith('ranges'):
            continue
        out.append(rel)
    return out


@lru_cache(maxsize=16)
def basis_info(rel: str) -> dict:
    """Header values and component names of a basis set (path relative to src/basis_sets)."""
    try:
        d = sio.loadmat(BASIS_DIR / rel, simplify_cells=True, variable_names=['header', 'metabolites'])
    except Exception as e:  # noqa: BLE001
        return {'error': str(e), 'components': [], 'header': {}}
    hdr = {k: (v.item() if isinstance(v, np.ndarray) and v.size == 1 else v)
           for k, v in (d.get('header') or {}).items() if not isinstance(v, np.ndarray) or v.size == 1}
    comps = [display_name(k) for k in (d.get('metabolites') or {}).keys() if k.lower() != 'h2o']
    return {'header': hdr, 'components': comps}


def labels_for(metabolites):
    names = list(metabolites)
    return {'ampl': [f'{m}_ampl' for m in names],
            'lorentzLB': [f'{m}_lorentzLB' for m in names],
            'freqShift': [f'{m}_freqShift' for m in names]}


class AppState:
    def __init__(self):
        self.path: Path | None = None
        self.cfg: dict = {}
        self.copula: dict = {}       # label -> spec of the loaded copula JSON
        from . import prefs
        saved = prefs.load()        # the theme last chosen on this computer
        self.dark = saved['dark']
        from .theme import ACCENTS
        self.accent = saved['accent'] if saved['accent'] in ACCENTS else prefs.DEFAULTS['accent']
        start = CONFIG_DIR / 'cows_withMM_ALL.json'
        self.load(start if start.exists() else CONFIG_DIR / 'config_template.json')

    # ---------------------------------------------------------------- files
    def load(self, path):
        path = Path(path)
        with open(path) as f:
            cfg = json.load(f)
        self.path = path
        self.cfg = self._normalise(cfg)
        self.reload_copula()

    def save(self, path=None):
        path = Path(path or self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.cfg, f, indent=4)
        self.path = path
        return path

    def _normalise(self, cfg: dict) -> dict:
        cfg = copy.deepcopy(cfg)
        s = cfg.setdefault('sampling', {})
        if 'copula' not in s:
            if cfg.get('param_distributions') and cfg.get('corr_matrix'):
                s['copula'] = {'distributions': cfg['param_distributions'], 'corr_matrix': cfg['corr_matrix']}
            else:
                s['copula'] = None
        s.setdefault('parameters', {})
        if 'SNR' not in s['parameters']:
            # sim_COWS replaced the copula SNR with uniform(5, 30); otherwise use "snr"
            lo, hi = (5, 30) if s['copula'] else (cfg.get('snr') or [5, 30])[:2]
            s['parameters']['SNR'] = {'uniform': {'loc': lo, 'scale': hi - lo}}
        cfg.setdefault('ppm_ref', 4.65)
        cfg.setdefault('report', {})
        cfg.setdefault('baseline', bool(cfg.get('baseline_cfg')))
        cfg.setdefault('reswater', bool(cfg.get('resWater_cfg')))
        cfg.setdefault('NIfTIMRS', False)
        cfg.setdefault('crlb', False)
        return cfg

    def reload_copula(self):
        cop = (self.cfg.get('sampling') or {}).get('copula') or {}
        self.copula = {}
        p = cop.get('distributions')
        if p and (REPO / p).exists():
            with open(REPO / p) as f:
                self.copula = json.load(f)
            if not in_mrssim_units(str(REPO / p)):   # line shifts fitted in Osprey units: show them in Hz
                self.copula = {k: (convert_spec(v) if is_line_shift(k) else v) for k, v in self.copula.items()}

    # ---------------------------------------------------------------- helpers
    @property
    def overrides(self) -> dict:
        return self.cfg['sampling']['parameters']

    def source(self, label: str) -> str:
        if label in self.overrides:
            name = next(iter(self.overrides[label]))
            return 'Fixed' if name == 'fixed' else 'Distribution'
        return 'Copula' if self.copula_spec(label) else 'Default'

    def copula_spec(self, label: str):
        """The copula's spec for a label; 'SNR' is the copula's <metabolite>_SNR (e.g. Cr_SNR)."""
        if label in self.copula:
            return self.copula[label]
        if label == 'SNR':
            return next((v for k, v in self.copula.items() if k.endswith('_SNR')), None)
        return None

    def basis(self) -> dict:
        return basis_info(self.cfg.get('PM_basis_set', ''))

    def carrier_MHz(self) -> float:
        return float(self.cfg.get('B0', 0) or 0) * GAMMA_1H

    @property
    def name(self) -> str:
        return self.path.name if self.path else 'untitled.json'

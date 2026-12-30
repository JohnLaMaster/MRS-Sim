"""
Metabolite T2 as a function of B0: the weighted meta-regression of Gudmundson et al. 2023 (Anal Biochem
676:115227, doi:10.1016/j.ab.2023.115227; notebook Analysis_03_T2_Analysis.ipynb in agudmundson/mrs-database, MIT).

The model, as in the notebook: weighted least squares (weights 1/SD^2) of min-max scaled T2 on

    scaled B0  + one indicator per metabolite (NAA_CH3 is the reference)
               + localization (PRESS or STEAM = 1, (semi-)LASER = 0) + human (1) + T2 filter (1)
               + WM (1) + GM (1)

using healthy / control / mid-aged in-vivo groups, PRESS, STEAM and (semi-)LASER, B0 < 15 T. The fit is
linear in B0, so T2 falls by the same number of ms per tesla for every metabolite.

The coefficients are refitted from the repository's raw tables at the synced commit (the database has
grown since the notebook's printed fit), so they differ somewhat from the published numbers. Rows with a
standard deviation of 0 (infinite weight) are left out. Predictions are only offered for metabolites with at
least MIN_POINTS values; the spread offered with them is the residual SD of human data, not a confidence
interval of the mean.
"""
import io
import json
import math
from pathlib import Path

import numpy as np

MIN_POINTS = 10
MAX_TESLA = 15.0
GROUPS = ('Healthy', 'Control', 'Mid-Aged')
REFERENCE_MET = 'NAA_CH3'
MODEL_METS = ('NAA_CH3', 'GPC', 'Cre_CH3', 'Lac', 'Tau', 'Glu', 'Myo', 'NAAG_CH3', 'Cre_CH2', 'Gly', 'Asp', 'Gln',
              'GSH', 'GABA')

# NMR-database abbreviation -> {moiety group (position digits removed): model metabolite}; '*': every moiety
DB_MAP = {
    'NAA': {'CH3': 'NAA_CH3'}, 'NAAG': {'CH3': 'NAAG_CH3'},
    'Cr': {'N(CH3)': 'Cre_CH3', 'CH2': 'Cre_CH2'}, 'PCr': {'N(CH3)': 'Cre_CH3', 'CH2': 'Cre_CH2'},
    'GPC': {'N(CH3)3': 'GPC'}, 'PCh': {'N(CH3)3': 'GPC'}, 'Ch': {'N(CH3)3': 'GPC'},
    'mI': {'*': 'Myo'}, 'Glu': {'*': 'Glu'}, 'Gln': {'*': 'Gln'}, 'Tau': {'*': 'Tau'}, 'GSH': {'*': 'GSH'},
    'GABA': {'*': 'GABA'}, 'Asp': {'*': 'Asp'}, 'Gly': {'*': 'Gly'}, 'Lac': {'*': 'Lac'},
}


def _plain(s: str) -> str:
    """'²CH₃' -> 'CH3', 'N(CH₃)₃' -> 'N(CH3)3'."""
    import re
    import unicodedata
    return re.sub(r'^\d+', '', unicodedata.normalize('NFKC', s or '').replace(' ', ''))


def model_name(abbr: str, group: str):
    """The model metabolite for one moiety of a database metabolite, or None."""
    g = _plain(group)
    for test, name in (DB_MAP.get(abbr) or {}).items():
        if test == '*' or test == g:
            return name
    return None


def fit(refs, vals, commit: str = None) -> dict:
    """refs, vals: References_T2.csv and Values_T2.csv (DataFrames). Returns the model as a dict."""
    import pandas as pd
    rows = []
    for met in sorted(set(vals.Name) - {'tCr', 'H2O', 'H2O_CSF', 'MM_General'}):
        v0 = vals[vals.Name == met]
        arts = set(v0.Reference)
        if len(arts) <= 2:
            continue
        for a in arts:
            r1, v1 = refs[refs.Reference == a], v0[v0.Reference == a]
            for i in r1.ID:
                r2, v2 = r1[r1.ID == i], v1[v1.ID == i]
                if len(v2) == 1:
                    sd = float(v2.StdDev.values[0])
                    rows.append({'met': met, 'tesla': float(r2.Tesla.values[0]), 'group': r2.Group.values[0],
                                 'acq': r2.Acq_Type.values[0], 'subject': v2.Subject.values[0],
                                 'local': str(r2.Localization.values[0]), 'tissue': str(r2.Tissue.values[0]),
                                 'filter': r2.T2_Filter.values[0], 't2': float(v2.T2.values[0]), 'sd': sd})
    s = pd.DataFrame(rows)
    s = s[s.group.isin(GROUPS) & (s.subject != 'Phantom') & (s.acq == 'In Vivo')]
    s = s[s.local.isin(['PRESS', 'STEAM']) | s.local.str.contains('LASER')]
    tmin, tmax, ymin, ymax = s.tesla.min(), s.tesla.max(), s.t2.min(), s.t2.max()   # scaling, as in the notebook
    s = s[s.met.isin(MODEL_METS) & (s.tesla < MAX_TESLA) & (s.sd > 0)]
    cols = ['const', 'tesla'] + [m for m in MODEL_METS if m != REFERENCE_MET] + ['local', 'human', 'filter', 'WM', 'GM']
    X = np.column_stack([np.ones(len(s)), (s.tesla - tmin) / (tmax - tmin)]
                        + [(s.met == m).astype(float) for m in MODEL_METS if m != REFERENCE_MET]
                        + [s.local.isin(['PRESS', 'STEAM']).astype(float), (s.subject == 'Human').astype(float),
                           (s['filter'].fillna('0').astype(str) != '0').astype(float), (s.tissue == 'WM').astype(float),
                           (s.tissue == 'GM').astype(float)])
    y = ((s.t2 - ymin) / (ymax - ymin)).values
    w = np.sqrt(1.0 / s.sd.values ** 2)
    beta = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
    res = (y - X @ beta) * (ymax - ymin)
    human = (s.subject == 'Human').values
    return {'source': 'Gudmundson et al. 2023, Analysis_03_T2_Analysis.ipynb (refitted)',
            'doi': '10.1016/j.ab.2023.115227', 'commit': commit,
            'scaling': {'tesla_min': float(tmin), 'tesla_max': float(tmax), 't2_min_ms': float(ymin),
                        't2_max_ms': float(ymax)},
            'coef': dict(zip(cols, map(float, beta))),
            'points': {m: int((s.met == m).sum()) for m in MODEL_METS},
            'tesla_range': [float(s.tesla.min()), float(s.tesla.max())],
            'residual_sd_ms': float(res[human].std()), 'n': int(len(s))}


def fit_bytes(refs_csv: bytes, vals_csv: bytes, commit: str = None) -> dict:
    import pandas as pd
    return fit(pd.read_csv(io.BytesIO(refs_csv), encoding='latin'),
               pd.read_csv(io.BytesIO(vals_csv), encoding='latin'), commit)


def predict(model: dict, met: str, b0: float, localization: str = 'PRESS', tissue: str = None):
    """(T2 in ms, residual SD in ms, number of points) for a human in-vivo voxel, or None."""
    if not model or met not in model['coef'] and met != REFERENCE_MET:
        return None
    n = model['points'].get(met, 0)
    if n < MIN_POINTS:
        return None
    c, sc = model['coef'], model['scaling']
    laser = 'laser' in (localization or '').lower()
    x = (c['const'] + c['tesla'] * (b0 - sc['tesla_min']) / (sc['tesla_max'] - sc['tesla_min'])
         + c.get(met, 0.0) + c['local'] * (0.0 if laser else 1.0) + c['human']
         + (c['WM'] if tissue == 'WM' else 0.0) + (c['GM'] if tissue == 'GM' else 0.0))
    t2 = sc['t2_min_ms'] + x * (sc['t2_max_ms'] - sc['t2_min_ms'])
    return (t2, model['residual_sd_ms'], n) if math.isfinite(t2) and t2 > 0 else None


def slope_ms_per_T(model: dict) -> float:
    """dT2/dB0 in ms per tesla (one slope for every metabolite: the model is linear in B0)."""
    c, sc = model['coef'], model['scaling']
    return c['tesla'] * (sc['t2_max_ms'] - sc['t2_min_ms']) / (sc['tesla_max'] - sc['tesla_min'])


def load(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None

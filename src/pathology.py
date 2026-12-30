"""
Pathology concentration ratios and healthy reference values from Gudmundson et al. 2023,
"Meta-analysis and open-source database for in vivo brain MRS in health and disease",
Anal Biochem 676:115227 (doi:10.1016/j.ab.2023.115227); data: github.com/agudmundson/mrs-database (MIT).

The database holds concentrations only. The ratios are derived from it the way the paper does
(Analysis_02_Control_Group.ipynb, supp_functions.py):

1. every clinical group that names its matched control group gives, per metabolite and per unit system
   (/tCr, institutional units, mM), the ratio of means r = clinical / control and the variance of ln r,
   (sd1/u1)^2/n1 + (sd2/u2)^2/n2 (Friedrich 2008, doi:10.1186/1471-2288-8-32); weight = 1 / variance;
2. per pathology and metabolite with more than 2 such comparisons the ratios are pooled: fixed effect for up
   to 8 comparisons, DerSimonian-Laird random effects above that (Borenstein 2009/2010);
3. the paper pools composite and component reports together: tNAA with NAA, tCr with "Cre", tCho with
   "GPC", Glx with Glu.

``comparisons()`` rebuilds step 1 from the raw CSVs; ``pool()`` is step 2. Together they reproduce the
published Results_Concentration_Clinical.csv (checked at every sync). ``ratio(..., method='component')``
pools only the comparisons that report the component itself (NAA without tNAA, Glu without Glx) where
there are enough, which the published table cannot give.

Command line:  python -m src.pathology --sync      (download, rebuild, verify)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DIR = REPO / 'Database' / 'gudmundson2023'
GITHUB = 'agudmundson/mrs-database'
BRANCH = 'main'
DOI = '10.1016/j.ab.2023.115227'
FILES = {  # repository path -> snapshot file
    'Results/Results_Concentration_Clinical.csv': 'clinical_published.csv',
    'Results/Results_Healthy_All_Groups.csv': 'healthy.csv',
    'LICENSE': 'LICENSE',
}
RAW = ['References_Concentrations.csv', 'Values_Concentrations.csv']   # only used to build comparisons.csv
RAW_T2 = ['References_T2.csv', 'Values_T2.csv']   # only used to fit the T2-B0 model (src/t2_model.py)

# Display names of the paper's group labels
GROUP_NAMES = {
    'Diabetes1': 'Type 1 diabetes', 'TBI': 'Traumatic brain injury', 'Perinatal_Complications': 'Perinatal complications',
    'APOE4': 'APOE4 carriers', 'MCI': 'Mild cognitive impairment', 'Bipolar': 'Bipolar disorder',
    "Parkinson's": "Parkinson's disease", 'Personality Disorder': 'Personality disorder',
    'Multiple Sclerosis': 'Multiple sclerosis', 'Essential Tremor': 'Essential tremor',
}
HEALTHY_GROUPS = {'Norm': 'Adults', 'Inft': 'Infants', 'Adol': 'Adolescents', 'Aged': 'Older adults'}

# Composite groups of the paper -> database metabolites (abbreviations of the NMR database sheet).
# The paper pools a composite with one component; that pooled ratio applies to every member.
COMPOSITES = {'tNAA': ['NAA'], 'tCr': ['Cr', 'PCr'], 'tCho': ['GPC', 'PCh', 'Ch'], 'Glx': ['Glu']}
POOLED_WITH = {'tNAA': 'NAA', 'tCr': 'Cre', 'tCho': 'GPC', 'Glx': 'Glu'}   # as in the paper
RENAME = {'Myo': 'm-Ins', 'Scy': 's-Ins'}                                    # paper name -> database name
# Components the raw database reports unambiguously on their own (used by method='component').
# "Cre" and "GPC" are not: many fits report Cr+PCr or GPC+PCh under these names.
# PCh (also spelled PCho in the database) is listed for completeness; too few reports to pool so far.
COMPONENT_OWN = {'NAA': ['NAA'], 'Glu': ['Glu'], 'PCh': ['PCh', 'PCho']}
# Healthy values: database metabolite -> paper name (as reported; Cre and GPC may include PCr / PCh)
HEALTHY_NAME = {'NAA': 'NAA', 'NAAG': 'NAAG', 'Glu': 'Glu', 'Gln': 'Gln', 'GABA': 'GABA', 'GSH': 'GSH',
                'Asp': 'Asp', 'Asc': 'Asc', 'Gly': 'Gly', 'Lac': 'Lac', 'Tau': 'Tau', 'm-Ins': 'Myo',
                's-Ins': 'Scy', 'Cr': 'Cre', 'GPC': 'GPC'}
MIN_COMPARISONS = 3   # the paper pools only with more than 2


# ------------------------------------------------------------------------------------------- derivation

def comparisons(references: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    """One row per (clinical group, its control, metabolite, unit system): ratio of means and weight."""
    R = references.copy()
    R['Complete'] = R['Complete'].fillna('0').replace('X', '1').astype(int)
    R['Control_ID'] = R['Control_ID'].astype(str)
    R = R.fillna(0)
    R = R[R.Complete == 1]
    C = values.copy()
    C['ID'] = C['ID'].astype(int)
    C = C.fillna(0)
    C['Name'] = C['Name'].astype(str)
    units = {'Cr': ('tCr_u', 'tCr_std'), 'IU': ('IU_u', 'IU_std'), 'mM': ('mM_u', 'mM_std')}
    rows = []
    for ref in sorted(set(R.Reference)):
        if ref == '2021_coughlin_26':   # duplicate of the 2020 Coughlin article (as in the paper)
            continue
        vr = C[C.Reference.str.contains(ref, regex=False)]
        rr = R[R.Reference.str.contains(ref, regex=False)]
        for _, e in rr[~rr.Control_ID.str.contains('No Control')].iterrows():
            for cid in str(e.Control_ID).replace(' ', '').split(','):
                ctl = rr[rr.ID == int(float(cid))]
                if ctl.empty:
                    continue
                ctl = ctl.iloc[0]
                ve, vc = vr[vr.ID == int(e.ID)], vr[vr.ID == int(float(cid))]
                n1 = np.float64(e.N_Total if int(e.N_Exclusions) == 0 else e.N_Exclusions)
                n2 = np.float64(ctl.N_Total if int(ctl.N_Exclusions) == 0 else ctl.N_Exclusions)
                for m in sorted(set(ve.Name) & set(vc.Name)):
                    a, b = ve[ve.Name == m].iloc[0], vc[vc.Name == m].iloc[0]
                    for unit, (u, s) in units.items():
                        u1, u2, s1, s2 = (np.float64(float(x)) for x in (a[u], b[u], a[s], b[s]))
                        with np.errstate(all='ignore'):
                            r = u1 / u2
                            w = 1 / ((s1 / u1) ** 2 / n1 + (s2 / u2) ** 2 / n2)
                        if r > .001:
                            rows.append({'reference': ref, 'group': str(e.Group).replace('Parkinsonâ\x80\x99s', "Parkinson's"),
                                         'metabolite': m.strip(), 'unit': unit, 'ratio': float(r), 'weight': float(w)})
    return pd.DataFrame(rows)


def _fixed(T, W):
    m = np.sum(T * W) / np.sum(W)
    se = math.sqrt(1 / np.sum(W)) if np.sum(W) > 0 else float('nan')
    return m, m - 1.96 * se, m + 1.96 * se


def _random(T, W):
    Q = np.sum(T ** 2 * W) - np.sum(T * W) ** 2 / np.sum(W)
    C = np.sum(W) - np.sum(W ** 2) / np.sum(W)
    tau2 = (Q - (len(T) - 1)) / C
    return _fixed(T, 1 / (1 / W + tau2))


def pool(df: pd.DataFrame):
    """(ratio, CI low, CI high, comparisons, 'Fixed'|'Random') as the paper pools, or None (< 3 comparisons)."""
    T, W = df['ratio'].to_numpy(float), df['weight'].to_numpy(float)
    if len(T) < MIN_COMPARISONS:
        return None
    with np.errstate(all='ignore'):
        f, r = _fixed(T, W), _random(T, W)
    use, eff = (r, 'Random') if abs(r[0]) > 1e-4 and not np.isnan(np.mean(r)) else (f, 'Fixed')
    if len(T) <= 8 or r[0] < 0:
        use, eff = f, 'Fixed'
    if np.isnan(np.mean(use)):
        return None
    return float(use[0]), float(use[1]), float(use[2]), int(len(T)), eff


# ------------------------------------------------------------------------------------------- snapshot

def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'MRS-Sim'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def build(source: dict, commit: str, log=print) -> dict:
    """Write the snapshot from {file name: bytes} of the repository; returns meta."""
    DIR.mkdir(parents=True, exist_ok=True)
    for path, name in FILES.items():
        (DIR / name).write_bytes(source[path])
    refs = pd.read_csv(io.BytesIO(source[RAW[0]]), encoding='latin')
    vals = pd.read_csv(io.BytesIO(source[RAW[1]]), encoding='latin')
    comp = comparisons(refs, vals)
    comp.to_csv(DIR / 'comparisons.csv', index=False, float_format='%.10g')
    err = verify(comp, pd.read_csv(DIR / 'clinical_published.csv'))
    meta = {'repository': f'https://github.com/{GITHUB}', 'commit': commit, 'doi': DOI,
            'synced': time.strftime('%Y-%m-%d %H:%M'), 'comparisons': int(len(comp)),
            'published_rows': int(len(pd.read_csv(DIR / 'clinical_published.csv'))), 'max_abs_difference': err}
    if all(p in source for p in RAW_T2):   # JTL 30.12.26: T2 as a function of B0, refitted at this commit
        from . import t2_model
        model = t2_model.fit_bytes(source[RAW_T2[0]], source[RAW_T2[1]], commit)
        (DIR / 't2_model.json').write_text(json.dumps(model, indent=1))
        meta['t2_model_points'] = model['n']
        log(f'T2-B0 model refitted on {model["n"]} values')
    (DIR / 'meta.json').write_text(json.dumps(meta, indent=1))
    load.cache = None
    log(f'{len(comp)} comparisons; published ratios reproduced to {err:.1e}')
    return meta


def sync(log=print) -> dict:
    """Download the repository's current files and rebuild the snapshot."""
    commit = json.loads(_get(f'https://api.github.com/repos/{GITHUB}/commits/{BRANCH}'))['sha']
    src = {}
    for path in list(FILES) + RAW + RAW_T2:
        src[path] = _get(f'https://raw.githubusercontent.com/{GITHUB}/{commit}/{path}')
        log(f'downloaded {path}')
    return build(src, commit, log)


def verify(comp: pd.DataFrame, published: pd.DataFrame) -> float:
    """Largest |difference| between the rebuilt and the published pooled ratios."""
    worst = 0.0
    for _, p in published.iterrows():
        names = [p.Metabolite] + ([POOLED_WITH[p.Metabolite]] if p.Metabolite in POOLED_WITH else [])
        r = pool(comp[(comp.group == p.Groups) & comp.metabolite.isin(names)])
        worst = max(worst, abs(r[0] - p.Mean) if r else math.inf)
    return worst


def load() -> dict:
    stamp = (DIR / 'meta.json').stat().st_mtime if (DIR / 'meta.json').exists() else None
    if getattr(load, 'cache', None) and load.cache[0] == stamp:
        return load.cache[1]
    if stamp is None:
        data = {'meta': {}, 'published': pd.DataFrame(), 'healthy': pd.DataFrame(), 'comparisons': pd.DataFrame()}
    else:
        data = {'meta': json.loads((DIR / 'meta.json').read_text()),
                'published': pd.read_csv(DIR / 'clinical_published.csv', index_col=0),
                'healthy': pd.read_csv(DIR / 'healthy.csv', index_col=0),
                'comparisons': pd.read_csv(DIR / 'comparisons.csv')}
    load.cache = (stamp, data)
    return data


load.cache = None


# ------------------------------------------------------------------------------------------- queries

def pathologies() -> list:
    """[(paper label, display name, metabolites reported, of those with a 95 % CI excluding 1)], by name."""
    pub = load()['published']
    out = []
    for g, df in pub.groupby('Groups', sort=False):
        sig = int(((df.CI_Low > 1) | (df.CI_High < 1)).sum())
        out.append((g, GROUP_NAMES.get(g, g.replace('_', ' ')), len(df), sig))
    return sorted(out, key=lambda x: x[1].lower())


def _db_members(paper_name: str) -> list:
    return COMPOSITES.get(paper_name, [RENAME.get(paper_name, paper_name)])


def ratios(group: str, method: str = 'published') -> dict:
    """{database abbreviation: {ratio, lo, hi, n, effect, source, how}} for one pathology.
    method 'published': the paper's table (a composite's ratio for each member, a member's own ratio where the
    paper has one, e.g. NAAG, Gln); 'component': as published, but NAA and Glu pooled from the comparisons that
    report them on their own, when there are at least 3."""
    d = load()
    pub = d['published'][d['published'].Groups == group]
    out = {}
    # composites first, so that a member with its own published row (NAAG, Gln) keeps its own ratio
    for _, p in sorted(pub.iterrows(), key=lambda x: x[1].Metabolite not in COMPOSITES):
        how = f'{p.Metabolite} pooled with {POOLED_WITH[p.Metabolite]}' if p.Metabolite in COMPOSITES else 'own'
        for m in _db_members(p.Metabolite):
            out[m] = {'ratio': float(p.Mean), 'lo': float(p.CI_Low), 'hi': float(p.CI_High), 'n': int(p.N),
                      'effect': p.Effect, 'source': p.Metabolite, 'how': how}
    if method == 'component':
        comp = d['comparisons']
        for m, names in COMPONENT_OWN.items():
            r = pool(comp[(comp.group == group) & comp.metabolite.isin(names)])
            if r:
                out[m] = {'ratio': r[0], 'lo': r[1], 'hi': r[2], 'n': r[3], 'effect': r[4], 'source': names[0],
                          'how': f'{names[0]} reports only (recomputed)'}
    return out


def healthy(age_group: str = 'Norm', spread: str = 'sd') -> dict:
    """{database abbreviation: (low, high, mean, paper name, comparisons)} in institutional units (≈ mM).
    spread: 'sd' mean ± SD, '2sd' mean ± 2 SD, 'ci' the 95 % CI of the mean."""
    h = load()['healthy']
    h = h[(h.Groups == age_group) & (h.Units == 'IU')]
    out = {}
    for m, name in HEALTHY_NAME.items():
        row = h[h.Metabolite == name]
        if row.empty:
            continue
        r = row.iloc[0]
        if spread == 'ci':
            lo, hi = r.CI_Low, r.CI_High
        else:
            k = 2.0 if spread == '2sd' else 1.0
            lo, hi = r.Mean - k * r.StdDev, r.Mean + k * r.StdDev
        out[m] = (max(float(lo), 0.0), float(hi), float(r.Mean), name, int(r.N))
    return out


def scale(lo: float, hi: float, r: dict, by: str = 'mean') -> tuple:
    """A healthy range scaled by a pathology ratio: by the mean ratio, or 'ci' (low × CI low, high × CI high)."""
    if by == 'ci':
        return lo * r['lo'], hi * r['hi']
    return lo * r['ratio'], hi * r['ratio']


def significant(r: dict) -> bool:
    return r['lo'] > 1 or r['hi'] < 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--sync', action='store_true', help='download the repository and rebuild the snapshot')
    ap.add_argument('--from-dir', help='rebuild from a local clone instead (its HEAD commit is recorded)')
    a = ap.parse_args()
    if a.from_dir:
        import subprocess
        root = Path(a.from_dir)
        commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        build({p: (root / p).read_bytes() for p in list(FILES) + RAW + RAW_T2 if (root / p).exists()}, commit)
    elif a.sync:
        sync()
    m = load()['meta']
    print(json.dumps(m, indent=1))


if __name__ == '__main__':
    main()

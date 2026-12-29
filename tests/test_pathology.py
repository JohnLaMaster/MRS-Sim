"""Gudmundson 2023 pathology ratios (src/pathology.py) against the snapshot in Database/gudmundson2023."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import pathology as pa  # noqa: E402

pytestmark = pytest.mark.skipif(not (pa.DIR / 'meta.json').exists(), reason='no Gudmundson snapshot')


def test_reproduces_published_table():
    d = pa.load()
    assert pa.verify(d['comparisons'], d['published']) < 1e-6   # comparisons.csv stores rounded floats; from the raw tables it is ~1e-14


def test_composites_and_own_rows():
    r = pa.ratios('Dementia')
    assert r['NAA']['source'] == 'tNAA' and r['NAA']['ratio'] == pytest.approx(0.863, abs=1e-3)
    assert r['NAAG']['source'] == 'NAAG'          # its own row, not the tNAA ratio
    assert r['Gln']['source'] == 'Gln' and r['Glu']['source'] == 'Glx'
    assert r['Cr']['source'] == r['PCr']['source'] == 'tCr'
    c = pa.ratios('Dementia', 'component')
    assert c['NAA']['source'] == 'NAA' and c['NAA']['ratio'] == pytest.approx(0.862, abs=1e-3)
    assert c['NAAG'] == r['NAAG']


def test_healthy_and_scale():
    h = pa.healthy('Norm')
    lo, hi, mean, name, n = h['NAA']
    assert lo < mean < hi and name == 'NAA'
    assert h['m-Ins'][3] == 'Myo'
    ci = pa.healthy('Norm', 'ci')['NAA']
    assert lo < ci[0] < ci[1] < hi
    r = {'ratio': 0.8, 'lo': 0.7, 'hi': 0.9}
    assert pa.scale(10, 20, r) == pytest.approx((8, 16))
    assert pa.scale(10, 20, r, 'ci') == pytest.approx((7, 18))
    assert pa.significant(r) and not pa.significant({'lo': 0.9, 'hi': 1.1})


def test_pathologies():
    p = pa.pathologies()
    assert len(p) == 25 and any(x[0] == 'Dementia' for x in p)


def test_names_map_to_basis_components():
    from src import database as db
    mets = {m['abbr']: m for m in db.load()['metabolites']}
    for comps, abbr, want in ((['fCho', 'GPC'], 'Ch', 'fCho'), (['Cho'], 'Ch', 'Cho'), (['PCho'], 'PCh', 'PCho'),
                              (['mI'], 'm-Ins', 'mI'), (['sI'], 's-Ins', 'sI'), (['twohg'], '2HG', 'twohg'),
                              (['glycerol'], 'Glyce', 'glycerol'), (['Gly'], 'Gly', 'Gly')):
        assert db.mrssim_name(mets[abbr], comps) == want, (abbr, comps)
    assert db.mrssim_name(mets['Glyce'], ['Gly']) != 'Gly'     # glycerol is not glycine
    used = set(sum(pa.COMPOSITES.values(), [])) | set(pa.RENAME.values()) | set(pa.HEALTHY_NAME) | set(pa.COMPONENT_OWN)
    assert used <= set(mets)

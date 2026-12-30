"""T2 as a function of B0 (src/t2_model.py), from the refitted Gudmundson 2023 model in the snapshot."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import t2_model  # noqa: E402

MODEL = t2_model.load(REPO / 'Database' / 'gudmundson2023' / 't2_model.json')
pytestmark = pytest.mark.skipif(MODEL is None, reason='no T2 model in the Gudmundson snapshot')


def test_t2_falls_with_b0_and_is_plausible_at_3t():
    t15, t3, t7 = (t2_model.predict(MODEL, 'NAA_CH3', b)[0] for b in (1.5, 3.0, 7.0))
    assert t15 > t3 > t7
    assert 180 < t3 < 330                       # NAA CH3 at 3 T, human, PRESS
    assert t2_model.predict(MODEL, 'Cre_CH3', 3.0)[0] < t3


def test_sparse_metabolites_are_not_offered():
    assert MODEL['points']['GABA'] < t2_model.MIN_POINTS
    assert t2_model.predict(MODEL, 'GABA', 3.0) is None


def test_database_moieties_map_to_model_metabolites():
    assert t2_model.model_name('NAA', '²CH₃') == 'NAA_CH3'
    assert t2_model.model_name('NAA', '³CH₂') is None
    assert t2_model.model_name('Cr', 'N(CH₃)') == 'Cre_CH3'
    assert t2_model.model_name('PCr', '²CH₂') == 'Cre_CH2'
    assert t2_model.model_name('PCh', 'N(CH₃)₃') == 'GPC'
    assert t2_model.model_name('mI', '¹CH') == 'Myo'


def test_localization():
    press = t2_model.predict(MODEL, 'NAA_CH3', 3.0, 'PRESS')[0]
    laser = t2_model.predict(MODEL, 'NAA_CH3', 3.0, 'sLASER')[0]
    assert laser != press

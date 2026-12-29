"""Non-negative mixtures (src/distributions.py) and the fitter shim (src/fitter_custom.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distributions import CUSTOM, default_spec, is_known, resolve, truncnorm_gamma, uniform_gamma  # noqa: E402

CASES = [(truncnorm_gamma, (0.85, 10.0, 2.0, 2.0, 2.5)), (uniform_gamma, (0.9, 4.0, 12.0, 2.0, 1.0))]


@pytest.mark.parametrize('dist, p', CASES)
def test_density_cdf_ppf_moments(dist, p):
    fz = dist(*p)
    assert integrate.quad(fz.pdf, 0, 80, limit=200, points=[p[1], p[2]])[0] == pytest.approx(1, abs=1e-6)
    assert fz.pdf(0.0) == 0 and fz.pdf(-1.0) == 0 and fz.cdf(0.0) == 0
    q = np.linspace(0.001, 0.999, 50)
    assert np.abs(fz.cdf(fz.ppf(q)) - q).max() < 1e-9
    x = fz.rvs(200_000, random_state=np.random.default_rng(0))
    assert x.min() > 0
    assert x.mean() == pytest.approx(fz.mean(), rel=0.01) and x.var() == pytest.approx(fz.var(), rel=0.02)
    assert stats.kstest(x[:5000], fz.cdf).pvalue > 0.01


@pytest.mark.parametrize('dist, p', CASES)
def test_fit_recovers_parameters(dist, p):
    x = dist(*p).rvs(10_000, random_state=np.random.default_rng(1))
    est = dist.fit(x)
    assert est[-2:] == (0.0, 1.0)
    assert np.allclose(est[:5], p, rtol=0.12), est


def test_fixed_shapes():
    x = uniform_gamma(0.9, 4.0, 12.0, 2.0, 1.0).rvs(5000, random_state=np.random.default_rng(2))
    est = uniform_gamma.fit(x, flo=4.0, fhi=12.0)
    assert est[1:3] == (4.0, 12.0) and est[0] == pytest.approx(0.9, abs=0.02)


def test_resolve_and_defaults():
    assert resolve('gamma') is stats.gamma and resolve('truncnorm_gamma') is truncnorm_gamma
    assert is_known('uniform_gamma') and is_known('norm') and not is_known('nonsense')
    with pytest.raises(ValueError):
        resolve('nonsense')
    for name in CUSTOM:
        spec = default_spec(name, 8.0)
        assert resolve(name)(**spec[name]).median() == pytest.approx(8.0, rel=0.25)


def test_engine_and_copula_marginals():
    from src.engine import _draw
    x = _draw({'truncnorm_gamma': {'w': 0.85, 'mu': 10, 'sigma': 2, 'k': 2, 'theta': 2.5, 'loc': 0, 'scale': 1}}, 1000)
    assert x.shape == (1000,) and x.min() > 0


def test_fitter_ranks_the_mixture_first():
    from src.fitter_custom import Fitter
    x = truncnorm_gamma(0.85, 10.0, 2.0, 2.0, 2.5).rvs(5000, random_state=np.random.default_rng(3))
    f = Fitter(x, distributions=['gamma', 'lognorm', 'truncnorm', 'truncnorm_gamma'], timeout=60)
    f.fit()   # joblib worker processes
    assert f.summary(plot=False, method='aic').index[0] == 'truncnorm_gamma'
    best = f.get_best('aic')['truncnorm_gamma']
    assert best['w'] == pytest.approx(0.85, abs=0.05) and best['loc'] == 0
    # AIC counts the 5 free parameters, not the fixed loc and scale
    ll = np.sum(truncnorm_gamma.logpdf(x, *f.fitted_param['truncnorm_gamma']))
    assert f.df_errors.loc['truncnorm_gamma', 'aic'] == pytest.approx(2 * 5 - 2 * ll)

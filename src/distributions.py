"""Non-negative two-component distributions for MRS parameters, and the name lookup used everywhere a
distribution spec ({name: {kwargs}}) is turned into a distribution.

    truncnorm_gamma   w * N>0(mu, sigma) + (1 - w) * Gamma(k, theta)
                      a positive-truncated normal bulk around a physiological mean with a smooth low tail
    uniform_gamma     w * U(lo, hi) + (1 - w) * Gamma(k, theta)
                      a reference range covered uniformly plus a smooth sub-physiological tail

Both have support x > 0, loc = 0 and scale = 1 (fixed), and k > 1, so the density goes to 0 at x = 0 through
the gamma component (the truncated normal part still has density at 0 unless mu >> sigma). They are ordinary
scipy.stats.rv_continuous distributions with their own maximum-likelihood fit(), a vectorised ppf (for the
Gaussian copula) and direct sampling.

resolve(name) returns one of these by name, else scipy.stats.<name>. src/fitter_custom.py lets the fitter
package fit them alongside the scipy distributions.
"""
from __future__ import annotations

import numpy as np
import scipy.stats
from scipy import optimize, special, stats

__all__ = ['truncnorm_gamma', 'uniform_gamma', 'CUSTOM', 'resolve', 'is_known', 'default_spec', 'param_names']


# Component densities written with scipy.special: frozen scipy.stats objects (truncnorm especially) cost far
# more per call, and fit() evaluates the likelihood thousands of times.
def _gamma_logpdf(x, k, theta):
    with np.errstate(divide='ignore', invalid='ignore'):
        v = special.xlogy(k - 1, x) - x / theta - special.gammaln(k) - k * np.log(theta)
    return np.where(x > 0, v, -np.inf)


def _gamma_cdf(x, k, theta):
    return special.gammainc(k, np.maximum(x, 0) / theta)


def _gamma_ppf(q, k, theta):
    return special.gammaincinv(k, q) * theta


class _Mixture(stats.rv_continuous):
    """Common parts: a two-component mixture 'w * bulk + (1 - w) * Gamma(k, theta)' on x > 0, with
    loc = 0, scale = 1 fixed, fitted by maximum likelihood (Nelder–Mead on unconstrained parameters,
    several starts: mixtures have local optima). Subclasses give the bulk's logpdf, cdf, ppf, rvs, mean and
    variance, the check of its two parameters, a start and the map from unconstrained values."""
    n_free_params = 5          # for AIC / BIC: loc and scale are fixed, not fitted
    _starts = (0.95, 0.8, 0.6)

    def _argcheck(self, w, b1, b2, k, theta):
        return (w >= 0) & (w <= 1) & (k > 0) & (theta > 0) & self._bulk_ok(b1, b2)

    def _logpdf(self, x, w, b1, b2, k, theta):
        with np.errstate(divide='ignore'):
            return np.logaddexp(np.log(w) + self._b_logpdf(x, b1, b2),
                                np.log1p(-w) + _gamma_logpdf(x, k, theta))

    def _pdf(self, x, w, b1, b2, k, theta):
        return np.exp(self._logpdf(x, w, b1, b2, k, theta))

    def _cdf(self, x, w, b1, b2, k, theta):
        return w * self._b_cdf(x, b1, b2) + (1 - w) * _gamma_cdf(x, k, theta)

    def _ppf(self, q, w, b1, b2, k, theta):
        """Bisection, vectorised: the mixture's quantile lies between the components' quantiles."""
        q, w, b1, b2, k, theta = np.broadcast_arrays(q, w, b1, b2, k, theta)
        qa, qb = self._b_ppf(q, b1, b2), _gamma_ppf(q, k, theta)
        lo, hi = np.minimum(qa, qb), np.maximum(qa, qb)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self._cdf(mid, w, b1, b2, k, theta) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def _rvs(self, w, b1, b2, k, theta, size=None, random_state=None):
        rs = random_state
        bulk = self._b_ppf(rs.uniform(size=size), b1, b2)
        tail = rs.gamma(k, theta, size=size)
        return np.where(rs.uniform(size=size) < w, bulk, tail)

    def _stats(self, w, b1, b2, k, theta):
        mb, vb = self._b_mv(b1, b2)
        mt, vt = k * theta, k * theta ** 2
        m = w * mb + (1 - w) * mt
        v = w * (vb + mb ** 2) + (1 - w) * (vt + mt ** 2) - m ** 2
        return m, v, None, None

    # ------------------------------------------------------------------ fit
    def fit(self, data, *args, **kwds):
        """Maximum likelihood; returns (w, b1, b2, k, theta, loc=0, scale=1). Keep a shape fixed with
        f<name>=value (e.g. flo=2.0, fhi=12.0), as scipy's fit does. Values <= 0 are ignored."""
        x = np.asarray(data, dtype=float).ravel()
        x = x[np.isfinite(x) & (x > 0)]
        if x.size < 5:
            raise ValueError(f'{self.name}: needs at least 5 positive values')
        names = self.shapes.replace(' ', '').split(',')
        fixed = {i: float(kwds.pop('f' + n)) for i, n in enumerate(names) if 'f' + n in kwds}

        def natural(p):
            b1, b2 = self._from(p[1], p[2])
            par = [special.expit(p[0]), b1, b2, 1 + np.exp(p[3]), np.exp(p[4])]   # k > 1: gamma pdf(0) = 0
            for i, v in fixed.items():
                par[i] = v
            return par

        def nll(p):
            par = natural(p)
            if not np.all(self._argcheck(*par)):
                return 1e300
            v = self._logpdf(x, *par)
            return -np.sum(v) if np.all(np.isfinite(v)) else 1e300

        best = None
        for w0 in self._starts:
            p0 = [special.logit(w0), *self._init(x, w0), 0.0, np.log(max(0.25 * np.median(x), 1e-12))]
            with np.errstate(all='ignore'):
                r = optimize.minimize(nll, p0, method='Nelder-Mead',
                                      options={'maxiter': 3000, 'xatol': 1e-5, 'fatol': 1e-7})
            if best is None or r.fun < best.fun:
                best = r
        for _ in range(5):   # restart from the best point until it stops improving (Nelder–Mead stalls,
            with np.errstate(all='ignore'):   # especially on the uniform's edges, where the likelihood has kinks)
                r = optimize.minimize(nll, best.x, method='Nelder-Mead',
                                      options={'maxiter': 3000, 'xatol': 1e-6, 'fatol': 1e-8})
            improved = best.fun - r.fun
            if r.fun < best.fun:
                best = r
            if improved < 1e-6:
                break
        return (*(float(v) for v in natural(best.x)), 0.0, 1.0)


class _TruncNormGamma(_Mixture):
    """w * N>0(mu, sigma) + (1 - w) * Gamma(k, theta), x > 0."""
    @staticmethod
    def _bulk_ok(mu, sigma):
        return (sigma > 0) & np.isfinite(mu)

    @staticmethod
    def _b_logpdf(x, mu, sigma):
        z = (x - mu) / sigma
        v = -0.5 * z * z - 0.5 * np.log(2 * np.pi) - np.log(sigma) - special.log_ndtr(mu / sigma)
        return np.where(x > 0, v, -np.inf)

    @staticmethod
    def _b_cdf(x, mu, sigma):
        lo = special.ndtr(-mu / sigma)
        return np.clip((special.ndtr((np.maximum(x, 0) - mu) / sigma) - lo) / (1 - lo), 0, 1)

    @staticmethod
    def _b_ppf(q, mu, sigma):
        lo = special.ndtr(-mu / sigma)
        return np.maximum(mu + sigma * special.ndtri(lo + q * (1 - lo)), 0.0)

    @staticmethod
    def _b_mv(mu, sigma):
        a = -mu / sigma
        lam = np.exp(stats.norm.logpdf(a) - special.log_ndtr(-a))   # inverse Mills ratio
        return mu + sigma * lam, sigma ** 2 * (1 + a * lam - lam ** 2)

    @staticmethod
    def _init(x, w0):
        q = np.quantile(x, [0.25, 0.5, 0.75])
        return q[1], np.log(max((q[2] - q[0]) / 1.349, 1e-12))   # robust centre and spread

    @staticmethod
    def _from(a, b):
        return a, np.exp(b)


class _UniformGamma(_Mixture):
    """w * U(lo, hi) + (1 - w) * Gamma(k, theta), x > 0 (0 <= lo < hi)."""
    @staticmethod
    def _bulk_ok(lo, hi):
        return (lo >= 0) & (hi > lo)

    @staticmethod
    def _b_logpdf(x, lo, hi):
        return np.where((x >= lo) & (x <= hi), -np.log(hi - lo), -np.inf)

    @staticmethod
    def _b_cdf(x, lo, hi):
        return np.clip((x - lo) / (hi - lo), 0, 1)

    @staticmethod
    def _b_ppf(q, lo, hi):
        return lo + q * (hi - lo)

    @staticmethod
    def _b_mv(lo, hi):
        return (lo + hi) / 2, (hi - lo) ** 2 / 12

    @staticmethod
    def _init(x, w0):
        lo, hi = np.quantile(x, [1 - w0, 1.0])
        return np.log(max(lo, 1e-12)), np.log(max(hi - lo, 1e-12))

    @staticmethod
    def _from(a, b):
        lo = np.exp(a)
        return lo, lo + np.exp(b)


truncnorm_gamma = _TruncNormGamma(a=0.0, name='truncnorm_gamma', shapes='w, mu, sigma, k, theta')
uniform_gamma = _UniformGamma(a=0.0, name='uniform_gamma', shapes='w, lo, hi, k, theta')

CUSTOM = {d.name: d for d in (truncnorm_gamma, uniform_gamma)}


def resolve(name: str):
    """The distribution called name: an MRS-Sim one (CUSTOM), else scipy.stats.<name>."""
    if name in CUSTOM:
        return CUSTOM[name]
    dist = getattr(scipy.stats, name, None)
    if dist is None or not hasattr(dist, 'fit'):
        raise ValueError(f'Unknown distribution: {name}')
    return dist


def is_known(name: str) -> bool:
    return name in CUSTOM or hasattr(getattr(scipy.stats, name, None), 'fit')


def default_spec(name: str, like: float) -> dict:
    """Starting values of a CUSTOM distribution around a typical value (e.g. the median of the previous
    spec): the bulk centred on it, the gamma tail peaking near a quarter of it."""
    like = abs(float(like)) or 1.0
    if name == 'truncnorm_gamma':
        kw = {'w': 0.85, 'mu': like, 'sigma': 0.2 * like, 'k': 2.0, 'theta': 0.25 * like}
    elif name == 'uniform_gamma':
        kw = {'w': 0.9, 'lo': 0.6 * like, 'hi': 1.4 * like, 'k': 2.0, 'theta': 0.3 * like}
    else:
        raise ValueError(f'{name} is not an MRS-Sim distribution')
    return {name: {**kw, 'loc': 0.0, 'scale': 1.0}}


def param_names(name: str) -> list:
    dist = resolve(name)
    return ([s.strip() for s in dist.shapes.split(',')] if dist.shapes else []) + ['loc', 'scale']

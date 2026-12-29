"""fitter.Fitter that also fits the MRS-Sim distributions of src/distributions.py (CUSTOM) by name.

fitter (<= 1.8.1) looks every distribution up as scipy.stats.<name>, in its worker processes too. Until it
accepts distribution objects (https://github.com/cokelaer/fitter/issues/35), this subclass fits through a
module-level function (so worker processes import this module) that first registers CUSTOM under scipy.stats,
and counts only the free parameters of CUSTOM distributions in AIC / BIC (their loc and scale are fixed).
Remove this module once fitter supports distribution objects.
"""
import numpy as np
import pandas as pd
import scipy.stats

try:
    from .distributions import CUSTOM
except ImportError:   # run as a script with src/ on the path (findParamDist.py)
    from distributions import CUSTOM
from fitter import Fitter as _Fitter



def _register():
    for name, dist in CUSTOM.items():
        if getattr(scipy.stats, name, None) is not dist:
            setattr(scipy.stats, name, dist)


def _fit_one(distribution, data, x, y, timeout, verbose):
    _register()
    name, values = _Fitter._fit_single_distribution(distribution, data, x, y, timeout, verbose) \
        if 'verbose' in _Fitter._fit_single_distribution.__code__.co_varnames \
        else _Fitter._fit_single_distribution(distribution, data, x, y, timeout)
    if values is not None and distribution in CUSTOM:
        param, pdf, sq, aic, bic, kl, ks, ksp = values
        extra = len(param) - CUSTOM[distribution].n_free_params   # fixed loc / scale are not parameters
        values = (param, pdf, sq, aic - 2 * extra, bic - extra * np.log(len(data)), kl, ks, ksp)
    return name, values


class Fitter(_Fitter):
    """fitter.Fitter that also fits the distributions in CUSTOM by name."""

    def __init__(self, data, *args, **kwargs):
        _register()
        super().__init__(data, *args, **kwargs)

    def fit(self, progress=False, n_jobs=-1, max_workers=-1, prefer='processes'):
        from joblib import Parallel, delayed
        from fitter.fitter import tqdm_joblib
        with tqdm_joblib(desc=f'Fitting {len(self.distributions)} distributions', total=len(self.distributions),
                         disable=not progress):
            results = Parallel(n_jobs=max_workers, prefer=prefer)(
                delayed(_fit_one)(d, self._data, self.x, self.y, self.timeout, getattr(self, 'verbose', True))
                for d in self.distributions)
        keys = ('fitted_param', 'fitted_pdf', '_fitted_errors', '_aic', '_bic', '_kldiv', '_ks_stat', '_ks_pval')
        failed = (None, None, np.inf, np.inf, np.inf, np.inf, np.inf, 0.0)
        for name, values in results:
            for key, v, bad in zip(keys, values or failed, failed):
                if values is None and key in ('fitted_param', 'fitted_pdf'):
                    continue
                getattr(self, key)[name] = v if values is not None else bad
        self.df_errors = pd.DataFrame({'sumsquare_error': self._fitted_errors, 'aic': self._aic, 'bic': self._bic,
                                       'kl_div': self._kldiv, 'ks_statistic': self._ks_stat,
                                       'ks_pvalue': self._ks_pval})
        self.df_errors.sort_index(inplace=True)

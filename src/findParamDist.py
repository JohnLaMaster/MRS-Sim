import argparse
import copy
import json
import os
import sys
import glob

import numpy as np
import pandas as pd

from pathlib import Path
from collections import OrderedDict
from matplotlib.pyplot import close as plt_close
from matplotlib.pyplot import savefig as plt_savefig
from scipy.io import loadmat as ioloadmat, savemat as iosavemat
# from scipy.linalg import eigh
# from scipy import stats
# from copy import deepcopy, copy

from fitter import get_common_distributions
from fitter_custom import Fitter   # fitter.Fitter that also fits the mixtures of distributions.py
from distributions import CUSTOM as CUSTOM_DIST

from types import GeneratorType
from typing import Tuple, Optional

from aux.aux import calculate_copula_R
from osprey_units import write_units
from fitparams import read as read_fitparams, mrssim_columns
import ties as tie_mod

sys.path.append('../')


NONNEGATIVE_DIST = [
    "gamma", "lognorm", "weibull_min", "nakagami", "truncexpon", "truncnorm", "truncweibull_min",
    "expon", "chi2",
    "halfcauchy", "halflogistic", "halfnorm", "halfgennorm", #"beta"
    "truncnorm_gamma", "uniform_gamma",   # two-component mixtures with a smooth tail to 0 (distributions.py)
]


def get_distributions():
    """Every scipy.stats distribution that can be fitted, and the MRS-Sim ones."""
    from fitter import get_distributions as scipy_distributions
    return [d for d in scipy_distributions() if d not in CUSTOM_DIST] + list(CUSTOM_DIST)


_POOL = None   # process pool for the bootstrap repetitions (created on first use, reused for every variable)


def _quiet_fitter():
    """fitter logs one INFO line per distribution and fit (millions of lines with bootstrapping)."""
    import logging
    logging.getLogger('fitter').setLevel(logging.ERROR)   # fitter >= 1.8.1 logs with the standard library
    try:
        from loguru import logger                          # older versions with loguru
        logger.disable('fitter')
    except Exception:  # noqa: BLE001
        pass


def _bootstrap_scores(job):
    """One bootstrap repetition in a worker: fit every candidate to one resample (serially: the
    parallelism is across repetitions) and return its goodness-of-fit scores."""
    sample, dist, timeout, metric = job
    _quiet_fitter()
    fb = Fitter(data=sample, distributions=dist, timeout=timeout)
    fb.fit(progress=False, max_workers=1)
    return fb.df_errors[metric].reindex(dist)


def _pool(workers):
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=workers, initializer=_quiet_fitter)
        import atexit
        atexit.register(_POOL.shutdown)   # avoids a traceback from the pool's weakref at interpreter exit
    return _POOL


def loadParams(parameters_path: Optional[str | list | None], spectrum: Optional[str] = None) -> Tuple:
    '''
    Load mrs-fitparams files (or Osprey's older osp_exportParams files); spectrum picks one fitted
    spectrum (metab, diff1, ...; default metab or the first). 
    If multiple paths are specified, concatenate the data along
    the batch size, dim=0, yielding shape [batchSize, num_params].
    '''
    if isinstance(parameters_path, str):
        paths = parameters_path.split(',')
    else:
        paths = parameters_path
        
    params = None

    for i, path in enumerate(paths):
        # mrs-fitparams files and Osprey's older exports both arrive here in MRS-Sim units,
        # as {variable: [n_voxels, n_items]} (see fitparams.mrssim_columns)
        fp = read_fitparams(path)
        temp = mrssim_columns(fp, spectrum)
        if i == 0:
            names = np.array(fp.basis_names)

        if params is None:
            params = copy.copy(temp)
        else:
            for k, v in temp.items():
                assert k in params and params[k].shape[1] == v.shape[1], (
                    f"{path}: variable '{k}' has {v.shape[1]} values, the first file "
                    f"{params[k].shape[1] if k in params else 'none'}."
                )
                params[k] = np.concatenate([params[k], v], axis=0)

    sample_size = next(iter(params.values())).shape[0]
    
    return params, sample_size, names


def findDistribution(v: np.ndarray,
                     ind: np.ndarray,
                     args: argparse.Namespace,
                    ) -> GeneratorType:
    # Unpack distributions
    if not args.distributions:
        dist = get_common_distributions() if args.commonDist else get_distributions()
    elif "nonnegative" in args.distributions:
        dist = NONNEGATIVE_DIST
    else:
        dist = args.distributions

    # Normalize to a list of distribution names
    if isinstance(dist, str):
        dist = [dist]
    else:
        dist = list(dist)

    # Bootstrap settings
    boot = args.bootstrapping
    metric = getattr(args, "bootstrap_metric", "sumsquare_error")
    top_k = int(getattr(args, "top_k", 5))

    # Iterate through the number of fitted metabolites per variable
    for i in range(v.shape[-1]):
        data_full = np.asarray(v[ind, i]).ravel()

        # No bootstrapping: original behavior
        if not boot:
            f = Fitter(data=data_full, distributions=dist, timeout=args.timeout)
            f.fit(progress=True)
            yield f
            continue

        # Parse bootstrapping config
        if isinstance(boot, int):
            sample_size = len(data_full)
            n_reps = int(boot)
        elif isinstance(boot, (list, tuple)) and len(boot) == 2:
            sample_size = int(boot[0])
            n_reps = int(boot[1])
        else:
            raise ValueError(
                "args.bootstrapping must be False, an int, or a list/tuple of "
                "[sample_size, n_reps]"
            )

        if sample_size <= 0:
            raise ValueError("bootstrap sample_size must be positive")
        if n_reps <= 0:
            raise ValueError("bootstrap n_reps must be positive")

        rng = np.random.default_rng(getattr(args, 'seed', None))

        # Collect bootstrap ranks
        rank_sum = pd.Series(0.0, index=dist, dtype=float)
        seen_count = pd.Series(0, index=dist, dtype=int)

        # The repetitions are independent: draw every resample here (reproducible with --seed) and fit
        # them in parallel, one repetition per worker process
        jobs = [(rng.choice(data_full, size=sample_size, replace=True), dist, args.timeout, metric)
                for _ in range(n_reps)]
        workers = int(getattr(args, 'workers', 1) or 1)

        def run(batch):
            if workers > 1:
                return list(_pool(workers).map(_bootstrap_scores, batch,
                                               chunksize=max(1, len(batch) // (4 * workers))))
            return [_bootstrap_scores(j) for j in batch]

        # Early stopping (--earlyStop): fit the repetitions in rounds and stop once the top-k set (the
        # candidates of the final refit) has not changed for `patience` rounds after at least `min_reps`
        # repetitions. The resamples are all drawn above, so a stopped run equals the first reps of a full one.
        early = bool(getattr(args, 'earlyStop', False))
        round_size = max(2 * workers, int(getattr(args, 'roundSize', 10) or 10)) if early else n_reps
        patience = int(getattr(args, 'patience', 3) or 3)
        min_reps = int(getattr(args, 'minReps', 20) or 20)
        done, stable, last_top = 0, 0, None
        while done < n_reps:
            batch = jobs[done:done + round_size]
            for scores in run(batch):
                # df_errors is the score table; lower is better for the usual methods
                # Make failed fits rank worst
                scores = scores.replace([np.inf, -np.inf], np.nan).fillna(np.inf)
                ranks = scores.rank(method="average", ascending=True)
                rank_sum = rank_sum.add(ranks, fill_value=0.0)
                seen_count = seen_count.add(scores.notna().astype(int), fill_value=0)
            done += len(batch)
            if early:
                top = set((rank_sum / done).sort_values().index[:top_k])   # the final refit uses this set
                stable = stable + 1 if top == last_top else 0
                last_top = top
                if done >= min_reps and stable >= patience:
                    break
        if early:
            print(f'bootstrap: {done} of {n_reps} repetitions'
                  f'{" (ranking stable, stopped early)" if done < n_reps else ""}')

        # Mean rank across bootstrap repetitions
        mean_rank = rank_sum / done

        # Pick top-k distributions by aggregated rank
        top_dists = mean_rank.sort_values().index[:top_k].tolist()

        # Final refit on the full data using only the selected distributions
        final_sample = rng.choice(data_full, size=sample_size * n_reps, replace=True)
        f_final = Fitter(data=final_sample, distributions=top_dists, timeout=args.timeout)
        f_final.fit(progress=False)

        # Optional: attach bootstrap selection info for later inspection
        f_final.bootstrap_rank_mean = mean_rank
        f_final.bootstrap_top_distributions = top_dists
        f_final.bootstrap_metric = metric
        f_final.bootstrap_n_reps = done
        f_final.bootstrap_sample_size = sample_size

        yield f_final


def main(args):
    # Load the parameters to find their distributions
    params, sample_size, names = loadParams(args.paramPath, args.spectrum)
    set_distributions = args.distributions

    args.nx = 1 if args.n == -1 else args.nx
    if args.n == -1:
        args.n = sample_size
    else:
        assert isinstance(args.n, (float, int)), (
            "--n must be a float or int but got type {}".format(type(args.n))
        )
        if isinstance(args.n, int):
            assert args.n == 1, "If --n is an integer, it must be equal to 1"
        elif isinstance(args.n, float):
            assert (args.n > 0) & (args.n < 1), "if --n is a float, it must be between (0,1)"
            args.n = int(args.n * sample_size)

    ind = np.zeros(sample_size, dtype=bool)
    ind[0:args.n] = True

    # Normalize param keys to a set for exact membership testing
    if not args.paramKeys:
        print("Redfining paramKeys")
        param_keys = [k for k in params.keys()]
    else:
        print("Using predefined paramKeys")
        param_keys = list(args.paramKeys)
        
    # print('param_keys = ',param_keys)
    
    # Metabolite ties applied before fitting (--ties): the members' amplitudes are replaced by the tie's
    # total and fractions (or ratios), which are then fitted and correlated like any other variable
    skip = set()
    if getattr(args, 'ties', None):
        flat = {}
        for fam in ('ampl', 'lorentzLB', 'freqShift'):
            if fam in params and np.asarray(params[fam]).ndim == 2:
                for j, met in enumerate(names[:np.asarray(params[fam]).shape[1]]):
                    flat[f'{met}_{fam}'] = np.asarray(params[fam])[:, j]
        derived = tie_mod.pre_copula(flat, args.ties)
        used = [t for t in args.ties if all(l in derived for l in tie_mod.derived_labels(t))]
        for t in used:
            skip.update(tie_mod.replaced_labels(t))
            for l in tie_mod.derived_labels(t):
                params[l] = derived[l][:, None]
                param_keys.append(l)
                if getattr(args, 'labels', None):
                    args.labels.add(l)
            print(f"tie {t.get('name')}: fitting {', '.join(tie_mod.derived_labels(t))} "
                  f"instead of {', '.join(tie_mod.replaced_labels(t))}")
        unused = [t.get('name') for t in args.ties if t not in used]
        if unused:
            print(f'ties not applied (members missing from the fits): {unused}')
        with open(os.path.join(args.savedir, 'ties.json'), 'w') as file:
            json.dump(used, file, indent=2)

    # Check if files already exist and delete
    summary_path = os.path.join(args.savedir, f'summary_of_{args.Nbest}_best_fits.json')
    best_path = os.path.join(args.savedir, 'parameter_distributions_best_fit.json')
    corr_path = os.path.join(args.savedir, 'correlation_matrix.mat')
    if not args.nofindDist:
        if os.path.exists(summary_path): os.remove(summary_path)
        if os.path.exists(best_path): os.remove(best_path)
    if args.findCorr:
        if os.path.exists(corr_path): os.remove(corr_path)
    
    def pretty_name(k, met):
        if k == 'ampl':
            return f'{met}_ampl'
        if k == 'lorentzLB':
            return f'{met}_lorentzLB'
        if k == 'freqShift':
            return f'{met}_freqShift'
        return k

    for ct in range(args.nx + 1 if args.nx != 1 else args.nx):
        # If multiple rounds, then the last round should analyze the entire dataset
        savedir = os.path.join(args.savedir, f'split_{ct}_of_{args.nx}/')
        np.random.shuffle(ind)

        if ct == args.nx or args.nx == 1:
            savedir = args.savedir
            ind = np.ones(sample_size, dtype=bool)

        distributions, best, orderedParams = OrderedDict(), OrderedDict(), None
        corr_labels = []  # variable names, in the same order as the rows/columns of corr
        print(f'params.keys(): {params.keys()}')
        print(f'param_keys: {param_keys}')

        for k, v in params.items():
            if k not in param_keys:
                print(f'key {k} is not in args.paramKeys')
                continue

            v = np.asarray(v)
            if v.ndim == 1:
                v = v[:, None]

            num_vars = v.shape[1]
            # base_key = pretty_name(k)
            
            # if not args.nofindDist:
            for j in range(num_vars):
                # print(f'params_keys: {k}')
                if any(token.lower() in k.lower() for token in ["ampl", "lorentzLB", "gaussLB", "SNR", "_frac", "_ratio"]):
                    print(f'Key {k} needs to be nonnegative.')
                    args.distributions = "nonnegative"
                else:
                    print(f'Key {k} needs can be positive or negative.')
                    args.distributions = set_distributions
                
                # keep a 2D slice so findDistribution still sees one variable
                if num_vars>1:
                    met_name = names[j] if j < len(names) else f"met_{j}"
                else:
                    met_name = None
                base_key = pretty_name(k, met_name)
                if getattr(args, 'labels', None) and base_key not in args.labels:
                    continue
                if base_key in skip:   # replaced by a tie's derived variables
                    continue

                vj = v[:, j:j+1]
            
                if not args.nofindDist:
                    for i, f in enumerate(findDistribution(v=vj, ind=ind, args=args)):
                        key = base_key

                        distributions.update({
                            key: f.summary(Nbest=args.Nbest, method=args.selectionMetric).to_dict()
                        })

                        best.update({
                            key: f.get_best()
                        })

                        # base_name = f'{met_name}_{base_key}' if met_name else f'{base_key}'
                        plt_savefig(savedir + f'{key}.png', dpi=140)
                        plt_savefig(savedir + f'{key}.eps', dpi=140)
                        plt_close()

                        summary_path = os.path.join(
                            savedir, f'summary_of_{args.Nbest}_best_fits.json'
                        )
                        if os.path.isfile(summary_path):
                            with open(summary_path, 'r') as file:
                                existing = json.load(file)
                            existing.update(distributions)
                            distributions = existing
                        with open(summary_path, 'w') as file:
                            json.dump(distributions, file, indent=4, separators=(',', ': '))

                        best_path = os.path.join(savedir, 'parameter_distributions_best_fit.json')
                        if os.path.isfile(best_path):
                            with open(best_path, 'r') as file:
                                existing = json.load(file)
                            existing.update(best)
                            best = existing
                        with open(best_path, 'w') as file:
                            json.dump(best, file, indent=4, separators=(',', ': '))
                        write_units(savedir)

                        print(f'Saved summary of fitting parameter distributions at: {summary_path}')
                        print(f'Saved fitting parameter distributions at: {best_path}')
            
                if args.findCorr:
                    
                    corr_labels.append(base_key)
                    if isinstance(orderedParams, type(None)):
                        orderedParams = copy.deepcopy(vj)
                    else:
                        orderedParams = np.concatenate([orderedParams, vj], axis=-1)
        if args.findCorr:
            print(f'orderedParams.shape: {orderedParams.shape}')
            # corr = np.corrcoef(orderedParams.T)
            corr = calculate_copula_R(orderedParams)
            print(f'corr.shape: {corr.shape}')
            # 'labels' lets the sampler select/reorder variables by name instead of by index
            iosavemat(corr_path, mdict={'corr': corr, 'labels': np.array(corr_labels, dtype=object)})
            print(f'Saved correlation matrix at: {corr_path}')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paramPath', type=str, help='Path to .mat file exported after Osprey fitting')
    parser.add_argument('--spectrum', type=str, default=None, help='Fitted spectrum to use from mrs-fitparams files (metab, A, diff1, sum, ...). Default: metab, else the first.')
    parser.add_argument('--savedir', type=str, help='Should be a directory path')
    parser.add_argument('--selectionMetric', type=str, default='sumsquare_error', help='Options are: sumsquare_error, aic, bic, kl_div, ks_statistic, ks_pvalue')
    parser.add_argument('--Nbest', type=int, default=5, help='Sets the number of best performing fits to include in the results for each variable.')
    parser.add_argument('--commonDist', action="store_true", default=True, help='Restricts the analysis to 10 common distributions.')
    parser.add_argument('--comprehensiveDist', action="store_false", dest='commonDist', help='Evaluate the comprehensive list of available distributions.')
    parser.add_argument('--distributions', type=str, default=None, help='Specify specific distribuions to test for. Possible distributions can be found in the scipy.stats documentation.')
    parser.add_argument('--paramKeys', type=str, default=None, help='Can be used to select specific parameters for analysis.')
    parser.add_argument('--n', type=float, default=-1, help='Percentage of the sample size to test. Results will converge when the sample size is sufficiently large.')
    parser.add_argument('--nx', type=int, default=1, help='The number of times to resample the dataset and retest the distribution.')
    parser.add_argument('--timeout', type=float, default=30, help='Time limit (sec) for testing a given distribution. Used to cap runtimes.')
    parser.add_argument('--bootstrapping', type=str, default=False, help='Uses bootstrapping to test the distributions.')
    parser.add_argument('--nofindDist', action='store_true', default=False, help='Uses bootstrapping to test the distributions.')
    parser.add_argument('--findCorr', action='store_true', default=False, help='Uses bootstrapping to test the distributions.')
    parser.add_argument('--workers', type=int, default=os.cpu_count(), help='Processes for the bootstrap repetitions (1 = serial). With several findParamDist runs at once, split the cores between them.')
    parser.add_argument('--earlyStop', action='store_true', default=False, help='Stop the bootstrap once the ranking of the 5 best distributions is stable (see --patience, --minReps, --roundSize).')
    parser.add_argument('--patience', type=int, default=3, help='Early stop after this many rounds without a change in the ranking.')
    parser.add_argument('--minReps', type=int, default=20, help='Early stop never before this many repetitions.')
    parser.add_argument('--roundSize', type=int, default=10, help='Repetitions per round between ranking checks (at least 2 per worker).')
    parser.add_argument('--seed', type=int, default=None, help='Seed for the bootstrap resampling.')
    parser.add_argument('--verbose', action='store_true', default=False, help="Keep fitter's per-distribution log lines.")
    parser.add_argument('--ties', type=str, default=None, help='Metabolite ties to apply before fitting: a JSON list (or a path to one) as in src/ties.py, e.g. [{"name": "Glx", "members": ["Glu", "Gln"]}]. Writes ties.json next to the fits.')
    parser.add_argument('--labels', type=str, default=None, help='Comma-separated variable labels to analyse (e.g. NAA_ampl,Cr_SNR); default: every variable of --paramKeys.')
    
    args = parser.parse_args()
    if not args.verbose:
        _quiet_fitter()
    if args.labels:
        args.labels = set(args.labels.split(','))
    if args.ties:
        args.ties = json.load(open(args.ties)) if os.path.isfile(args.ties) else json.loads(args.ties)


    # Create the save directory
    os.makedirs(args.savedir, exist_ok=True)
    
    # Specifying a single file
    if os.path.isfile(args.paramPath):
        print('paramPath is file')
        assert os.path.splitext(args.paramPath)[-1].lower() in ['.mat']
        args.paramPath = [args.paramPath]
    elif os.path.isdir(args.paramPath):
        print('paramPath is folder')
        # args.paramPath = sorted(glob.glob(os.path.join(args.paramPath, '*fitting_parameters*.mat')))
        args.paramPath = sorted({str(f) for pat in ('*fitting_parameters.mat', '*desc-fitparams*.mat')
                                 for f in Path(args.paramPath).rglob(pat)})
        assert len(args.paramPath) > 0, f"No '*fitting_parameters*.mat' files found in: {args.paramPath}"

    # Specifying a list of files
    if isinstance(args.paramPath, str):
        args.paramPath = [path for path in args.paramPath.split(',')]
        
    if isinstance(args.bootstrapping, str):
        args.bootstrapping = args.bootstrapping.split(",")

    # Specifying a directory of files
    # if os.isdir(args.paramPath):
    #     args.paramPath = [path for path in os.listdir(args.paramPath) if os.path.splitext(path)[-1].lower() in ['.mat']]
    
    # Limit analysis to specific distributions
    if args.distributions:
        args.distributions = [dist for dist in args.distributions.split(',')]
        args.commonDist = False
        
    # Limit analysis to specific variables
    if not args.paramKeys:
        args.paramKeys = 'ampl,ph0,ph1,gaussLB,gaussLB_MM,lorentzLB,freqShift,Cr_SNR,global_freqShift'
        # args.paramKeys = 'ampl,ph0,ph1,gaussLB,lorentzLB,freqShift,Res,refShift,refFWHM,Cr_SNR,Cr_FWHM,residual_water_ampl,global_freqShift,relResA'
        # args.paramKeys = 'gaussLB'#,lorentzLB,freqShift,Res,refShift,refFWHM,Cr_SNR,Cr_FWHM,global_freqShift,relResA'
    args.paramKeys = [k for k in args.paramKeys.split(',')]
    
    # print(args.paramKeys)
    
    
    main(args)


'''
  Reference for Fitter:
    f = Fitter(data) # f = Fitter(data, distributions=["gamma", "rayleigh", "uniform"])
    f.fit(progress=False, n_jobs=-1, max_workers=-1)
    f.summary(Nbest=5, lw=2, plot=True, method='sumsquare_error', clf=True)
    f.get_best(method='sumsquare_error')
    f.hist()
    f.plot_pdf(names=None, Nbest=5, lw=2, method='sumsquare_error')
'''

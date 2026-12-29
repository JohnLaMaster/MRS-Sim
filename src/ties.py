"""
Metabolite ties: sample metabolites that are hard to separate (Glu + Gln, NAA + NAAG, ...) together.

A tie, as stored in a config's ``"sampling": {"ties": [...]}`` or in a copula folder's ``ties.json``::

    {"name": "Glx", "members": ["Glu", "Gln"], "mode": "split",
     "total": {"norm": {"loc": 12, "scale": 2}},          # split: the summed amplitude
     "fractions": {"Gln": {"uniform": {"loc": 0.2, "scale": 0.2}}},   # split: every member but the first
     "ratios": {"NAAG": {"norm": {"loc": 0.15, "scale": 0.03}}},       # ratio: member / first member
     "tie_lorentzLB": false, "tie_freqShift": false}

Modes
  split (default)  total ~ "total"; member m gets fraction f_m ~ "fractions"[m] of it, the first member the rest
                   (1 - sum f). Fractions are clipped to [0, 1] and rescaled when they add up to more than 1.
  ratio            the first member is sampled as usual; member m = first member x r_m, r_m ~ "ratios"[m].
tie_lorentzLB / tie_freqShift copy the first member's Lorentzian broadening / line shift to the others;
otherwise those are sampled independently.

Tying before the copula (findParamDist --ties): the fitted members are replaced by the derived variables
``<name>_ampl`` (total) and ``<member>_frac`` (split) or ``<member>_ratio`` (ratio), whose distributions and
correlations are then fitted like any other variable. The copula samples them and the engine rebuilds the
members (:func:`apply`), with the tie's own specs used only for what the copula does not provide.
"""
from typing import Callable, Dict, Iterable, List

import numpy as np

MODES = ('split', 'ratio')
PRESETS = {   # name: members, the first one leads
    'Glx': ['Glu', 'Gln'],
    'tNAA': ['NAA', 'NAAG'],
    'tCr': ['Cr', 'PCr'],
    'tCho': ['GPC', 'PCh'],
}


def mode_of(tie: dict) -> str:
    return tie.get('mode') or 'split'


def derived_labels(tie: dict) -> List[str]:
    """Variables that replace the members' amplitudes when the tie is applied before the copula."""
    followers = tie['members'][1:]
    if mode_of(tie) == 'ratio':
        return [f'{m}_ratio' for m in followers]
    return [f"{tie['name']}_ampl"] + [f'{m}_frac' for m in followers]


def replaced_labels(tie: dict) -> List[str]:
    """Labels that a tie applied before the copula takes out of the fit."""
    members, followers = tie['members'], tie['members'][1:]
    out = [f'{m}_ampl' for m in (members if mode_of(tie) == 'split' else followers)]
    if tie.get('tie_lorentzLB'):
        out += [f'{m}_lorentzLB' for m in followers]
    if tie.get('tie_freqShift'):
        out += [f'{m}_freqShift' for m in followers]
    return out


def pre_copula(values: Dict[str, np.ndarray], ties: Iterable[dict]) -> Dict[str, np.ndarray]:
    """
    The derived variables of each tie from fitted values {label: [n]} (e.g. NAA_ampl). Members that are
    missing leave the tie out. A zero total gives an undefined split; those voxels get fraction 0.
    """
    out = {}
    for tie in ties or []:
        members = tie['members']
        amps = [values.get(f'{m}_ampl') for m in members]
        if any(a is None for a in amps):
            continue
        amps = [np.asarray(a, dtype=float).ravel() for a in amps]
        if mode_of(tie) == 'ratio':
            lead = amps[0]
            for m, a in zip(members[1:], amps[1:]):
                out[f'{m}_ratio'] = np.divide(a, lead, out=np.zeros_like(a), where=lead != 0)
        else:
            total = np.sum(amps, axis=0)
            out[f"{tie['name']}_ampl"] = total
            for m, a in zip(members[1:], amps[1:]):
                out[f'{m}_frac'] = np.divide(a, total, out=np.zeros_like(a), where=total != 0)
    return out


def apply(params, ties: Iterable[dict], cols: Callable[[str], list], n: int, draw: Callable,
          given: Dict[str, np.ndarray] = None, log=print) -> Dict[str, str]:
    """
    Write the tied members into params [n, n_params] (in place). cols(label) gives a label's columns
    (or None when the model lacks it); draw(spec, n) draws from a spec; given holds derived variables
    the copula already sampled. Returns {label: 'tie <name>'} for the labels written.
    """
    import torch
    given = given or {}
    info = {}

    def take(label, spec):
        if label in given:
            return np.asarray(given[label], dtype=np.float32)
        if spec is None:
            raise ValueError(f'tie: no distribution for {label}')
        return np.asarray(draw(spec, n), dtype=np.float32)

    def put(label, x):
        for c in cols(label):
            params[:, c] = torch.as_tensor(x, dtype=params.dtype)
        info[label] = f'tie {name}'

    for tie in ties or []:
        name, members = tie.get('name') or '+'.join(tie['members']), tie['members']
        if len(members) < 2:
            continue
        missing = [m for m in members if not cols(f'{m}_ampl')]
        if missing:
            log(f'tie {name}: skipped, not in this model: {", ".join(missing)}')
            continue
        followers = members[1:]
        if mode_of(tie) == 'ratio':
            lead = params[:, cols(f'{members[0]}_ampl')[0]].numpy()
            for m in followers:
                r = take(f'{m}_ratio', (tie.get('ratios') or {}).get(m))
                put(f'{m}_ampl', lead * np.clip(r, 0, None))
        else:
            total = np.clip(take(f'{name}_ampl', tie.get('total')), 0, None)
            fr = np.stack([np.clip(take(f'{m}_frac', (tie.get('fractions') or {}).get(m)), 0, 1)
                           for m in followers])
            s = fr.sum(axis=0)
            fr = np.where(s > 1, fr / np.where(s > 1, s, 1), fr)
            put(f'{members[0]}_ampl', total * np.clip(1 - fr.sum(axis=0), 0, 1))
            for m, f in zip(followers, fr):
                put(f'{m}_ampl', total * f)
        for fam in ('lorentzLB', 'freqShift'):
            if tie.get(f'tie_{fam}'):
                src = cols(f'{members[0]}_{fam}')
                if not src:
                    continue
                for m in followers:
                    for c in cols(f'{m}_{fam}') or []:
                        params[:, c] = params[:, src[0]]
                    info[f'{m}_{fam}'] = f'tie {name}'
    return info

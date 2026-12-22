"""
Cramer-Rao lower bounds (CRLB) for simulated spectra.

Ported from the V2.0 branch (src/crlb.py) and modified:

1. Gaussian linewidth: one shared `g` for all metabolites and one shared `g` for
   all macromolecules/lipids (if any are simulated), instead of one per line.
2. Output: the CRLB is reported as a standard deviation, sqrt(diag(F^-1)), in the
   units of the parameter, plus %CRLB = 100 * std / |true value|. The variance is
   also exported.
3. Noise domain: the observation is the complex spectrum restricted to the fitting
   window (cropRange), and sigma is the standard deviation of the frequency-domain
   noise per real/imag channel. That is the domain the noise is generated in by
   PhysicsModel.generate_noise (sigma_f = max(real(spectrum of snr_metab)) / SNR).
   V2.0 combined the spectrum with the time-domain noise std (a factor sqrt(N)).
4. No self-normalization: V2.0 divided the model by its own max |spectrum|, which
   depends on the parameters and changes the Jacobian. Here the model is in the
   same (unnormalized) units as the simulated spectrum before normalization.
5. Baseline: the generated baseline is fitted with B-splines or P-splines
   (src/splines.py) over the same window, and those coefficients are included as
   nuisance parameters. The baseline is linear in its coefficients, so their values
   do not change the CRLBs; the spline basis (knots) does.
6. Inversion: the Fisher matrix is Jacobi-scaled and inverted in float64. Spectra
   whose scaled Fisher matrix is numerically singular get NaN CRLBs instead of the
   silently truncated values a pseudo-inverse would give, and the condition number
   is exported.
7. Combinations: CRLBs of tCr, tNAA, tCho and Glx are computed as sqrt(w^T F^-1 w),
   not by adding individual CRLBs.

Signal model (one spectrum), following PhysicsModel.forward:

    s_m(t) = a_m * b_m(t) * exp(-d_m t - g_grp(m) t^2) * exp(i 2 pi cf df_m t)
    Y(v)   = FFT(sum_m s_m)(v) * exp(-i phi0) * exp(-i phi1 (v - ppm_ref))  + baseline(v)
    baseline(v) = B(v) beta_re + i B(v) beta_im,   v in the fitting window

with df_m in ppm, cf the carrier frequency (MHz), phi0 in degrees and phi1 in
degrees/ppm. Effects that are switched off in the forward simulation are evaluated
at a true value of 0 but can still be estimated. Not modeled: residual water, B0
inhomogeneity, eddy currents, multi-coil combination, the global frequency shift
(not identifiable together with the per-line shifts), apodization and zero-filling.

Noise is white complex Gaussian with the same sigma on both channels, so
F = J^T J / sigma^2 with J the Jacobian of the stacked [real; imag] observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.func import jacfwd, vmap

from .aux import Fourier_Transform, complex_exp

__all__ = ['CRLBResult', 'compute_crlb', 'ALL_CRLB_PARAMS', 'DEFAULT_CRLB_PARAMS', 'DEFAULT_COMBINATIONS']

ALL_CRLB_PARAMS = ('amp', 'd', 'g', 'fshift', 'phi0', 'phi1', 'beta')
DEFAULT_CRLB_PARAMS = ALL_CRLB_PARAMS

# Sums of amplitudes whose CRLB is reported in addition to the individual ones.
# Only combinations whose members are all present in the basis set are computed.
DEFAULT_COMBINATIONS = {
    'tCr':  ('cr', 'pcr'),
    'tNAA': ('naa', 'naag'),
    'tCho': ('gpc', 'pch', 'fcho', 'cho'),   # whichever of these are present
    'Glx':  ('glu', 'gln'),
}


@dataclass
class CRLBResult:
    crlb: torch.Tensor                     # [batch, P] standard deviation, parameter units
    variance: torch.Tensor                 # [batch, P]
    percent: torch.Tensor                  # [batch, P] 100 * crlb / |true value| (NaN if true value ~ 0)
    true_values: torch.Tensor              # [batch, P] the point the CRLB is evaluated at
    labels: List[str]                      # len P
    cond: torch.Tensor                     # [batch] condition number of the Jacobi-scaled Fisher matrix
    sigma: torch.Tensor                    # [batch] frequency-domain noise std used
    combo_crlb: Optional[torch.Tensor] = None     # [batch, C]
    combo_percent: Optional[torch.Tensor] = None  # [batch, C]
    combo_labels: List[str] = field(default_factory=list)
    fim: Optional[torch.Tensor] = None     # [batch, P, P]


def _layout(names: Sequence[str], n_lines: int, n_g: int, n_basis: int) -> tuple:
    sizes = {'amp': n_lines, 'd': n_lines, 'g': n_g, 'fshift': n_lines,
             'phi0': 1, 'phi1': 1, 'beta': 2 * n_basis}
    layout, start = {}, 0
    for name in names:
        layout[name] = slice(start, start + sizes[name])
        start += sizes[name]
    return layout, start


def _signal_model(theta_est, theta_fixed, basis_fids, t, cf, phi1_ref, window_idx,
                  spline_basis, g_group, layout_est, layout_fixed):
    """Single spectrum (no batch dim) -> stacked [real; imag] observation in the window, [2M]."""
    def get(name):
        return theta_est[layout_est[name]] if name in layout_est else theta_fixed[layout_fixed[name]]

    amp, d, g, fshift = get('amp'), get('d'), get('g'), get('fshift')
    phi0, phi1, beta = get('phi0'), get('phi1'), get('beta')

    g_line = g[g_group]                                                   # [n_lines]
    decay = torch.exp((-d.unsqueeze(-1) - g_line.unsqueeze(-1) * t) * t)  # PhysicsModel.lineshape_voigt
    fid = amp.view(-1, 1, 1) * basis_fids * decay.unsqueeze(1)            # [n_lines, 2, L]
    angle = (fshift * cf * 2 * torch.pi).unsqueeze(-1) * t                # PhysicsModel.frequency_shift
    fid = complex_exp(fid, angle.unsqueeze(1))
    spec = Fourier_Transform(fid.sum(dim=0).unsqueeze(0)).squeeze(0)      # [2, L]
    spec = spec[:, window_idx]                                            # [2, M]
    phase = -(phi0 * torch.pi / 180.0) - phi1_ref * (phi1 * torch.pi / 180.0)  # zero/first_order_phase
    spec = complex_exp(spec.unsqueeze(0), phase.view(1, 1, -1)).squeeze(0)
    observed = spec + torch.matmul(beta.view(2, -1), spline_basis.T)       # + baseline
    return torch.cat([observed[0], observed[1]], dim=0)


def _line_info(pm):
    """Basis line names (lower case, same order as ind['metabolites']) and their g group (0 = metab, 1 = MM/lipid)."""
    names = [m.lower() for m in pm._metab[:len(pm.index['metabolites'])]]
    is_mm = [('mm' in n) or ('lip' in n) for n in names]
    groups_present = sorted(set(int(x) for x in is_mm))       # [0], [1] or [0, 1]
    g_group = torch.as_tensor([groups_present.index(int(x)) for x in is_mm], dtype=torch.long)
    g_labels = [('g_metabolites', 'g_MM_lipids')[k] for k in groups_present]
    return names, g_group, g_labels


def compute_crlb(pm,
                 params: torch.Tensor,
                 sigma: torch.Tensor,
                 spline_coefficients: torch.Tensor,
                 spline_basis: torch.Tensor,
                 window: torch.Tensor,
                 apply_fshift: bool = False,
                 apply_phi0: bool = False,
                 apply_phi1: bool = False,
                 apply_broadening: bool = True,
                 include_params: Optional[Sequence[str]] = None,
                 exclude_params: Optional[Sequence[str]] = None,
                 combinations: Optional[Dict[str, Sequence[str]]] = None,
                 return_fim: bool = False,
                 chunk_size: int = 64,
                 cond_limit: float = 1e14,
                ) -> CRLBResult:
    """
    CRLBs for a batch of simulated spectra.

    pm : PhysicsModel the spectra came from.
    params : [batch, n_columns] true sampled parameters (the tensor passed to forward()).
    sigma : [batch] frequency-domain noise std per real/imag channel.
    spline_coefficients : [batch, 2, n_basis] fitted baseline coefficients (real, imag).
    spline_basis : [M, n_basis] spline basis on the window's ppm points.
    window : [L] bool mask of the fitting window on pm.ppm.
    apply_* : whether the forward simulation applied that effect. If not, its true value is 0.
    include_params / exclude_params : which families from ALL_CRLB_PARAMS are estimated.
        Families that are not estimated are held fixed at their true value.
    """
    include = list(include_params) if include_params is not None else list(DEFAULT_CRLB_PARAMS)
    if exclude_params:
        include = [p for p in include if p not in exclude_params]
    unknown = sorted(set(include) - set(ALL_CRLB_PARAMS))
    if unknown:
        raise ValueError(f"Unknown CRLB parameter name(s) {unknown}; valid names are {ALL_CRLB_PARAMS}.")
    if not include:
        raise ValueError("At least one parameter family must be estimated.")
    include = [p for p in ALL_CRLB_PARAMS if p in include]
    exclude = [p for p in ALL_CRLB_PARAMS if p not in include]

    names, g_group, g_labels = _line_info(pm)
    n_lines, n_g, n_basis = len(names), len(g_labels), spline_basis.shape[-1]
    layout_est, n_est = _layout(include, n_lines, n_g, n_basis)
    layout_fixed, _ = _layout(exclude, n_lines, n_g, n_basis)

    dt = torch.float64
    params = params.detach().to(dt)
    bsz = params.shape[0]
    zeros = lambda k: params.new_zeros(bsz, k)

    amp = params[:, list(pm.index['metabolites'])]
    d = params[:, list(pm.index['d'])] if apply_broadening else zeros(n_lines)
    g_cols = params[:, list(pm.index['g'])] if apply_broadening else zeros(n_lines)
    # One shared g per group: the simulation broadcasts one value per group, so take the group mean
    g = torch.stack([g_cols[:, g_group == k].mean(dim=-1) for k in range(n_g)], dim=-1)
    fshift = params[:, list(pm.index['f_shifts'])] if apply_fshift else zeros(n_lines)
    phi0 = params[:, [pm.index['phi0']]] if apply_phi0 else zeros(1)
    phi1 = params[:, [pm.index['phi1']]] if apply_phi1 else zeros(1)
    beta = spline_coefficients.detach().to(dt).reshape(bsz, -1)
    values = {'amp': amp, 'd': d, 'g': g, 'fshift': fshift, 'phi0': phi0, 'phi1': phi1, 'beta': beta}

    theta_est = torch.cat([values[n] for n in include], dim=-1)
    theta_fixed = torch.cat([values[n] for n in exclude], dim=-1) if exclude else zeros(0)

    window_idx = torch.nonzero(window.flatten(), as_tuple=False).flatten()
    basis_fids = pm.syn_basis_fids.squeeze(0).to(dt)                     # [n_lines, 2, L]
    t = pm.t.flatten().to(dt)
    cf = torch.as_tensor(pm.carrier_frequency, dtype=dt)
    phi1_ref = pm.phi1_ref.flatten().to(dt)[window_idx]
    B = spline_basis.to(dt)

    def model(te, tf):
        return _signal_model(te, tf, basis_fids, t, cf, phi1_ref, window_idx, B, g_group,
                             layout_est, layout_fixed)

    J = vmap(jacfwd(model, argnums=0), in_dims=(0, 0), chunk_size=chunk_size)(theta_est, theta_fixed)
    sig = sigma.detach().to(dt).reshape(bsz, 1, 1)
    Jw = J / sig
    fim = Jw.transpose(-1, -2) @ Jw                                       # [batch, P, P]

    # Jacobi scaling so that parameters with very different units do not dominate the conditioning
    diag = torch.diagonal(fim, dim1=-2, dim2=-1)
    s = torch.where(diag > 0, diag.rsqrt(), torch.ones_like(diag))
    fim_s = fim * s.unsqueeze(-1) * s.unsqueeze(-2)
    eig = torch.linalg.eigvalsh(fim_s)
    cond = eig[:, -1] / eig[:, 0].clamp_min(torch.finfo(dt).tiny)
    ok = (eig[:, 0] > 0) & (cond < cond_limit)
    eye = torch.eye(n_est, dtype=dt).expand_as(fim_s)
    cov_s = torch.linalg.solve(torch.where(ok.view(-1, 1, 1), fim_s, eye), eye)
    cov = cov_s * s.unsqueeze(-1) * s.unsqueeze(-2)
    cov[~ok] = float('nan')

    variance = torch.diagonal(cov, dim1=-2, dim2=-1)
    std = variance.clamp_min(0).sqrt()
    std[torch.isnan(variance)] = float('nan')
    denom = theta_est.abs()
    percent = torch.where(denom > 1e-12, 100 * std / denom, torch.full_like(std, float('nan')))

    label_map = {
        'amp': [f'{n}.amplitude' for n in names],
        'd': [f'{n}.d' for n in names],
        'g': g_labels,
        'fshift': [f'{n}.frequency_shift' for n in names],
        'phi0': ['phi0'], 'phi1': ['phi1'],
        'beta': [f'baseline_spline.real[{i}]' for i in range(n_basis)]
                + [f'baseline_spline.imag[{i}]' for i in range(n_basis)],
    }
    labels = [lab for n in include for lab in label_map[n]]

    combo_crlb = combo_pct = None
    combo_labels = []
    if 'amp' in layout_est:
        combos = DEFAULT_COMBINATIONS if combinations is None else combinations
        W, totals = [], []
        for cname, members in combos.items():
            idx = [names.index(m) for m in members if m in names]
            if len(idx) < 2:
                continue
            w = torch.zeros(n_est, dtype=dt)
            w[[layout_est['amp'].start + i for i in idx]] = 1.0
            W.append(w)
            totals.append(amp[:, idx].sum(dim=-1))
            combo_labels.append(f'{cname}.amplitude')
        if W:
            W = torch.stack(W, dim=-1)                                     # [P, C]
            combo_var = torch.einsum('pc,bpq,qc->bc', W, cov, W)
            combo_crlb = combo_var.clamp_min(0).sqrt()
            combo_crlb[torch.isnan(combo_var)] = float('nan')
            tot = torch.stack(totals, dim=-1).abs()
            combo_pct = torch.where(tot > 1e-12, 100 * combo_crlb / tot, torch.full_like(combo_crlb, float('nan')))

    return CRLBResult(crlb=std, variance=variance, percent=percent, true_values=theta_est,
                      labels=labels, cond=cond, sigma=sigma.detach().to(dt).flatten(),
                      combo_crlb=combo_crlb, combo_percent=combo_pct, combo_labels=combo_labels,
                      fim=fim if return_fim else None)

"""
Batched spline fitting of the simulated baselines (ported from the V2.0 branch, src/splines.py).

The generated baseline is fitted with a clamped cubic B-spline, either by
ordinary least squares ("bspline") or by penalized least squares with a
difference penalty on adjacent coefficients ("pspline", Eilers & Marx 1996).
The fitted coefficients are exported and used as nuisance parameters in the
CRLB (src/crlb.py). The baseline that is actually added to the spectra is not
replaced by the fit.

- The basis matrix B ([n_points, n_basis]) depends only on the x-axis and the
  knot spacing, so it is built once and reused for every sample.
- The fit itself is not differentiated through; `evaluate_spline` (B @ beta)
  is differentiable with respect to beta, which is what the CRLB needs.
- Nothing here imports physics_model.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
import torch
from scipy.interpolate import BSpline

__all__ = ['build_spline_basis', 'difference_penalty', 'fit_spline', 'evaluate_spline',
           'SplineFit', 'fit_baseline_spline']

ArrayLike = Union[torch.Tensor, np.ndarray]


def build_spline_basis(x: ArrayLike,
                       knot_spacing: float = 0.4,
                       degree: int = 3,
                       dtype: torch.dtype = torch.float32,
                      ) -> torch.Tensor:
    """
    Clamped B-spline design matrix for the 1-D axis `x` (e.g. ppm).

    knot_spacing is the approximate spacing of the interior knots, in the units of x
    (default 0.4 ppm, as on V2.0). Returns a tensor of shape [n_points, n_basis].
    """
    x_np = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    x_np = np.asarray(x_np, dtype=np.float64).ravel()
    x_min, x_max = float(x_np.min()), float(x_np.max())
    n_interior = max(int(round((x_max - x_min) / knot_spacing)) - 1, 1)
    interior = np.linspace(x_min, x_max, n_interior + 2)[1:-1]
    knots = np.concatenate([np.repeat(x_min, degree + 1), interior, np.repeat(x_max, degree + 1)])
    n_basis = len(knots) - degree - 1

    B = np.zeros((len(x_np), n_basis), dtype=np.float64)
    for i in range(n_basis):
        coeff = np.zeros(n_basis)
        coeff[i] = 1.0
        B[:, i] = np.nan_to_num(BSpline(knots, coeff, degree, extrapolate=False)(x_np))
    # The clamped spline is not defined exactly at x_max with extrapolate=False
    B[x_np == x_max, -1] = 1.0
    return torch.as_tensor(B, dtype=dtype)


def difference_penalty(n_basis: int, order: int = 2, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """D^T D for the order-`order` difference matrix D ([n_basis-order, n_basis])."""
    D = torch.eye(n_basis, dtype=dtype)
    for _ in range(order):
        D = D[1:] - D[:-1]
    return D.T @ D


def fit_spline(signal: torch.Tensor,
               basis: torch.Tensor,
               penalty: float = 0.0,
               diff_order: int = 2,
              ) -> torch.Tensor:
    """
    Least-squares fit of the last dimension of `signal` ([..., n_points]) onto the
    columns of `basis` ([n_points, n_basis]). Returns coefficients [..., n_basis].

    penalty = 0 gives an ordinary B-spline fit. penalty > 0 gives a P-spline fit:
    minimize ||y - B beta||^2 + penalty * ||D beta||^2, where D is the difference
    matrix of order `diff_order`. The penalty is relative to trace(B^T B) / n_basis,
    so its scale does not depend on the number of points or knots.
    """
    if signal.shape[-1] != basis.shape[0]:
        raise ValueError(f"signal's last dimension ({signal.shape[-1]}) must match "
                         f"basis's first dimension ({basis.shape[0]}).")
    with torch.no_grad():
        B = basis.to(torch.float64)
        BtB = B.T @ B
        if penalty > 0:
            scale = torch.trace(BtB) / BtB.shape[0]
            BtB = BtB + penalty * scale * difference_penalty(B.shape[1], diff_order)
        hat = torch.linalg.solve(BtB, B.T)                      # [n_basis, n_points]
        beta = torch.matmul(signal.to(torch.float64), hat.T)
    return beta.to(signal.dtype).detach()


def evaluate_spline(coefficients: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """basis @ coefficients: [..., n_basis] -> [..., n_points]. Differentiable in the coefficients."""
    return torch.matmul(coefficients, basis.to(coefficients.dtype).T)


@dataclass
class SplineFit:
    coefficients: torch.Tensor  # [..., n_basis]
    basis: torch.Tensor         # [n_points, n_basis]
    fitted: torch.Tensor        # [..., n_points]
    rel_residual: torch.Tensor  # [...], ||y - fit|| / ||y||


def fit_baseline_spline(baseline: torch.Tensor,
                        x: ArrayLike,
                        method: str = 'bspline',
                        knot_spacing: float = None,
                        degree: int = 3,
                        penalty: float = None,
                        diff_order: int = 2,
                       ) -> SplineFit:
    """
    Fit `baseline` (last dimension aligned with `x`) with a cubic B-spline or P-spline.

    Defaults: 'bspline' uses 0.4 ppm knots and no penalty; 'pspline' uses 0.1 ppm knots
    and penalty = 1.0 with a second-order difference penalty.
    """
    method = method.lower()
    if method not in ('bspline', 'pspline'):
        raise ValueError(f"method must be 'bspline' or 'pspline', got {method!r}")
    if knot_spacing is None:
        knot_spacing = 0.4 if method == 'bspline' else 0.1
    if penalty is None:
        penalty = 0.0 if method == 'bspline' else 1.0

    basis = build_spline_basis(x, knot_spacing=knot_spacing, degree=degree, dtype=baseline.dtype)
    coefficients = fit_spline(baseline, basis, penalty=penalty, diff_order=diff_order)
    fitted = evaluate_spline(coefficients, basis)
    rel = (baseline - fitted).norm(dim=-1) / baseline.norm(dim=-1).clamp_min(1e-12)
    return SplineFit(coefficients=coefficients, basis=basis, fitted=fitted, rel_residual=rel)

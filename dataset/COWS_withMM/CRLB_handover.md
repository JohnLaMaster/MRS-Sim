# Parameter-level CRLBs for MRS-Sim: proposed implementation (handover)

Status: **not implemented in this repository.** These notes describe how I would add
parameter-level Cramér–Rao lower bounds to MRS-Sim, so they can be compared with an
existing implementation kept elsewhere. Nothing here has been run.

## 1. What is being bounded

For each simulated spectrum we know the true parameters θ (the row of `params`) and
the true noise level. So the CRLB can be computed exactly (an "oracle" CRLB). There is
no need to fit anything:

    F(θ)    = (1/σ²) · Re( J(θ)ᴴ J(θ) )          Fisher information, complex white Gaussian noise
    J(θ)    = ∂ y(θ) / ∂θ                        Jacobian of the noiseless model
    CRLB_k  = sqrt( [F⁻¹]_kk )                   absolute, in the units of θ_k
    %CRLB_k = 100 · CRLB_k / |θ_k|               relative (amplitudes, linewidths)

Here y(θ) is the noiseless complex model signal. σ is the standard deviation of each
real/imaginary channel of the noise, in the same domain as y.

### Domain and σ (must be consistent)

MRS-Sim generates the noise in the frequency domain, in `PhysicsModel.generate_noise`:

    σ_f = max(real(spectrum of snr_metab)) / SNR      (SNR linear; snr_metab = Cr here)

Then it inverse-FFTs the noise. Because the FFT is unnormalised, σ_t = σ_f / √N.

- **Frequency domain.** Restrict y and J to the fitting range, e.g. `cropRange` = 0.2–4.2 ppm, and use σ_f.
  - This is closest to Osprey/LCModel, which fit and estimate σ only inside a ppm window.
  - The CRLB depends on the window, so record which one was used.
- **Time domain.** Use all N points with σ_t.
  - This is equivalent to the full-band frequency-domain version, by Parseval.

I'd default to the frequency domain over `cropRange`.

## 2. Which parameters go into θ

The CRLB of one parameter depends on which other parameters are estimated jointly,
because their correlations inflate it. The options, from least to most realistic:

| Set | Parameters | Notes |
|---|---|---|
| A | 30 amplitudes | Linear model, so F⁻¹ = σ²(BᴴB)⁻¹ with B = broadened, shifted basis. Exact for least squares. Smallest CRLBs. |
| B | A + 30 Lorentzian `d` + shared Gaussian `g` | |
| C | B + 30 `f_shifts` + `phi0` + `phi1` | Same parameter set an Osprey/LCModel fit estimates; this is what I'd use. |

Nuisance components:
- **Baseline and residual water:** treat as known (excluded from θ) at first. Including them needs a parameterisation (e.g. spline coefficients), and MRS-Sim's baselines are sampled curves, not fitted parameters.
- **Global `f_shift` and per-metabolite `f_shifts`:** not separately identifiable if both are included. Use one or the other.
- In the current COWS config, `fshift_i`, `fshift_g`, `phi0` and `phi1` are switched off in the forward model. The true values are then 0, but the CRLBs can still be computed with them as free parameters (set C), which mirrors what a fit would do.

## 3. Jacobian

The model, per metabolite m, in the time domain (MRS-Sim conventions):

    s_m(t) = a_m · b_m(t) · exp(-d_m t - g t²) · exp(i·2π·Δf_m·t)
    y(t)   = exp(i·φ0) · Σ_m s_m(t)          (φ1 applied in the frequency domain)

Analytic derivatives are cheap and exact, so I'd prefer them to autograd:

| Parameter | ∂y/∂θ |
|---|---|
| a_m | s_m / a_m |
| d_m | -t · s_m |
| g | -t² · Σ_m s_m |
| Δf_m | i·2π·t · s_m (multiply by the Hz/ppm factor if `f_shifts` is stored in ppm) |
| φ0 | i·y (multiply by π/180, because MRS-Sim uses degrees via `deg2rad`) |
| φ1 | i·(ν − ν_ref)·Y(ν) in the frequency domain (check MRS-Sim's `phi1_ref` units) |

Then FFT each column, crop to the window, and stack real and imaginary parts:

    J_r = [Re J; Im J]   (2M × P)
    F   = J_rᵀ J_r / σ²

An autograd alternative is `torch.func.jacfwd` on a pure function θ → cropped spectrum,
vmapped over the batch. It is simpler to keep in sync with `forward()`, but slower. Use it
at least once to check the analytic Jacobian.

Check the units: the CRLBs should come out in the same units as the stored `params`
columns, which are amplitudes as sampled, `d` in s⁻¹, `g` in s⁻², and shifts and phases as stored.

## 4. Inversion and conditioning

- F is often ill-conditioned because of strongly overlapping signals: Cr/PCr/CrCH2, Glu/Gln/GSH, NAA/NAAG, GPC/fCho/PE, the MM components, and sI/mI/Gly.
- Use a Cholesky decomposition with a fallback to `pinv`, and export cond(F) per spectrum.
- Flag spectra where cond(F) > ~1e12 rather than silently reporting huge CRLBs.
- Also report CRLBs for the usual combinations through the gradient vector w:

      Var(w·θ) = wᵀ F⁻¹ w

  Examples: tCr = Cr + PCr, tNAA = NAA + NAAG, tCho = GPC + fCho, Glx = Glu + Gln. Combinations often have much smaller CRLBs than their parts.
- Amplitudes with a true value near 0 make %CRLB explode. Export the absolute CRLB as well, and don't clip it.

## 5. Where it would go in the code

- `PhysicsModel.crlb(params, basis, sigma_f, ppm_window, param_set)` returns:
  - `crlb_abs` [bS, P]
  - `crlb_pct` [bS, P]
  - `cond` [bS]
  - `labels` [P]
- Call it in `forward()` right after noise generation, where `std_dev` (σ_f) and the noiseless, broadened basis signals are already available. Before the `SNR` block is a good spot.
- Return it alongside `SNR`, e.g. as `CRLB = {'abs', 'pct', 'cond', 'labels', 'combos'}`. Then add it to `compile_outputs`, `simulate()`'s concatenation (`concat_dict` handles nested dicts now) and `_save`.
- Memory: for set C, P = 93 and M ≈ 1000 cropped points, so J is about 93×2000 floats per spectrum. That is trivial per spectrum; do it in the same 1000-spectrum steps.

## 6. Validation

1. **Set A against the closed form.** σ²(BᴴB)⁻¹ should match to machine precision.
2. **Monte Carlo.** For a handful of θ, add K = 500 noise realisations and fit with a local optimiser (LM) started at the truth, using the same parameter set and window. The empirical std of the estimates should match the CRLB within a few percent at moderate SNR. At low SNR the fit can be biased and the CRLB is not reached.
3. **Scaling.** CRLB ∝ 1/SNR for fixed θ.
4. **Compare with fitted CRLBs.** Run Osprey/FSL-MRS on a few simulated spectra and compare their CRLBs.
   - Fitted CRLBs use estimated θ and residual-based σ, and usually include baseline terms, so they are typically larger.
   - The oracle CRLB is a lower bound for an unbiased estimator, not a prediction of fit CRLBs.

## 7. Checklist for comparing with your implementation

- [ ] Same domain, same ppm window, same σ definition (frequency vs time domain; σ per channel)?
- [ ] Same parameter set (A/B/C), and baseline treated as known or estimated?
- [ ] Derivative scaling for phases (deg vs rad) and shifts (Hz vs ppm vs rad/s)?
- [ ] Real/imaginary stacking, or `Re(JᴴJ)`, with a factor of 2 or not? This depends on whether σ² is per channel.
- [ ] Inversion method, and handling of ill-conditioned F?
- [ ] Relative CRLB denominator: true value, or estimated value?
- [ ] Combination CRLBs (tCr, tNAA, tCho, Glx) via wᵀF⁻¹w, not by summing individual CRLBs?

## 8. Related changes already made in this repository

The metabolite-level SNRs (`SNR['spectral']`, `SNR['power']`) were fixed. Both are now
linear SNRs and use the same σ definitions as above:

- **spectral:** max(real(spectrum of the metabolite)) / σ_f
- **power:** |FID[0]| of the metabolite / σ_t

The target SNR is now treated as linear (it was 10^(SNR/10)).

## 9. Comparison with the existing implementation on `origin/V2.0` (`src/crlb.py`)

There is an existing implementation on `origin/V2.0`:
- **Code:** `src/crlb.py` and `PhysicsModel.forward(..., compute_crlb=True, crlb_include_params=..., crlb_exclude_params=...)`, last commit ad8662c.
- **Branch:** V2.0 is 48 commits ahead of 6405cde and is not merged into `main`.
- **This review:** I read the code only; I didn't run it.

What matches this note:
- The Jacobian comes from autograd (`vmap(jacrev(...))`).
- The observation is the stacked real/imaginary spectrum.
- F = JᵀJ/σ², inverted with `pinv`.
- Parameter families can be included or excluded, and excluded ones are held fixed at their true values.
- φ0 and φ1 are in degrees.
- Shifts go from ppm to rad/s.
- Baseline spline coefficients are included as nuisance parameters, which is more complete than this note's default.

Points to check:
1. **It returns a variance.** `crlb = diag(pinv(F))` is a variance. The usual CRLB/%SD is `sqrt` of that.
2. **The domain and σ may not match.**
   - The observation is the FFT spectrum, frequency domain over the full length L, with no crop to `cropRange`.
   - σ is `noise_vec.std(dim=-1)`, and in `main` `noise_vec` is time-domain noise.
   - If that holds on V2.0 too, the variance is too small by a factor of N (2048), so the std is too small by √N ≈ 45. That is the same factor that affected `SNR['spectral']`.
3. **The model normalises itself.** It divides the observation by its own max |spectrum|, which depends on θ, before differentiating. σ would then need to be in the same normalised units. The normalisation also makes the CRLBs of amplitudes and of the overall scale depend on each other.
4. **`g` is per line.** The 30 per-line `g` values are all estimated by default. In the COWS simulations `g` is one shared value broadcast to all lines, and Osprey fits it that way. Estimating 30 Gaussian widths inflates every CRLB.
5. **The tests don't check values.** The tests check shapes, vmap/jacrev and the fixed-parameter logic. None checks values against the closed form (set A) or a Monte Carlo fit.
6. **The SNR code differs.** V2.0 also switched to a linear target SNR, but its `pSNR`/`sSNR` code is different from the fix made on `main` here.

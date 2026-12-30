"""Write a simulated MRS-Sim dataset (.mat) as NIfTI-MRS (standard v0.9+), using the reference `nifti_mrs` package.

Layout of the files written next to the .mat file:
    <stem>.nii.gz                 noisy FIDs
    <stem>_noise_free.nii.gz      the same signal without noise (every other effect included), when present
    <stem>_ground_truth.nii.gz    the ground-truth fit: metabolites + MMs before the global phase, global
                                  frequency shift, transient drifts, eddy currents, apodization, baseline
                                  and residual water ('spectral_fit' of the physics model)
    <stem>_baseline.nii.gz        the spectral baselines, when simulated
    <stem>_residual_water.nii.gz  the residual water signals, when simulated

Data shape (x, y, z, t, [coils]) = (N, 1, 1, Ns, [C]) (JTL 30.12.26: the spectra used to be in a higher
dimension, DIM_USER_0; they are now voxels along x, so dims 5-7 stay free):
    dim 1  the N independent simulated spectra, in the same order as the .mat file
    dim 4  time domain, pixdim = dwell time = 1 / spectral width
    dim 5  DIM_COIL when transients (multi-coil) were simulated

Every file carries the user-defined field "SyntheticData" (src/NIfTIMRS/synthetic.py): the components that
were simulated and the names of the other files; the noisy file also holds the ground-truth parameters, the
per-basis-function SNRs and the oracle CRLBs of every spectrum.

NIfTI-MRS stores time-domain FIDs. When MRS-Sim saved spectra (fftshift(fft(fid)), the default) the FIDs are
recovered by the inverse transform; when it saved FIDs (config "fids": true) they are used as they are. The
data are conjugated to the NIfTI-MRS frequency convention. No frequency re-referencing is applied: readers
place the receiver centre at 4.65 ppm (1H), which is where the basis simulations put it.
"""
import datetime
import subprocess
from pathlib import Path

import numpy as np

from . import synthetic

H1_CENTRE_PPM = 4.65


def _git_commit(repo: Path) -> str:
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=repo, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return 'unknown'


def _complex_last(arr: np.ndarray) -> np.ndarray:
    """(..., 2|3, Ns) real/imag[/magnitude] channels -> complex (..., Ns)."""
    return arr[..., 0, :] + 1j * arr[..., 1, :]


def spectra_to_fids(spec: np.ndarray, ppm: np.ndarray, cf_mhz: float, sw_hz: float,
                    is_fid: bool = False) -> np.ndarray:
    """Complex MRS-Sim spectra (or FIDs) (..., Ns) -> NIfTI-MRS FIDs (..., Ns)."""
    n = spec.shape[-1]
    if is_fid:
        fid = spec
    else:
        if ppm is None or len(ppm) != n:
            raise ValueError('the saved spectra have no matching ppm axis')
        span_hz = (ppm[-1] - ppm[0]) * cf_mhz * n / (n - 1)
        if abs(span_hz - sw_hz) > 0.01 * sw_hz:
            raise ValueError(f'the saved spectra cover {span_hz:.0f} Hz but the spectral width is {sw_hz:.0f} Hz '
                             '(cropped or resampled spectra cannot be turned back into FIDs; '
                             'turn resampling off for NIfTI-MRS export)')
        fid = np.fft.ifft(np.fft.ifftshift(spec, axes=-1), axis=-1)
    fid = np.conj(fid)                                   # MRS-Sim: ppm rises with index; NIfTI-MRS: it falls
    return fid.astype(np.complex64)


def export(mat_path, cfg: dict = None, out_stem: str = None, validate: bool = True) -> list:
    """Convert one MRS-Sim .mat file. Returns the paths written."""
    from nifti_mrs.create_nmrs import gen_nifti_mrs_hdr_ext
    from nifti_mrs.hdr_ext import Hdr_Ext
    from nifti_mrs.validator import validate_nifti_mrs

    from src.aux import loadmat_as_dict

    mat_path = Path(mat_path)
    with open(mat_path, 'rb') as fh:
        d = loadmat_as_dict(fh)
    hdr = d['header']
    if not cfg and mat_path.with_name('config_used.json').exists():   # converting an existing dataset
        import json
        cfg = json.loads(mat_path.with_name('config_used.json').read_text())
    cfg = cfg or {}
    cf = float(hdr['carrier_frequency'])                 # MHz
    sw = float(hdr['spectralwidth'])
    ppm = np.asarray(d.get('ppm', hdr.get('ppm')), dtype=float).ravel()
    is_fid = bool(cfg.get('fids', False))

    # 'spectra': [noisy, noise-free] along axis 1, both with every effect. 'spectral_fit': the same slots of
    # the ground-truth fit (no global phase / shift, transient drifts, eddy currents, apodization or offsets).
    # JTL 30.12.26: the noise-free file used to be written from spectral_fit[:, 1].
    # Shapes: (N, 2, [transients,] re/im[/mag], Ns). Baselines and residual water: (N, re/im, Ns), always
    # spectra (they are added in the frequency domain), whatever "fids" says.
    stem = out_stem or mat_path.stem
    spectra = np.asarray(d['spectra'])
    signals = [('', spectra[:, 0], 'noisy', is_fid)]
    if spectra.ndim >= 4 and spectra.shape[1] > 1:
        signals.append(('_noise_free', spectra[:, 1], 'noise_free', is_fid))
    fit = d.get('spectral_fit')
    if isinstance(fit, np.ndarray) and fit.ndim >= 4:
        signals.append(('_ground_truth', fit[:, 1] if fit.shape[1] > 1 else fit[:, 0], 'ground_truth', is_fid))
    for key in ('baselines', 'residual_water'):
        a = d.get(key)
        if isinstance(a, np.ndarray) and a.size and a.shape[0] == signals[0][1].shape[0]:
            a = a.reshape(a.shape[0], -1, a.shape[-2], a.shape[-1])[:, 0]
            what = 'baseline' if key == 'baselines' else 'residual_water'
            signals.append(('_' + what, a, what, False))
    signals = [(sfx, spectra_to_fids(_complex_last(a), ppm, cf, sw, is_fid=fid_in), what)
               for sfx, a, what, fid_in in signals]
    files = {what: stem + sfx + '.nii.gz' for sfx, _, what in signals}

    repo = Path(__file__).resolve().parents[2]
    commit = _git_commit(repo)
    rep = cfg.get('reporting', {}) if isinstance(cfg.get('reporting'), dict) else {}
    report = synthetic.report_name(mat_path, cfg)
    full = synthetic.build(d, cfg, files, commit=commit, report=report)
    names = full['Components']['Metabolites'] + full['Components']['MacromoleculesLipids']
    out = []
    for suffix, x, what in signals:                     # x: (N, [C], Ns)
        coils = x.ndim == 3 and x.shape[1] > 1
        if x.ndim == 3 and not coils:
            x = x[:, 0]
        if coils:
            data = np.transpose(x, (0, 2, 1))[:, None, None]         # (N,1,1,Ns,C)
        else:
            data = x[:, None, None]                                   # (N,1,1,Ns)

        h = Hdr_Ext(cf, '1H', dimensions=data.ndim)
        if coils:
            h.set_dim_info(0, 'DIM_COIL', info='simulated transients (coil channels)')
        if hdr.get('TE') is not None:
            h.set_standard_def('EchoTime', float(hdr['TE']) / 1000.0)
        tr = rep.get('TR_ms')
        if isinstance(tr, (int, float)) and tr > 0:
            h.set_standard_def('RepetitionTime', float(tr) / 1000.0)
        if rep.get('sequence_name'):
            h.set_standard_def('SequenceName', str(rep['sequence_name']))
        h.set_standard_def('ConversionMethod', f'MRS-Sim (https://github.com/JohnLaMaster/MRS-Sim, commit {commit})')
        h.set_standard_def('ConversionTime', datetime.datetime.now().isoformat(timespec='seconds'))
        h.set_standard_def('OriginalFile', [mat_path.name])
        if hdr.get('centerFreq') is not None:
            h.set_user_def('MRSSim_header_centerFreq', float(hdr['centerFreq']),
                           'centerFreq (ppm) in the basis-set header used for the .mat ppm axis')
        # JTL 30.12.26: replaced by SyntheticData
        # h.set_user_def('MRSSim_signal', what, 'Which MRS-Sim output this file holds')
        # h.set_user_def('MRSSim_parameters', mat_path.name.replace('.mat', '') + ' (params, quantities, SNR)',
        #                'Ground-truth parameters for every spectrum are in the .mat file / _sampled_parameters.mat')
        if what == 'noisy':
            field = dict(full)
        else:
            field = synthetic.summary(cfg, names, files, commit, report, signal=what)
        h.set_user_def('SyntheticData', field, synthetic.DESCRIPTION)

        img = gen_nifti_mrs_hdr_ext(data, 1.0 / sw, h, no_conj=True)
        if validate:
            validate_nifti_mrs(img)
        p = mat_path.with_name(stem + suffix + '.nii.gz')
        img.save(p)
        out.append(p)
    return out

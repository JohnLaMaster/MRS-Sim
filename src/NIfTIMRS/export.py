"""Write a simulated MRS-Sim dataset (.mat) as NIfTI-MRS (standard v0.9+), using the reference `nifti_mrs` package.

Layout of the files written next to the .mat file:
    <stem>.nii.gz             noisy FIDs
    <stem>_noise_free.nii.gz  the same FIDs without noise (ground truth), when present

Data shape (x, y, z, t, [coils,] spectra) = (1, 1, 1, Ns, [C,] N):
    dim 4  time domain, pixdim = dwell time = 1 / spectral width
    dim 5  DIM_COIL when transients (multi-coil) were simulated
    last   DIM_USER_0: the N independent simulated spectra, in the same order as the .mat file

NIfTI-MRS stores time-domain FIDs. When MRS-Sim saved spectra (fftshift(fft(fid)), the default) the FIDs are
recovered by the inverse transform; when it saved FIDs (config "fids": true) they are used as they are. The
data are conjugated to the NIfTI-MRS frequency convention. No frequency re-referencing is applied: readers
place the receiver centre at 4.65 ppm (1H), which is where the basis simulations put it.
"""
import datetime
import subprocess
from pathlib import Path

import numpy as np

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
    cfg = cfg or {}
    cf = float(hdr['carrier_frequency'])                 # MHz
    sw = float(hdr['spectralwidth'])
    ppm = np.asarray(d.get('ppm', hdr.get('ppm')), dtype=float).ravel()
    is_fid = bool(cfg.get('fids', False))

    # 'spectra' slot 0 holds the noisy signal; the noise-free ground truth is slot 1 of 'spectral_fit'.
    # Shapes: (N, 2, [transients,] re/im[/mag], Ns).
    signals = [('', np.asarray(d['spectra'])[:, 0], 'noisy')]
    fit = d.get('spectral_fit')
    if isinstance(fit, np.ndarray) and fit.ndim >= 4 and fit.shape[1] > 1:
        signals.append(('_noise_free', fit[:, 1], 'noise-free (ground truth)'))
    signals = [(sfx, spectra_to_fids(_complex_last(a), ppm, cf, sw, is_fid=is_fid), what) for sfx, a, what in signals]

    repo = Path(__file__).resolve().parents[2]
    commit = _git_commit(repo)
    rep = cfg.get('reporting', {}) if isinstance(cfg.get('reporting'), dict) else {}
    out = []
    stem = out_stem or mat_path.stem
    for suffix, x, what in signals:                     # x: (N, [C], Ns)
        coils = x.ndim == 3 and x.shape[1] > 1
        if x.ndim == 3 and not coils:
            x = x[:, 0]
        if coils:
            data = np.transpose(x, (2, 1, 0))[None, None, None]      # (1,1,1,Ns,C,N)
        else:
            data = np.transpose(x, (1, 0))[None, None, None]         # (1,1,1,Ns,N)

        h = Hdr_Ext(cf, '1H', dimensions=data.ndim)
        if coils:
            h.set_dim_info(0, 'DIM_COIL', info='simulated transients (coil channels)')
            h.set_dim_info(1, 'DIM_USER_0', info='independent simulated spectra (same order as the .mat file)')
        else:
            h.set_dim_info(0, 'DIM_USER_0', info='independent simulated spectra (same order as the .mat file)')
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
        h.set_user_def('MRSSim_signal', what, 'Which MRS-Sim output this file holds')
        if hdr.get('centerFreq') is not None:
            h.set_user_def('MRSSim_header_centerFreq', float(hdr['centerFreq']),
                           'centerFreq (ppm) in the basis-set header used for the .mat ppm axis')
        h.set_user_def('MRSSim_parameters', mat_path.name.replace('.mat', '') + ' (params, quantities, SNR)',
                       'Ground-truth parameters for every spectrum are in the .mat file / _sampled_parameters.mat')

        img = gen_nifti_mrs_hdr_ext(data, 1.0 / sw, h, no_conj=True)
        if validate:
            validate_nifti_mrs(img)
        p = mat_path.with_name(stem + suffix + '.nii.gz')
        img.save(p)
        out.append(p)
    return out

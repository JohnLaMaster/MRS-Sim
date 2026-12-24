# `mrs-fitparams` v1.0: mockup

A proposal for one file format for spectral-fitting results, written by Osprey
(and later other fitting software) and read by MRS-Sim. The example values come
from `OCC-processed/sub-01/ses-01/mrs/osprey_params/fitting_parameters.mat`,
converted where the units differ. This is a draft for discussion, not a spec.

Reference implementation in Python: [src/fitparams.py](../src/fitparams.py)
(read, write, validate, and conversion of Osprey's older exports; tests in
[tests/test_fitparams.py](../tests/test_fitparams.py)).

```
python -m src.fitparams info     FILE.mat
python -m src.fitparams validate FILE.mat ...
python -m src.fitparams convert  fitting_parameters.mat sub-01_desc-fitparams.mat
```

## 1. One file, header inside

NIfTI-MRS keeps its JSON header *inside* the `.nii` file, as a header extension.
A `.mat` file has no extension slot, so the same idea is done with a variable:
the JSON text is stored as a char variable `fitparams_json` in the same `.mat`
file, and that embedded text is the authoritative copy.

* Everything is in one file, so the header cannot get lost or out of sync.
* It reads with `jsondecode(S.fitparams_json)` in MATLAB and with
  `json.loads(...)` in Python.
* Optional: the same text also written as a BIDS sidecar
  (`…_fitparams.json` next to the file), for tools that index the JSON files.
  The embedded copy wins if they differ.

The JSON describes everything, including names, units, conventions and array
shapes. The `.mat` file holds only numbers.

## 2. File location and name

```
<bids_root>/derivatives/osprey/dataset_description.json
<bids_root>/derivatives/osprey/sub-01/ses-01/mrs/sub-01_ses-01_acq-OCC_desc-fitparams_svs.mat
```

This follows BIDS derivatives:

* One folder per pipeline (`derivatives/osprey/`), containing a
  `dataset_description.json` with `DatasetType: derivative` and `GeneratedBy`.
* Below it, the data's own folder is mirrored (`sub-01/ses-01/mrs/`).
* The file name keeps the source file's entities and suffix and adds
  `desc-fitparams`.
* There is one file per dataset; all voxels of an MRSI dataset share one file.

Another fitting program writes to its own folder, e.g. `derivatives/fsl-mrs/…`,
with the same file name.

## 3. Layout of the `.mat` file

```
sub-01_ses-01_OCC_fitparams.mat
├── fitparams_json        char      the JSON header (section 4)
├── axes
│   ├── ppm               [1×4096]  ppm
│   └── t                 [1×4096]  s
└── spectra               struct, one field per fitted spectrum (id from the header)
    └── metab
        ├── ampl          [1×30]    a.u.
        ├── lorentz_d     [1×30]    s⁻¹
        ├── gauss_g       [1×1]     s⁻²     ([1×2] when metabolites and MM have their own)
        ├── freq_shift    [1×30]    Hz
        ├── global_shift  [1×1]     Hz
        ├── ph0           [1×1]     rad
        ├── ph1           [1×1]     rad/ppm
        ├── lineshape     [1×7]     -       (convolution kernel)
        ├── baseline      [1×4096]  a.u.    (curve on axes.ppm: works in any software)
        ├── baseline_coef [1×12]    -       (native spline coefficients, optional)
        ├── ecc_phase     [1×4096]  rad     (Klose eddy-current phase that was removed; NaN if none)
        ├── crlb          [1×30]    a.u.    (optional)
        ├── jacobian      [442×112] -       (optional)
        └── qm
            ├── snr       [1×1]     -
            ├── fwhm_Hz   [1×1]     Hz
            └── ...
```

Shape rule: every array is `[n_voxels × n_items]`, so a single voxel is
`[1 × n]` and MRSI is `[n_voxels × n]`. The voxel grid and indices are stored in
the header.

## 4. The embedded header (`fitparams_json`)

```json
{
  "format": "mrs-fitparams",
  "format_version": "1.0",

  "generated_by": {
    "name": "Osprey",
    "version": "2.9.6",
    "model": "Osprey LCM (fit_Osprey)",
    "options": { "fitRange_ppm": [0.5, 4.0], "baseline_knot_spacing_ppm": 0.4 },
    "date": "2026-12-23T10:41:00Z"
  },

  "source": {
    "data": "sub-01/ses-01/mrs/sub-01_ses-01_OCC.nii.gz",
    "reference": "sub-01/ses-01/mrs/sub-01_ses-01_OCC_Water.nii.gz",
    "relative_to": "bids_root",
    "bids": { "sub": "01", "ses": "01", "acq": "OCC" },
    "basis_set": "BASIS_sLASER_TE26_COWS_MM_Osprey.mat"
  },

  "acquisition": {
    "nucleus": "1H",
    "B0_T": 2.8950,
    "spectrometer_frequency_MHz": 123.263,
    "ppm_reference": 4.65,
    "spectral_width_Hz": 4000.0,
    "dwell_time_s": 0.00025,
    "n_points": 4096,
    "TE_s": 0.026,
    "sequence": "sLASER",
    "editing": "none"
  },

  "voxels": {
    "n": 1,
    "dims": [],
    "indices": [[0]]
  },

  "model": {
    "equation": "S(f) = exp(i(ph0 + ph1*(ppm - ph1_pivot_ppm))) * [ conv(lineshape, FFT{ sum_k ampl_k * b_k(t) * exp(-lorentz_d_k t - gauss_g[group_k] t^2) * exp(+i 2 pi freq_shift_k t) }) + baseline ]",
    "frequency_sign": "positive freq_shift moves a peak to higher ppm",
    "ph1_pivot_ppm": 4.68,
    "gauss_groups": ["metabolite", "macromolecule"],
    "basis_prebroadening_s-1": 0.0
  },

  "basis": [
    { "name": "Asc",  "type": "metabolite", "aliases": ["Ascorbate"] },
    { "name": "Asp",  "type": "metabolite" },
    { "name": "Cr",   "type": "metabolite" },
    { "name": "...",  "type": "metabolite" },
    { "name": "MM09", "type": "macromolecule", "ppm": 0.90 },
    { "name": "...",  "type": "macromolecule" },
    { "name": "MM38", "type": "macromolecule", "ppm": 3.80 }
  ],

  "spectra": [
    {
      "id": "metab",
      "kind": "unedited",
      "nifti_mrs_dims": {},
      "parameters": {
        "ampl":          { "unit": "a.u.",    "scope": "basis",  "items": "basis" },
        "lorentz_d":     { "unit": "s-1",     "scope": "basis",  "items": "basis" },
        "gauss_g":       { "unit": "s-2",     "scope": "group",  "items": "model.gauss_groups",
                           "native": { "name": ["gaussLB", "gaussLBMM"], "unit": "s-2 (Osprey labels it Hz^2)",
                                       "convert": "same value; gaussLBMM only in the MMExp model" } },
        "freq_shift":    { "unit": "Hz",      "scope": "basis",  "items": "basis",
                           "native": { "name": "freqShift", "unit": "rad/s (Osprey labels it Hz)",
                                       "convert": "Hz = -native / (2*pi)" } },
        "global_shift":  { "unit": "Hz",      "scope": "global",
                           "native": { "name": "global_freqShift (QM refShift)" } },
        "ph0":           { "unit": "rad",     "scope": "global",
                           "native": { "name": "ph0", "unit": "deg", "convert": "rad = deg * pi/180" } },
        "ph1":           { "unit": "rad/ppm", "scope": "global",
                           "native": { "name": "ph1", "unit": "deg/ppm", "convert": "rad/ppm = deg/ppm * pi/180" } },
        "lineshape":     { "unit": "-",       "scope": "global", "note": "normalised convolution kernel" },
        "baseline":      { "unit": "a.u.",    "scope": "global", "items": "axes.ppm" },
        "baseline_coef": { "unit": "-",       "scope": "global",
                           "basis": { "type": "cubic B-spline", "knot_spacing_ppm": 0.4 } },
        "crlb":          { "unit": "a.u.",    "scope": "basis",  "items": "basis", "optional": true },
        "jacobian":      { "unit": "-",       "optional": true }
      },
      "qm": {
        "snr":            { "unit": "-",  "of": "Cr" },
        "fwhm_Hz":        { "unit": "Hz", "of": "Cr" },
        "water_fwhm_Hz":  { "unit": "Hz" },
        "residual_water": { "unit": "a.u." },
        "rel_residual":   { "unit": "-" },
        "fit_residual":   { "unit": "-" }
      }
    }
  ],

  "processing": [
    { "Method": "Eddy current correction",
      "Details": "ECC (Klose 1990), reference = raw_ref",
      "applied": true,
      "parameter": "ecc_phase", "unit": "rad",
      "note": "phase of the water FID, removed from the data as exp(-i*ecc_phase)" },
    { "Method": "Frequency and phase correction", "Details": "...",
      "note": "copied from the NIfTI-MRS ProcessingApplied list of the processed data" }
  ],

  "uncertainty": {
    "method": "CRLB",
    "posterior": null
  }
}
```

Example values in the arrays (first entries; native Osprey value → standard value):

| Variable | Osprey (native) | Standard | Unit |
|---|---:|---:|---|
| `ampl` (Asc, Asp, Cr) | 0.1931, 1.8639, 1.5712 | same | a.u. |
| `lorentz_d` (Asc, Asp, Cr) | 2.4569, 2.3409, 2.3866 | same | s⁻¹ |
| `gauss_g` | 5.8816 | same | s⁻² |
| `freq_shift` (Asc, Asp, Cr) | 0.0633, −0.0248, −0.0361 | −0.0101, 0.0039, 0.0057 | Hz |
| `global_shift` | −4.8543 | same | Hz |
| `ph0` | 1.4177 deg | 0.0247 | rad |
| `ph1` | −10.0281 deg/ppm | −0.1750 | rad/ppm |
| `qm.snr` | 62.91 | same | - |
| `qm.fwhm_Hz` | 4.999 | same | Hz |

## 5. Other spectrum types (MEGA-PRESS example)

Edited data adds more entries to `spectra`. Each entry has its own fitted
parameters and uses the same parameter definitions:

```json
"acquisition": { "...": "...", "editing": "MEGA", "edit_target": "GABA", "edit_ppm": [1.9, 7.5] },
"spectra": [
  { "id": "A",     "kind": "edit-off", "nifti_mrs_dims": { "DIM_EDIT": 0 }, "parameters": { "...": "..." } },
  { "id": "diff1", "kind": "difference", "of": ["B", "A"],       "parameters": { "...": "..." } },
  { "id": "sum",   "kind": "sum",        "of": ["A", "B"],       "parameters": { "...": "..." } }
]
```

The `.mat` file then holds `spectra.A`, `spectra.diff1` and `spectra.sum`, each
with the same layout as `spectra.metab` above. The same scheme covers:

* **HERMES / HERCULES:** `diff1`, `diff2`, `sum`.
* **Multi-TE or dynamic data:** one entry per TE or block, tagged with
  `DIM_DYN` / `DIM_INDIRECT_0`.
* **Other nuclei:** `acquisition.nucleus = "31P"`.
* **MRSI:** `voxels.n > 1`, and every array has one row per voxel.

## 6. Reading it

```matlab
S   = load('sub-01_ses-01_OCC_fitparams.mat');
hdr = jsondecode(S.fitparams_json);
names = {hdr.basis.name};
naa_shift_Hz = S.spectra.metab.freq_shift(:, strcmp(names, 'NAA'));
```

```python
import json, scipy.io as sio
S   = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
hdr = json.loads(S['fitparams_json'])
assert hdr['format'] == 'mrs-fitparams' and hdr['format_version'].startswith('1.')
names = [b['name'] for b in hdr['basis']]
shift_Hz = S['spectra'].metab.freq_shift          # already Hz, sign stated in hdr['model']
```

## Decisions and findings

1. **`ph1` pivot: 4.68 ppm, not Cr.** It is hard-coded as `pivotPoint = 4.68`
   in every Osprey fit model (`fit_OspreyPrelimStep2.m:300`,
   `fit_OspreyParamsToModel.m:118`, …), applied as
   `exp(1i*ph1*(ppm - 4.68))` with `ph1` converted from deg/ppm to rad/ppm.
   `ph0` is applied as `exp(+1i*ph0)`.
2. **Gaussian term: confirmed.** The basis functions are multiplied by
   `exp(-1i*freqShift*t) .* exp(-lorentzLB*t) .* exp(-gaussLB*t.*t)`, so
   `gaussLB` is g in s⁻² (Osprey's comments say Hz²) and `lorentzLB` is d in s⁻¹.
   MRS-Sim's current reading is correct.
3. **BIDS:** `derivatives/osprey/…` with `dataset_description.json` and
   `desc-fitparams` names (section 2).
4. **Container: MAT v7, saved with `-v7` explicitly.**
   * It is readable and writable without MATLAB: scipy (Python), R.matlab (R),
     MAT.jl (Julia), matio (C/C++), Octave. Other fitting programs can write it,
     not only read it.
   * v7.3 is HDF5 but uses MATLAB's own encoding for structs and text. Writing it
     correctly from other languages is awkward.
   * The 2 GB-per-variable limit of v7 is far above a fit result.
   * Because the JSON header plus the array tree fully define the content, a
     plain HDF5 (`.h5`) version of the same tree can be added later without
     changing the format.

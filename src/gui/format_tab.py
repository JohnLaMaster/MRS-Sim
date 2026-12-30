"""Documentation tab: what the NIfTI-MRS export writes (src/NIfTIMRS/export.py, synthetic.py) and what the per-spectrum
metrics in its SyntheticData field mean (metabolite SNRs, oracle CRLBs)."""
from html import escape

from nicegui import ui

from .. import signal_model as sm

DOI_NIFTI_MRS = 'https://doi.org/10.1002/mrm.29418'     # Clarke et al., Magn Reson Med 2022
DOI_MRS_SIM = 'https://doi.org/10.1002/nbm.70130'       # LaMaster et al., NMR Biomed 2025
DOI_CRLB = 'https://doi.org/10.1002/nbm.698'            # Cavassila et al., NMR Biomed 2001

FILES = [
    ('<stem>.nii.gz', 'noisy', 'The simulated data: every simulated component and effect, plus noise. '
                               'The only file with the per-spectrum values (Parameters, mSNRs, oracle CRLBs).'),
    ('<stem>_noise_free.nii.gz', 'noise_free', 'The same signal without the noise; every other effect included.'),
    ('<stem>_ground_truth.nii.gz', 'ground_truth',
     'The ground-truth fit: metabolites and MMs with their amplitudes, line broadening, B0 inhomogeneity, '
     'per-component frequency shifts, transient copies and coil sensitivities. No global phase, global '
     'frequency shift, transient drifts, eddy currents, apodization, baseline or residual water.'),
    ('<stem>_baseline.nii.gz', 'baseline', 'The baseline as it was added to the spectrum, before the later '
                                           'effects listed above. Only when baselines were simulated.'),
    ('<stem>_residual_water.nii.gz', 'residual_water', 'The residual water as it was added, likewise. Only when '
                                                       'residual water was simulated.'),
]

DIMS = [
    ('1 (x)', 'the N simulated spectra; voxel i is spectrum i of the .mat file'),
    ('2, 3 (y, z)', '1'),
    ('4 (t)', 'time: the FID, N<sub>s</sub> points; pixdim = dwell time = 1 / spectral width'),
    ('5', 'DIM_COIL, only when transients (coil channels) were simulated'),
    ('6, 7', 'free (kept for future 2D / 3D or edited simulations)'),
]

TOP = [
    ('Simulator', '"MRS-Sim"'),
    ('Version', 'git commit of the code that wrote the file'),
    ('Signal', 'which signal this file holds: noisy, noise_free, ground_truth, baseline or residual_water'),
    ('SpectraDimension', '1: the spectra run along x'),
    ('Components', 'Metabolites, MacromoleculesLipids (basis-set spelling), Baseline, ResidualWater '
                   '(true / false), Transients (1 without coils), EddyCurrents'),
    ('Files', 'the file name of each signal of this dataset'),
    ('Report', 'the MRSsynMRS report, when one was written'),
    ('Parameters', 'ground-truth parameters of every spectrum (noisy file only)'),
    ('SpectralMSNR, PowerMSNR', 'metabolite SNRs of every spectrum (noisy file only)'),
    ('OracleCRLB', 'oracle Cramér–Rao lower bounds of every spectrum (noisy file only)'),
]

PARAMS = [
    ('{C}_ampl', 'amplitude of component C', 'a.u.'),
    ('{C}_lb', 'Lorentzian broadening d in exp(−d t); FWHM in Hz = d / π', 's-1'),
    ('gb_met, gb_mm', 'Gaussian broadening g in exp(−g t²), shared by the metabolites / by the MMs and lipids', 's-2'),
    ('fs, {C}_fs', 'global frequency shift; frequency shift of C', 'Hz'),
    ('snr', 'target SNR the noise level was set from', '1'),
    ('phi0, phi1', 'zero- and first-order phase', 'deg, deg/ppm'),
    ('b0, b0_dx, b0_dy, b0_dz', 'B0 inhomogeneity', 'Hz'),
    ('ecc_A, ecc_tc', 'eddy currents: amplitude, time constant', 'Hz, s'),
    ('trans{kk}_snr, _sens, _fs, _phi0, _phi1', 'per transient (01, 02, …): SNR, coil sensitivity, '
                                                 'frequency drift, phase drifts', '1, 1, Hz, deg, deg/ppm'),
    ('{C}_mSNR', 'metabolite SNR (SpectralMSNR, PowerMSNR blocks)', '1'),
    ('tCr_ampl, …', 'combined amplitudes (tCr, tNAA, tCho, Glx; OracleCRLB block)', 'a.u.'),
    ('bl_re01, bl_im01, …', 'baseline spline coefficients, nuisance parameters (OracleCRLB block)', 'a.u.'),
]

EXAMPLE = '''"SyntheticData": {
  "Simulator": "MRS-Sim",  "Signal": "noisy",  "SpectraDimension": 1,
  "Components": {"Metabolites": ["Asc", "Asp", "Cr", ...], "MacromoleculesLipids": ["MM09", ...],
                 "Baseline": true, "ResidualWater": true, "Transients": 1, "EddyCurrents": false},
  "Files": {"noisy": "dataset_spectra_0.nii.gz", "noise_free": "dataset_spectra_0_noise_free.nii.gz", ...},
  "Parameters": {"Keys":   ["Asc_ampl", ..., "NAA_lb", ..., "gb_met", "snr"],
                 "Units":  ["a.u.",     ..., "s-1",    ..., "s-2",    "1"],
                 "Values": [[0.912, ..., 13.7, ..., 41.2, 18.3],      <- spectrum 0
                            [1.204, ..., 11.9, ..., 37.8, 25.1], ...]},
  "SpectralMSNR": {"Keys": ["Asc_mSNR", ...], "Units": ["1", ...], "Values": [[...], ...]},
  "PowerMSNR":    {...},
  "OracleCRLB":   {"Keys": ["Asc_ampl", ..., "tCr_ampl", ..., "bl_re01", ...], "Units": [...], "Values": [...]}
}'''

READ = '''import json, nibabel as nib
img = nib.load('dataset_spectra_0.nii.gz')                     # shape (N, 1, 1, Ns)
sd = json.loads(img.header.extensions[0].get_content())['SyntheticData']
P = sd['Parameters']
naa = [row[P['Keys'].index('NAA_ampl')] for row in P['Values']]  # one value per spectrum'''

NOT_MODELED = ('residual water, B0 inhomogeneity, eddy currents, transient / coil combination, the global '
               'frequency shift (not identifiable together with the per-component shifts), apodization and '
               'zero-filling')


def _table(head, rows, mono_cols=(0,)):
    h = ''.join(f'<th>{x}</th>' for x in head)
    body = ''.join('<tr>' + ''.join(
        f'<td class="mono" style="white-space: nowrap">{escape(c)}</td>' if j in mono_cols else f'<td>{c}</td>'
        for j, c in enumerate(r)) + '</tr>' for r in rows)
    return f'<table class="ptable w-full" style="border-collapse: collapse"><tr>{h}</tr>{body}</table>'


def _eq(tex):
    return f'<div style="margin: 6px 0 6px 8px; font-size: 15px">{sm.mathml(tex)}</div>'


def _link(url, text):
    return f'<a href="{url}" target="_blank" style="color: var(--accent)">{text}</a>'


class FormatTab:
    """Static reference page; nothing here depends on the config."""

    def __init__(self, s=None, status=None):
        self.s, self.status = s, status

    def build(self):
        ui.add_css('.fmt-doc p { margin: 0 0 8px; } .fmt-doc ul { margin-bottom: 8px; }')
        with ui.row().classes('w-full no-wrap gap-4 items-start').style('max-width: 1500px; margin: 0 auto'):
            with ui.column().classes('gap-3').style('flex: 1; min-width: 0'):
                self.files()
                self.header_field()
            with ui.column().classes('gap-3').style('flex: 1; min-width: 0'):
                self.msnr()
                self.crlb()

    @staticmethod
    def panel(title, html):
        with ui.column().classes('panel w-full gap-2'):
            ui.label(title).classes('label-caps')
            ui.html(html, sanitize=False).classes('w-full fmt-doc').style('font-size: 13px; line-height: 1.5')

    def files(self):
        self.panel('NIfTI-MRS export · files', (
            '<p>With <b>NIfTI-MRS</b> ticked (Run &amp; Export tab), every <span class="mono">.mat</span> file '
            f'of a dataset is also written as NIfTI-MRS ({_link(DOI_NIFTI_MRS, "Clarke et al. 2022")}), '
            'checked with the reference validator. One dataset gives up to five files:</p>'
            + _table(['File', 'Signal', 'Holds'], FILES, mono_cols=(0, 1))
            + '<p style="margin-top: 8px">With the later effects switched off, ground_truth + baseline + '
              'residual_water = noise_free.</p>'
            '<p style="margin-top: 10px"><b>Data layout</b>, shape (N, 1, 1, N<sub>s</sub>[, C]): every file holds '
            'time-domain FIDs, conjugated to the NIfTI-MRS frequency convention, receiver centre at 4.65 ppm.</p>'
            + _table(['Dimension', 'Holds'], DIMS)
            + '<p style="margin-top: 8px">The standard header carries SpectrometerFrequency, ResonantNucleus (1H), '
              'EchoTime, and RepetitionTime and SequenceName when the report settings give them; '
              'ConversionMethod names MRS-Sim and the commit.</p>'))

    def header_field(self):
        self.panel('SyntheticData header field', (
            '<p>A user-defined field of the JSON header extension. Every file has the summary (Simulator to Report); '
            'the noisy file also has the per-spectrum blocks.</p>'
            + _table(['Key', 'Holds'], TOP)
            + '<p style="margin-top: 10px"><b>Blocks.</b> Parameters, SpectralMSNR, PowerMSNR and OracleCRLB each '
              'hold <span class="mono">Keys</span> (one name per value), <span class="mono">Units</span> (one '
              'per key) and <span class="mono">Values</span> [N spectra][keys]: row i is spectrum i, column j '
              'is Keys[j]; <span class="mono">null</span> = not available. Values have 7 significant digits.</p>'
              '<p><b>Keys</b> are <span class="mono">&lt;component&gt;_&lt;parameter&gt;</span>, or '
              '<span class="mono">&lt;parameter&gt;</span> for global values; the parameter is the part after the '
              'last underscore. Components keep the basis-set spelling (NAA, mI, MM09); a component with '
              'several spin lines gets <span class="mono">C-s1</span>, <span class="mono">C-s2</span>, …. Only '
              'simulated effects get keys. Frequencies are in Hz (the .mat file stores ppm).</p>'
            + _table(['Key', 'Meaning', 'Unit'], PARAMS, mono_cols=(0, 2))
            + '<p style="margin-top: 10px"><b>Example</b> (shortened):</p>'
            f'<pre class="mono raised" style="padding: 10px; font-size: 11.5px; overflow-x: auto">{escape(EXAMPLE)}</pre>'
            '<p><b>Reading it in Python:</b></p>'
            f'<pre class="mono raised" style="padding: 10px; font-size: 11.5px; overflow-x: auto">{escape(READ)}</pre>'))

    def msnr(self):
        self.panel('Metabolite SNR (mSNR)', (
            '<p>The target <span class="mono">snr</span> sets one noise level per spectrum, relative to the '
            'reference metabolite. The mSNRs then describe how far each basis function '
            '(metabolite, MM or lipid) stands above that noise. Both are linear (unit 1, not dB), one value per '
            'component and spectrum (<span class="mono">{C}_mSNR</span>).</p>'
            '<p>The signal is the component on its own, noise-free, with its amplitude, line broadening and B0 '
            'inhomogeneity but before frequency shifts, phase and the other artifacts. σ is the standard deviation of the noise that was '
            'added to that spectrum, in the real channel; with transients it is averaged over them, so the '
            'mSNR is that of one transient. Written when <b>Metabolite-level SNRs</b> is ticked.</p>'
            '<p style="margin-top: 8px"><b>Spectral mSNR</b> (block <span class="mono">SpectralMSNR</span>): peak '
            'height over the frequency-domain noise.</p>'
            + _eq(r'\mathrm{mSNR}_{S,m}=\frac{\max_{\nu}\,\left|\mathrm{Re}\,S_m(\nu)\right|}{\sigma_f}')
            + '<p>The familiar peak-height definition, taking the largest excursion of the real part of either '
              'sign, so negative components (e.g. CrCH2) and inverted multiplets (e.g. lactate at long TE) count '
              'their visible peak. It depends on the line width: the same amount of a metabolite gives a lower '
              'spectral mSNR when its lines are broader.</p>'
              '<p style="margin-top: 8px"><b>Power mSNR</b> (block <span class="mono">PowerMSNR</span>): the RMS '
              'of the component\'s FID over all N<sub>s</sub> points, over the time-domain noise.</p>'
            + _eq(r'\mathrm{mSNR}_{P,m}=\sqrt{\frac{1}{\sigma_t^{2}}\cdot\frac{1}{N_s}\sum_{k=1}^{N_s}\left|y_m[k]\right|^{2}}')
            + '<p>It measures the component\'s signal power over the whole acquisition rather than its tallest '
              'peak. Broader lines lower it less: for a Lorentzian line whose FID decays within the acquisition, '
              'the power mSNR falls with 1/√(line width), the spectral mSNR with 1/(line width). By Parseval\'s '
              'theorem it is the same whether it is computed from the FID with σ<sub>t</sub> or from the spectrum '
              'with σ<sub>f</sub>.</p>'))

    def crlb(self):
        self.panel('Oracle CRLB', (
            '<p>The Cramér–Rao lower bound (CRLB, '
            f'{_link(DOI_CRLB, "Cavassila et al. 2001")}) is the smallest standard deviation an unbiased '
            'estimator can reach for a parameter, given the signal model and the noise. MRS-Sim computes it '
            'from the <i>known</i> generative model at the <i>true</i> parameter values of each spectrum, hence '
            '<b>oracle</b>: it describes how much information that simulated spectrum holds, not how well a '
            'particular fitting method or network did.</p>'
            + _eq(r'\sigma_{\mathrm{CRLB},k}=\sqrt{\left[\mathbf{F}^{-1}\right]_{kk}},\qquad'
                  r'\mathbf{F}=\frac{1}{\sigma_f^{2}}\,\mathbf{J}^{\mathsf{T}}\mathbf{J}')
            + '<p>J is the Jacobian of the complex spectrum (real and imaginary parts stacked) inside the '
              'fitting window, with respect to all estimated parameters; σ<sub>f</sub> is the frequency-domain '
              'noise standard deviation. The full inverse is used, so overlap and correlation with the other '
              'parameters are included.</p>'
              '<ul style="margin: 6px 0 6px 18px; list-style: disc">'
              '<li><b>Absolute</b> standard deviations in the parameter\'s own unit (a.u., s-1, s-2, Hz, deg, '
              'deg/ppm), not percentages: divide by the true value in Parameters for %CRLB.</li>'
              '<li>Estimated parameters: amplitudes, Lorentzian broadening, the shared Gaussian broadening '
              '(metabolites, MMs), per-component frequency shifts, zero- and first-order phase, and the baseline '
              'as spline coefficients (nuisance parameters, <span class="mono">bl_re01</span>, …).</li>'
              '<li>Combinations (tCr, tNAA, tCho, Glx) are √(wᵀF⁻¹w), not sums of individual CRLBs, so their '
              'covariances count.</li>'
              '<li><span class="mono">null</span> when the Fisher matrix is numerically singular.</li>'
              f'<li>Not in the model: {NOT_MODELED}.</li></ul>'
              '<p><b>Use.</b> Divide an estimation error by it, ε = |ŷ − y| / σ<sub>CRLB</sub>, to compare errors '
              'across spectra of different difficulty, or group spectra into strata of similar oracle CRLB. For '
              'an unbiased, efficient estimator with Gaussian errors, the mean of ε is √(2/π) ≈ 0.80. The oracle '
              'CRLB is not the uncertainty of a deep-learning model, and biased estimators can fall below it.</p>'
              f'<p class="muted" style="font-size: 12px">MRS-Sim: {_link(DOI_MRS_SIM, "LaMaster et al. 2025")}. '
              'Written when <b>CRLBs</b> is ticked (Run &amp; Export tab; settings on the Design tab); details in '
              'src/crlb.py.</p>'))

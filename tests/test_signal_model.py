"""The signal model shown on the Design tab (src/signal_model.py) follows the switched-on artifacts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import signal_model as sm  # noqa: E402

BASE = {'metabolites': ['NAA', 'Cr'], 'broadening': True, 'lineshape': 'voigt', 'noise': True}


def tex(cfg):
    m = sm.model(cfg)
    # compare without the phantom subscripts that lower the underbraces of bare exponentials
    return {e.tag: ' '.join(sm.latex(e)).replace(r'e_{\phantom{n}}^', 'e^') for e in m['equations']}, m


def test_minimal_model():
    t, m = tex(BASE)
    assert set(t) == {'1a', '1b'}   # no transients: f(t) and F(omega) are 1a and 1b
    assert r'e^{-d_n t - g_n t^2}' in t['1a'] and r'\mathcal{N}(0, \mathrm{snr}_0, l)' in t['1a']
    assert 'A_0' not in t['1a'] and r'\phi_0' not in t['1a'] and 'baseline' not in t['1a']
    assert t['1b'] == r'F(\omega) = \mathcal{F}\!\left(f(t)\right)'
    assert ('N', 'the set of components modelled (2)') in m['where']


def test_all_terms_and_transients():
    cfg = dict(BASE, eddy=True, b0=True, baseline=True, reswater=True, phi0=True, phi1=True, fshift_g=True,
               fshift_i=True, num_coils=8, coil_sens=True, coil_fshift=True, coil_phi0=True, apodize=True,
               zero_fill=4096)
    t, m = tex(cfg)
    assert set(t) == {'1a', '1b', '1c'}
    for x in (r'e^{-it A_0 e^{-t/t_c} 2\pi}', r'\Delta\omega_r', r'\mathrm{resH_2O}', r'e^{i(\phi_0 + \phi_1)}',
              r'\Delta f_g + \Delta f_n'):
        assert x in t['1a'], x
    assert r'\mathcal{N}' not in t['1a']               # with transients, noise is added per transient (1b)
    assert r'\mathrm{sens}_c' in t['1b'] and r'\Delta\phi_{0,c}' in t['1b']
    assert 'zeroFill' in t['1c'] and 'T_L' in t['1c']
    assert not any('Klose' in n for n in m['notes'])
    for e in m['equations']:                            # every line converts to MathML
        for line in sm.latex(e):
            assert sm.mathml(line).startswith('<math')


def test_lineshape_choice():
    assert r'e^{-d_n t}' in tex(dict(BASE, lineshape='lorentzian'))[0]['1a']
    assert r'e^{-g_n t^2}' in tex(dict(BASE, lineshape='gaussian'))[0]['1a']


def test_labels_off_and_latex_document():
    cfg = dict(BASE, eddy=True, num_coils=4, coil_sens=True, apodize=True)
    m = sm.model(cfg)
    on, off = sm.latex_document(m, True), sm.latex_document(m, False)
    assert r'\underbrace' in on and r'\overbrace' in on
    assert 'brace' not in off and r'\tag{1a}' in off and r'\tag{1b}' in off and r'\tag{1c}' in off
    assert r'e_{\phantom{n}}^{-d_n t - g_n t^2}' in on and 'phantom' not in off   # lowered underbrace
    short = sm.latex_document(sm.model(BASE))
    assert r'\nonumber' not in short and r'\tag{1c}' not in short          # 1a on one line; 1a and 1b only
    assert sm.strip_labels(r'a\underbrace{x_{1}}_{\text{l}}b\overbrace{y}^{\text{m}}') == 'ax_{1}by'


def test_compact_nests_the_equations():
    from src import signal_model as sm
    m = sm.model(dict(metabolites=['NAA', 'Cr'], num_coils=4, coil_fshift=True, apodize=1.0, zero_fill=4096))
    eq = sm.compact(m, labels=False)
    tex = sm.latex(eq, False)[0]
    assert eq.tag == '1' and tex.startswith(r'F(\omega) = ') and 'f(t)' not in tex
    assert tex.index('zeroFill') < tex.index('Coil') < tex.index('basisfcn')
    doc = sm.latex_document(m, True, one_equation=True)
    assert r'\tag{1}' in doc and r'\tag{1a}' not in doc

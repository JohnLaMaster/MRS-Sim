"""The signal model a configuration simulates, in the notation of the MRS-Sim paper (LaMaster et al.,
NMR Biomed 2025, doi:10.1002/nbm.70130, Equations 1a–1c), with only the terms that are switched on.

    model(cfg) -> {'equations': [Equation], 'where': [(symbol, meaning)], 'notes': [str], 'source': str}

Each Equation is a list of Terms (LaTeX, an underbrace label or None, the config flag it comes from). The
GUI renders them with latex(); the source is the selected artifacts and components. Once the mrs-fitparams
export carries the fitting software's model, a copula built from it will supply the model instead
(model(cfg, fitted=header['model'])), so simulations match the data they were fitted to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Term:
    tex: str
    label: str | None = None    # underbrace text, as in the paper
    flag: str | None = None     # config flag that switches this term on


@dataclass
class Equation:
    tag: str                    # '1a', '1b', '1c'
    lhs: str
    lines: list                 # [[Term, ...], ...]: one list per displayed line


def _on(cfg, flag, default=False):
    if flag == 'transients':
        return int(cfg.get('num_coils', 1) or 1) > 1
    return bool(cfg.get(flag, default))


def model(cfg: dict, fitted: dict | None = None) -> dict:
    """The model the configuration simulates (fitted: reserved for the fitting software's model)."""
    comps = list(cfg.get('metabolites') or [])
    notes, where = [], []
    transients = _on(cfg, 'transients')

    # ---- (1a): components
    comp = [Term(r'M_n\,\mathrm{basisfcn}_n', 'amplitude scaling')]
    where += [('N', f'the set of components modelled ({len(comps)})'), ('M_n', 'scaling factor of component n')]
    if _on(cfg, 'broadening', True):
        shape = cfg.get('lineshape', 'voigt')
        tex = {'lorentzian': r'e^{-d_n t}', 'gaussian': r'e^{-g_n t^2}'}.get(shape, r'e^{-d_n t - g_n t^2}')
        comp.append(Term(tex, 'lineshape', 'broadening'))
        if shape != 'gaussian':
            where.append(('d_n', 'Lorentzian lineshape variable'))
        if shape != 'lorentzian':
            where.append(('g_n', 'Gaussian lineshape variable (one for metabolites, one for macromolecules)'))
    gl, li = _on(cfg, 'fshift_g'), _on(cfg, 'fshift_i')
    if gl or li:
        f = r'\Delta f_g + \Delta f_n' if gl and li else (r'\Delta f_g' if gl else r'\Delta f_n')
        comp.append(Term(rf'e^{{-i({f})t}}' if gl and li else rf'e^{{-i{f}t}}', 'fshift', 'fshift_i' if li else 'fshift_g'))
        if li:
            where.append((r'\Delta f_n', 'component-specific frequency shift'))
        if gl:
            where.append((r'\Delta f_g', 'global frequency shift (included in Δf_n in the paper)'))
    if _on(cfg, 'b0'):
        comp.append(Term(r'\sum_{r=1}^{R} e^{-i\Delta\omega_r t}', r'B_0\ \text{inhomog.}', 'b0'))
        where.append((r'\Delta\omega_r', 'B0 inhomogeneities of the voxel field map'))
    line1 = [Term(r'\Bigg(\sum_{n}^{N}'), *comp]

    nuis = [x for flag, x in (('baseline', r'\mathrm{baseline}'), ('reswater', r'\mathrm{resH_2O}')) if _on(cfg, flag)]
    line2 = []
    if nuis:
        line2 += [Term('+'), Term(r'\mathcal{H}\!\left(' + ' + '.join(nuis) + r'\right)', 'nuisance signals', 'baseline')]
        where.append((r'\mathcal{H}', 'transform creating the imaginary component'))
        if 'baseline' in cfg and _on(cfg, 'baseline'):
            where.append((r'\mathrm{baseline}', 'semi-parameterized broad baseline'))
        if _on(cfg, 'reswater'):
            where.append((r'\mathrm{resH_2O}', 'semi-parameterized residual water'))
    if _on(cfg, 'noise', True) and not transients:
        line2 += [Term('+'), Term(r'\mathcal{N}(0, \mathrm{snr}_0, l)', 'noise', 'noise')]
        where.append((r'\mathrm{snr}_0', 'SNR of the spectrum'))
    line2.append(Term(r'\Bigg)'))
    ph = [p for flag, p in (('phi0', r'\phi_0'), ('phi1', r'\phi_1')) if _on(cfg, flag)]
    if ph:
        line2 += [Term(r'\cdot'), Term(r'e^{i(' + ' + '.join(ph) + ')}', 'phase', 'phi0')]
        where += [(p, d) for p, d in ((r'\phi_0', 'global zero-order phase'),
                                      (r'\phi_1', 'global first-order phase')) if p in ph]
    if _on(cfg, 'eddy'):
        line2 += [Term(r'\cdot'), Term(r'e^{-it A_0 e^{-t/t_c} 2\pi}', 'eddy currents', 'eddy')]
        where += [('A_0', 'eddy-current amplitude'), ('t_c', 'eddy-current time constant')]
    eqs = [Equation('', 'f(t)', [line1, line2])]

    # ---- (1b): transients
    if transients:
        args = [r'f(t)']
        if _on(cfg, 'noise', True):
            args.append(_over(r'\mathrm{snr}_c^{\phantom{n}}', 'noise'))   # phantom: brace level with 'drifts'
            where.append((r'\mathrm{snr}_c', 'transient SNR scaling'))
        if _on(cfg, 'coil_sens'):
            args.append(_over(r'\mathrm{sens}_c^{\phantom{n}}', 'sensitivity'))
            where.append((r'\mathrm{sens}_c', 'coil sensitivities'))
        drift = [x for flag, x in (('coil_fshift', r'\Delta f_c'), ('coil_phi0', r'\Delta\phi_{0,c}'),
                                   ('coil_phi1', r'\Delta\phi_{1,c}')) if _on(cfg, flag)]
        if drift:
            args.append(_over(', '.join(drift), 'drifts'))
            where += [(x, d) for x, d in ((r'\Delta f_c', 'frequency drifts of the transients'),
                                          (r'\Delta\phi_{0,c}', 'zero-order phase drifts of the transients'),
                                          (r'\Delta\phi_{1,c}', 'first-order phase drifts of the transients'))
                       if x in drift]
        c = int(cfg.get('num_coils') or 2)
        # the 'coil artifacts' brace spans only what is specific to the transients, not f(t)
        coil = ', '.join(args[1:])
        if coil:
            coil = r'\underbrace{' + coil + r'}_{\text{coil artifacts}}'
        eqs.append(Equation('', 'f(t)', [[Term(r'\mathrm{Coil}_0^{C}\!\left(' + ', '.join([args[0]] + ([coil] if coil else []))
                                                 + r'\right)', None, 'transients')]]))
        where.append(('C', f'number of transients ({c})'))

    # ---- (1c): spectrum
    inner = r'f(t)'
    if _on(cfg, 'apodize'):
        inner = r'\underbrace{f(t)\, e^{-t T_L}}_{\text{apodize}}'
        where.append(('T_L', f'apodization rate, π × the line broadening ({cfg.get("apodize")} Hz)'))
    if _on(cfg, 'zero_fill'):
        inner = rf'\mathrm{{zeroFill}}\!\left({inner}, \mathrm{{len}}\right)'
        where.append((r'\mathrm{len}', f'zero-filled length ({cfg.get("zero_fill")} points)'))
    eqs.append(Equation('', r'F(\omega)', [[Term(rf'\mathcal{{F}}\!\left({inner}\right)')]]))
    where.append((r'\mathcal{F}', 'Fourier transform'))

    for eq, letter in zip(eqs, 'abc'):   # 1a, 1b (and 1c when transients add the coil equation)
        eq.tag = '1' + letter

    source = ('the fitting software (mrs-fitparams)' if fitted else
              'the selected artifacts and components')
    if cfg.get('sampling', {}).get('copula') and not fitted:
        notes.append('A copula is selected. Its fit-parameter files do not record their signal model yet, so the '
                      'model follows the selected artifacts and components.')
    return {'equations': eqs, 'where': where, 'notes': notes, 'source': source, 'components': comps}


def _over(body: str, label: str) -> str:
    """An overbrace label; the y phantom gives every label the same depth, so labels with and without
    descenders (sensitivity / noise) sit at the same height."""
    return r'\overbrace{' + body + r'}^{\text{' + label + r'}\vphantom{y}}'


def _group(tex: str, i: int) -> int:
    """Index just past the balanced {...} group that starts at tex[i] == '{'."""
    depth = 0
    for j in range(i, len(tex)):
        depth += {'{': 1, '}': -1}.get(tex[j], 0)
        if depth == 0:
            return j + 1
    raise ValueError(f'unbalanced braces in {tex!r}')


def strip_labels(tex: str) -> str:
    """\\underbrace{x}_{label} and \\overbrace{x}^{label} -> x (and the phantoms that level the braces go)."""
    for cmd, mark in ((r'\underbrace{', '_'), (r'\overbrace{', '^')):
        while cmd in tex:
            i = tex.index(cmd)
            j = _group(tex, i + len(cmd) - 1)
            body = tex[i + len(cmd):j - 1]
            k = j
            if tex[k:k + 2] == mark + '{':
                k = _group(tex, k + 1)
            tex = tex[:i] + body + tex[k:]
    return tex.replace(r'^{\phantom{n}}', '')   # the phantoms only level the braces


def _term(t: Term, labels: bool) -> str:
    if not (labels and t.label):
        return t.tex
    tex = t.tex
    if tex.startswith('e^'):   # a bare exponential: a phantom subscript lowers its underbrace to the others'
        tex = r'e_{\phantom{n}}^' + tex[2:]
    lab = t.label if t.label.startswith('B_0') else rf'\text{{{t.label}}}'
    return rf'\underbrace{{{tex}}}_{{{lab}}}'


def latex(eq: Equation, labels: bool = True, one_line: bool = False) -> list:
    """One LaTeX string per displayed line ('lhs = …' on the first; the GUI indents the others);
    one_line joins an equation's lines into one."""
    lines = [[t for line in eq.lines for t in line]] if one_line else eq.lines
    out = []
    for i, line in enumerate(lines):
        body = r'\,'.join(_term(t, labels) for t in line)
        out.append((rf'{eq.lhs} = ' if i == 0 else '') + (body if labels else strip_labels(body)))
    return out


def width(eq: Equation, labels: bool = True) -> float:
    """Rough printed width of an equation on one line, in characters (a term is as wide as its label)."""
    def vis(tex):
        return len(re.sub(r'\\(mathrm|mathcal|text|left|right|Bigg|phantom|!|,)|[{}_^\\ ]', '', strip_labels(tex)))
    return 6 + sum(max(vis(t.tex), 0.6 * len(t.label) if labels and t.label else 0) for line in eq.lines for t in line)


def compact(m: dict, labels: bool = True) -> Equation:
    """Eq. 1a-1c nested into one: each equation's f(t) replaced by the one before (tag '1')."""
    bodies = [latex(eq, labels, one_line=True)[0].split(' = ', 1)[1] for eq in m['equations']]
    cur = bodies[0]
    for b in bodies[1:]:
        cur = b.replace('f(t)', cur, 1)
    return Equation('1', m['equations'][-1].lhs, [[Term(cur)]])


LATEX_ONE_LINE = 70   # .tex export: an equation wider than this (see width) keeps its line break


def mathml(tex: str, block: bool = True) -> str:
    from latex2mathml.converter import convert
    if not block:
        return convert(tex, display='inline')
    # display style (limits above and below the sums) but laid out inline, so it can be left-aligned
    return convert(tex, display='block').replace('display="block"', 'display="inline" style="math-style: normal"', 1)


def latex_document(m: dict, labels: bool = True, one_equation: bool = False) -> str:
    """The equations as a LaTeX snippet (amsmath align, tags 1a, 1b[, 1c]; one_equation: the nested
    Eq. 1), with the symbols as comments."""
    lines = ['% Signal model simulated by MRS-Sim (notation of LaMaster et al., NMR Biomed 2025, '
             'doi:10.1002/nbm.70130, Eq. 1)',
             f'% Source: {m["source"]}. Components (N = {len(m["components"])}): {", ".join(m["components"])}',
             '% Requires \\usepackage{amsmath}', r'\begin{align}']
    rows = []
    for eq in ([compact(m, labels)] if one_equation else m['equations']):
        parts = latex(eq, labels, one_line=one_equation or width(eq, labels) <= LATEX_ONE_LINE)
        for i, tex in enumerate(parts):
            if i == 0:
                tex = tex.replace(f'{eq.lhs} = ', f'{eq.lhs} &= ', 1)
            else:
                tex = r'&\quad ' + tex
            tag = rf' \tag{{{eq.tag}}}' if i == len(parts) - 1 else r' \nonumber'
            rows.append('  ' + tex + tag)
    lines.append(' \\\\\n'.join(rows))
    lines.append(r'\end{align}')
    lines.append('% where')
    lines += [f'%   ${s}$: {d}' for s, d in m['where']]
    lines += [f'% Note: {n}' for n in m['notes']]
    return '\n'.join(lines) + '\n'

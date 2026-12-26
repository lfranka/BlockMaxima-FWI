"""Figures and tables of the article and of its supplementary material, built from the saved results.

From the command line (repository root), after the runs of run_all.sh:
    python -m utils.figures                       # everything
    python -m utils.figures --only tab_cycle fig_cycle_models
Outputs: results/paper/figures (PDF and PNG) and results/paper/tables (LaTeX tabulars; the captions are in the
manuscript). An item whose runs are missing is skipped with a message. Only finished runs (model_final.npy) count.
Numbers over seeds are the mean and the sample standard deviation. The deterministic misfits (L2, Huber, multiscale
L2, envelope, W2, AWI) are reported as one run (seed 0). Time and peak GPU memory come from summary.json of seed 0, or
of results/timing/<model>_<method>/seed0 when that run exists (repeated alone on the GPU). The steps marked as selected
are the defaults of utils.fwi and utils.field, chosen as the highest final SNR of the synthetic grids and the best fit
to the validation shots of the field grid. The field tables come from the evaluations of utils.field and
utils.volve_migration; the field figures and the table of the well also need the Volve files, the inverted models and
the migrated images.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from utils import field, fwi, protocol, volve, volve_migration  # noqa: E402
from utils.misfits import to_image  # noqa: E402
from utils.utils import ComputeSSIM, create_window, loadtruemodel  # noqa: E402

RESULTS = protocol.RESULTS
OUT = os.path.join(RESULTS, 'paper')
WIDTH = 7.16    # text width of IEEE Transactions (inches)
COLUMN = 3.5    # column width
LETTERS = 'abcdefghijklmnopqrstuvwxyz'
MODELS = ['marm', 'over']
NAMES = {'marm': 'Marmousi2', 'over': 'Overthrust'}

# Okabe-Ito palette; dashed: misfits that compare the waveforms, solid: misfits built on block maxima
STYLE = {
    'l2': ('L2', '#000000', '--'),
    'mpbae': ('MPBAE', '#009E73', '-'),
    'mpbaep': ('MPBAEP', '#009E73', '-'),
    'siamesefit': ('SiameseFit', '#D55E00', '-'),
    'proposed': ('Proposed', '#CC79A7', '-'),
    'filters32_b16': ('Proposed, fixed blocks', '#CC79A7', ':'),
    'l2_multiscale': ('Multiscale L2', '#000000', '-.'),
    'huber': ('Huber', '#0072B2', '--'),
    'proposed_corrected': ('Proposed, corrected', '#CC79A7', '--'),
    'envelope': ('Envelope', '#56B4E9', '--'),
    'w2': ('W$_2$', '#E69F00', '--'),
    'awi': ('AWI', '#0072B2', ':'),
}
CLASSICAL = ['envelope', 'w2', 'awi']
CYCLE = ['l2', 'mpbaep', 'siamesefit', 'proposed']
DETERMINISTIC = ('l2', 'huber', 'l2_multiscale', 'envelope', 'w2', 'awi')


# ----------------------------------------------------------------------------- results and style

def set_style():
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'legend.fontsize': 7.5, 'lines.linewidth': 1.5, 'axes.titlelocation': 'left',
        'xtick.top': True, 'ytick.right': True, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'savefig.dpi': 300, 'pdf.fonttype': 42})


def title(ax, k, text):
    """Panel label (a), (b), ... followed by the panel title."""
    ax.set_title('(%s) %s' % (LETTERS[k], text), loc='left')


def label(ax, text, loc='upper left', fs=7.5):
    x, ha = (0.012, 'left') if 'left' in loc else (0.988, 'right')
    y, va = (0.95, 'top') if 'upper' in loc else (0.06, 'bottom')
    ax.text(x, y, text, transform=ax.transAxes, fontsize=fs, ha=ha, va=va,
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))


def save(fig, name):
    d = os.path.join(OUT, 'figures')
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(d, name + '.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print('saved', name)


def write_table(name, lines):
    d = os.path.join(OUT, 'tables')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + '.tex'), 'w') as f:
        f.write('\n'.join(lines + ['']))
    print('saved', name)


def metrics(path):
    """Metrics of one run: epochs x (epoch, loss, data_l2, snr, ssim, rel_error, lr, time_s)."""
    return np.loadtxt(os.path.join(path, 'metrics.csv'), delimiter=',', skiprows=1)


def seeds(folder):
    """Finished seed folders of one run folder."""
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, p) for p in sorted(os.listdir(folder))
            if p.startswith('seed') and os.path.exists(os.path.join(folder, p, 'model_final.npy'))]


def method_dir(model, method, test=None, init='linear', lr=None, multiscale=False):
    """Run folder of a misfit (the layout of utils.fwi.run_dir under RESULTS)."""
    return os.path.dirname(fwi.run_dir(model, init, method, 0, test, multiscale, lr)).replace(
        protocol.RESULTS, RESULTS, 1)


def runs(model, method, test=None, init='linear', lr=None, n=None):
    """Seed folders of one misfit (seed 0 only for the deterministic misfits; the first n seeds with n)."""
    multiscale = method == 'l2_multiscale'
    r = seeds(method_dir(model, 'l2' if multiscale else method, test, init, lr, multiscale))
    if method in DETERMINISTIC:
        return r[:1]
    return r[:n] if n else r


def final(rs, col):
    """Final value of one metric column (3 SNR, 4 SSIM) of each run."""
    return np.array([metrics(p)[-1, col] for p in rs])


def pm(values, fmt):
    """Mean and sample standard deviation over seeds; a single run without the deviation."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return '--'
    if len(v) == 1:
        return fmt % v[0]
    return (fmt + r' $\pm$ ' + fmt) % (v.mean(), v.std(ddof=1))


def std_band(ax, x, curves, color, ls='-', lab=None):
    """Mean of the curves of the seeds (line) and mean +- one standard deviation (shaded)."""
    v = np.array(curves, dtype=float)
    ax.plot(x, v.mean(0), color=color, ls=ls, label=lab, lw=1.3)
    if len(v) > 1:
        s = v.std(0, ddof=1)
        ax.fill_between(x, v.mean(0) - s, v.mean(0) + s, color=color, alpha=0.18, lw=0)


def true_model(model):
    cfg = protocol.MODELS[model]
    m = loadtruemodel(os.path.join(protocol.ROOT, 'data', cfg['true']), 2, np.array(cfg['shape']))
    return m.numpy() if torch.is_tensor(m) else m


def initial_model(model, init='linear'):
    """Initial model with the water layer fixed, as used by utils.fwi.run."""
    m = protocol.initial_model(model, init).clone()
    m[:protocol.MODELS[model]['water_rows']] = protocol.WATER_VELOCITY
    return m


_INITIAL = {}


def initial_metrics(model, init='linear'):
    """SNR (dB) and SSIM of the initial model."""
    if (model, init) not in _INITIAL:
        snr, ssim, _ = fwi.model_metrics(initial_model(model, init), torch.from_numpy(true_model(model)))
        _INITIAL[model, init] = (snr, ssim)
    return _INITIAL[model, init]


def extent_model(model):
    nz, ny = protocol.MODELS[model]['shape']
    return [0, ny * protocol.DX / 1000, nz * protocol.DX / 1000, 0]


def cost(model, method):
    """Time of the whole inversion (min) and peak GPU memory (GiB): summary.json of the repeated run in results/timing
    if there is one, else of seed 0."""
    f = os.path.join(RESULTS, 'timing', '%s_%s' % (model, method), 'seed0', 'summary.json')
    if not os.path.exists(f):
        rs = runs(model, method)
        f = os.path.join(rs[0], 'summary.json') if rs else ''
    if not os.path.exists(f):
        return None
    s = json.load(open(f))
    return s['minutes'], s['peak_memory_gib']


def cost_cells(c):
    return ('%.1f & %.2f' % c) if c else '-- & --'


def step(model, method, init='linear'):
    """Default (selected) step of a misfit."""
    if method == 'l2_multiscale':
        return fwi.step_of(model, init, 'l2', multiscale=True)[0]
    return fwi.step_of(model, init, method)[0]


def grid(model, method, test=None):
    """{step: seed-0 folder} of every step run for a deterministic misfit (step grids)."""
    multiscale = method == 'l2_multiscale'
    base = 'l2' if multiscale else method
    default = method_dir(model, base, test, multiscale=multiscale)
    out = {}
    parent, name = os.path.dirname(default), os.path.basename(default)
    for d in os.listdir(parent) if os.path.isdir(parent) else []:
        if d == name:
            v = step(model, method)
        elif d.startswith(name + '_lr'):
            v = float(d[len(name) + 3:])
        else:
            continue
        r = seeds(os.path.join(parent, d))
        if r:
            out[v] = r[0]
    return out


# ----------------------------------------------------------------------------- A. cycle skipping

def table_cycle():
    """Final SNR and SSIM of the cycle-skipping test, time of the whole inversion and peak memory."""
    lines = [r'\begin{tabular}{lcccc}', r'\hline',
             r'Misfit & SNR (dB) & SSIM & Time (min) & Memory (GiB) \\', r'\hline']
    for k, model in enumerate(MODELS):
        if k:
            lines.append(r'\hline')
        lines.append(r'\multicolumn{5}{l}{\textit{%s}} \\' % NAMES[model])
        snr, ssim = initial_metrics(model)
        lines.append(r'Initial model & %.2f & %.3f & -- & -- \\' % (snr, ssim))
        for m in CYCLE:
            ms = [m] + (['l2_multiscale'] + CLASSICAL if m == 'l2' else [])
            for c in ms:
                r = runs(model, c)
                lines.append(r'%s & %s & %s & %s \\' % (STYLE[c][0], pm(final(r, 3), '%.2f'), pm(final(r, 4), '%.3f'),
                                                       cost_cells(cost(model, c))))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_cycle', lines)


def fig_cycle_models():
    """True, linear initial and inverted models (seed 0), Marmousi2 above the Overthrust, two panels per row. The
    name and the final SNR and SSIM of each panel are written above it, so that nothing covers the model."""
    ratio = {m: protocol.MODELS[m]['shape'][0] / protocol.MODELS[m]['shape'][1] for m in MODELS}
    hr = [ratio['marm']] * 4 + [0.20] + [ratio['over']] * 4
    fig, ax = plt.subplots(9, 2, figsize=(WIDTH, 7.0), gridspec_kw={'height_ratios': hr, 'hspace': 0.30,
                                                                     'wspace': 0.04})
    for a in ax[4]:
        a.axis('off')
    k = 0
    for b, model in enumerate(MODELS):
        true = true_model(model)
        panels = [('%s, true model' % NAMES[model], true, ''),
                  ('Initial model', initial_model(model).numpy(), '%.2f dB, %.3f' % initial_metrics(model))]
        for m in CYCLE:
            for c in [m] + (['l2_multiscale'] if m == 'l2' else []):
                run = runs(model, c)[0]
                mt = metrics(run)[-1]
                panels.append((STYLE[c][0], np.load(os.path.join(run, 'model_final.npy')),
                               '%.2f dB, %.3f' % (mt[3], mt[4])))
        rows = ax[5 * b:5 * b + 4]
        for i, (name, m, values) in enumerate(panels):
            a = rows[i // 2][i % 2]
            im = a.imshow(m, cmap='turbo', vmin=true.min(), vmax=true.max(), extent=extent_model(model),
                          aspect='auto')
            a.set_title('(%s) %s' % (LETTERS[k], name), loc='left', fontsize=8, pad=2)
            if values:
                a.set_title(values, loc='right', fontsize=8, pad=2)
            k += 1
            a.set_xticklabels([]) if i < len(panels) - 2 else a.set_xlabel('Distance (km)')
            if i % 2:
                a.set_yticklabels([])
            elif i == 2:
                a.set_ylabel('Depth (km)')
        free = rows[3][1]
        free.axis('off')
        cax = free.inset_axes([0.08, 0.12, 0.84, 0.16])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_label('Velocity (m/s)')
    save(fig, 'fig_cycle_models')


def fig_cycle_curves():
    """SNR and SSIM along the inversion (mean and one standard deviation of the seeds)."""
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 3.0), constrained_layout=True)
    k = 0
    for i, model in enumerate(MODELS):
        init = initial_metrics(model)
        for j, (col, name) in enumerate(((3, 'SNR (dB)'), (4, 'SSIM'))):
            a = ax[i, j]
            for m in CYCLE[:-1] + ['filters32_b16'] + CYCLE[-1:]:
                r = runs(model, m)
                x = metrics(r[0])[:, 0]
                std_band(a, x, [metrics(p)[:, col] for p in r], STYLE[m][1], STYLE[m][2], STYLE[m][0])
                if m == 'l2':
                    p = runs(model, 'l2_multiscale')[0]
                    std_band(a, metrics(p)[:, 0], [metrics(p)[:, col]], STYLE['l2_multiscale'][1],
                             STYLE['l2_multiscale'][2], STYLE['l2_multiscale'][0])
            a.axhline(init[j], color='0.45', ls=':', lw=1.0, label='Initial model')
            for e in range(100, int(x[-1]), 100):   # step halved and blocks halved from epoch e + 1
                a.axvline(e, color='0.75', lw=0.6, zorder=0)
            a.set_ylabel(name)
            if i == 1:
                a.set_xlabel('Epoch')
            title(a, k, '%s, %s' % (NAMES[model], name.split(' ')[0]))
            k += 1
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 0.0), frameon=False, columnspacing=1.2)
    save(fig, 'fig_cycle_curves')


# ----------------------------------------------------------------------------- B. ablations

SH = r'16$\to$4'
ABLATION_ROWS = [('32 filters', '16', 'filters32_b16'), ('', '8', 'filters32_b8'), ('', '4', 'filters32_b4'),
                 ('Proposed', SH, 'proposed')]
SHQ = r'$q\to q/4$'
OPERATOR_ROWS = [('Averages', '16', 'averages_b16'), ('Maxima', '16', 'maxima_b16'), ('', SH, 'maxima_prog'),
                 ('MPBAE', '--', 'mpbae'), ('MPBAEP', '--', 'mpbaep'), ('', SHQ, 'mpbaep_prog'), None,
                 ('32 filters', '16', 'filters32_b16'), ('128 filters', '16', 'filters128_b16'), None,
                 ('Proposed', SH, 'proposed')]


def table_ablation(rows=ABLATION_ROWS, name='tab_ablation'):
    """Final SNR and SSIM of the ablations (filters and blocks), linear initial models."""
    lines = [r'\begin{tabular}{llcccc}', r'\hline',
             r' & & \multicolumn{2}{c}{Marmousi2} & \multicolumn{2}{c}{Overthrust} \\ \cline{3-4} \cline{5-6}',
             r'Operator & $B$ & SNR (dB) & SSIM & SNR (dB) & SSIM \\', r'\hline']
    for row in rows:
        if row is None:
            lines.append(r'\hline')
            continue
        lab, blocks, m = row
        cells = []
        for model in MODELS:
            r = runs(model, m)
            cells.append(('%s & %s' % (pm(final(r, 3), '%.2f'), pm(final(r, 4), '%.3f'))).replace(' $\\pm$ ', '$\\pm$')
                         if r else '-- & --')
        lines.append('%s & %s & %s \\\\' % (lab, blocks, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table(name, lines)


def table_supp_operators():
    """Final SNR and SSIM of the operators without filters and with 128 filters (supplementary)."""
    table_ablation(OPERATOR_ROWS, 'tab_supp_operators')


def table_supp_siamesefit():
    """Final SNR and SSIM of the SiameseFit network without and with training, against the proposed misfit."""
    rows = [('SiameseFit, untrained', 'siamesefit_untrained'), ('SiameseFit', 'siamesefit'), ('Proposed', 'proposed')]
    lines = [r'\begin{tabular}{lcccc}', r'\hline',
             r' & \multicolumn{2}{c}{Marmousi2} & \multicolumn{2}{c}{Overthrust} \\ \cline{2-3} \cline{4-5}',
             r'Misfit & SNR (dB) & SSIM & SNR (dB) & SSIM \\', r'\hline']
    for name, m in rows:
        cells = []
        for model in MODELS:
            r = runs(model, m)
            cells.append('%s & %s' % (pm(final(r, 3), '%.2f'), pm(final(r, 4), '%.3f')))
        lines.append('%s & %s \\\\' % (name, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_siamesefit', lines)


SCHEDULE_STYLE = {'filters32_b16': ('Fixed 16', '#0072B2', '-'), 'filters32_b8': ('Fixed 8', '#E69F00', '-'),
                  'filters32_b4': ('Fixed 4', '#56B4E9', '-'), 'proposed': ('16, 8, 4', '#CC79A7', '-'),
                  'maxima_b16': ('No filters, fixed 16', '#0072B2', ':'),
                  'maxima_prog': ('No filters, 16, 8, 4', '#CC79A7', ':')}


def fig_schedule_curves():
    """SNR and SSIM along the inversion with fixed and shrinking blocks (Marmousi2)."""
    fig, ax = plt.subplots(2, 1, figsize=(COLUMN, 3.6), sharex=True, constrained_layout=True)
    init = initial_metrics('marm')
    for j, (col, name) in enumerate(((3, 'SNR (dB)'), (4, 'SSIM'))):
        a = ax[j]
        for m, (lab, color, ls) in SCHEDULE_STYLE.items():
            r = runs('marm', m)
            x = metrics(r[0])[:, 0]
            std_band(a, x, [metrics(p)[:, col] for p in r], color, ls, lab)
        a.axhline(init[j], color='0.45', ls=':', lw=1.0, label='Initial model')
        for e in (100, 200):
            a.axvline(e, color='0.75', lw=0.6, zorder=0)
        a.set_ylabel(name)
        title(a, j, 'Marmousi2, %s' % name.split(' ')[0])
    ax[1].set_xlabel('Epoch')
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=7.5,
               handlelength=1.6, columnspacing=1.0)
    save(fig, 'fig_schedule_curves')


# ----------------------------------------------------------------------------- C. missing low frequencies

LOWCUT = (('lowcut3', 3), ('lowcut5', 5))


def table_lowcut():
    """Final SNR and SSIM without the data below 3 and 5 Hz (linear initial models)."""
    lines = [r'\begin{tabular}{lcccc}', r'\hline',
             r' & \multicolumn{2}{c}{Below 3~Hz removed} & \multicolumn{2}{c}{Below 5~Hz removed} \\'
             r' \cline{2-3} \cline{4-5}',
             r'Misfit & SNR (dB) & SSIM & SNR (dB) & SSIM \\', r'\hline']
    for b, model in enumerate(MODELS):
        if b:
            lines.append(r'\hline')
        lines.append(r'\multicolumn{5}{l}{\textit{%s}} \\' % NAMES[model])
        for m in CYCLE:
            for c in [m] + (['l2_multiscale'] if m == 'l2' else []):
                cells = []
                for test, _ in LOWCUT:
                    r = runs(model, c, test)
                    cells.append('%s & %s' % (pm(final(r, 3), '%.2f'), pm(final(r, 4), '%.3f')))
                lines.append(STYLE[c][0] + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_lowcut', lines)


def fig_lowcut_curves():
    """SNR and SSIM along the inversions without the data below 3 and 5 Hz (supplementary)."""
    cases = [(model, test, cut) for model in MODELS for test, cut in LOWCUT]
    fig, ax = plt.subplots(len(cases), 2, figsize=(WIDTH, 1.65 * len(cases)), constrained_layout=True)
    k = 0
    for i, (model, test, cut) in enumerate(cases):
        init = initial_metrics(model)
        for j, (col, name) in enumerate(((3, 'SNR (dB)'), (4, 'SSIM'))):
            a = ax[i, j]
            for m in CYCLE:
                r = runs(model, m, test)
                x = metrics(r[0])[:, 0]
                std_band(a, x, [metrics(p)[:, col] for p in r], STYLE[m][1], STYLE[m][2], STYLE[m][0])
                if m == 'l2':
                    p = runs(model, 'l2_multiscale', test)[0]
                    std_band(a, metrics(p)[:, 0], [metrics(p)[:, col]], STYLE['l2_multiscale'][1],
                             STYLE['l2_multiscale'][2], STYLE['l2_multiscale'][0])
            a.axhline(init[j], color='0.45', ls=':', lw=1.0, label='Initial model')
            for e in (100, 200):
                if e < x[-1]:
                    a.axvline(e, color='0.75', lw=0.6, zorder=0)
            a.set_ylabel(name)
            if i == len(cases) - 1:
                a.set_xlabel('Epoch')
            title(a, k, '%s, below %d Hz removed' % (NAMES[model], cut))
            k += 1
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 0.0), frameon=False)
    save(fig, 'fig_lowcut_curves')


# ----------------------------------------------------------------------------- D. analysis of the block size

AN_STYLE = {'B16': ('$B=16$', '#0072B2', '-'), 'B8': ('$B=8$', '#E69F00', '-'), 'B4': ('$B=4$', '#56B4E9', '-'),
            'L2': ('L2', '#000000', '--'), 'SF@0': ('SiameseFit, untrained', '#D55E00', ':'),
            'SF@300': ('SiameseFit, trained', '#D55E00', '-'), 'SF': ('SiameseFit', '#D55E00', '-')}
LOW_BAND = 4.0   # Hz, upper limit of the low band of the adjoint sources


def analysis(name):
    return np.load(os.path.join(RESULTS, 'analysis', name))


def source_spectrum(n):
    return np.abs(np.fft.rfft(protocol.make_source('cpu').squeeze().numpy(), n=n))


def weighted_spectra(spec, freqs):
    """Amplitude spectra of the adjoint sources times that of the source (the band that reaches the gradient)."""
    return spec * source_spectrum(2 * (len(freqs) - 1))[None]


def low_fraction(w, freqs):
    p = w ** 2
    return p[..., freqs < LOW_BAND].sum(-1) / p.sum(-1)


def cosine(a, b, water=16):
    a, b = a[water:].ravel(), b[water:].ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def an_line(a, x, y, lab, marker=True, name=None):
    n, color, ls = AN_STYLE[lab]
    a.plot(x, y, color=color, ls=ls, lw=1.2, marker='o' if marker else None, ms=2.2, label=n if name is None else name)


def an_halvings(a):
    for e in (100, 200):
        a.axvline(e, color='0.75', lw=0.6, zorder=0)


def fig_analysis():
    """Marmousi2, filters of seed 0. (a) time-shift test; (b) adjoint spectra in the initial model; (c) cosine of the
    gradients with the model error and (d) between block sizes along the proposed inversion; (e) low band of the
    adjoint sources along the proposed inversion."""
    b = analysis('time_shift_seed0.npz')
    g = analysis('gradients_seed0.npz')
    f = g['freqs']
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.3), constrained_layout=True)
    ax = axes.ravel()
    blocks = ('B16', 'B8', 'B4')
    a = ax[0]
    for k, lab in enumerate(b['labels']):
        if lab in blocks + ('L2',):
            an_line(a, b['shifts'], b['j_shift'][k] / b['j_shift'][k].max(), lab, marker=False)
    a.set_xlabel('Time shift (s)')
    a.set_ylabel('Normalized misfit')
    title(a, 0, 'Time-shift test')
    a.set_ylim(-0.05, 1.05)
    a.set_yticks([0, 0.5, 1])
    a = ax[1]
    w = weighted_spectra(g['spec'][0], f)
    for k, lab in enumerate(g['labels']):
        c = w[k]
        an_line(a, f, c / c.max(), lab, marker=False, name='%s, %.0f%%' % (AN_STYLE[lab][0], 100 * low_fraction(c, f)))
    a.axvspan(0, LOW_BAND, color='0.92', lw=0, zorder=0)
    a.set_xlim(0, 20)
    a.set_xlabel('Frequency (Hz)')
    a.set_ylabel('Normalized amplitude')
    title(a, 1, 'Adjoint sources, initial model')
    a.legend(fontsize=6, loc='upper right', frameon=False, handlelength=1.2)
    a = ax[2]
    ep = g['epochs']
    for k, lab in enumerate(g['labels']):
        an_line(a, ep, [cosine(-g['grads'][i, k], g['model_true'] - g['models'][i]) for i in range(len(ep))], lab)
    an_halvings(a)
    a.set_xlabel('Epoch')
    a.set_ylabel('Cosine')
    title(a, 2, 'Gradient and model error')
    a = ax[3]
    for (p, q), color, ls in ((('B16', 'B8'), '#7F7F7F', '-'), (('B8', 'B4'), '#000000', '--'),
                              (('B16', 'B4'), '#000000', '-')):
        i, j = list(g['labels']).index(p), list(g['labels']).index(q)
        a.plot(ep, [cosine(g['grads'][e, i], g['grads'][e, j]) for e in range(len(ep))], color=color, ls=ls,
               lw=1.2, marker='o', ms=2.2, label='%s, %s' % (AN_STYLE[p][0], AN_STYLE[q][0]))
    an_halvings(a)
    a.set_xlabel('Epoch')
    a.set_ylabel('Cosine')
    title(a, 3, 'Gradients of two block sizes')
    a.legend(fontsize=6, frameon=False, loc='lower right')
    a = ax[4]
    lf = low_fraction(weighted_spectra(g['spec'], f), f)            # [epoch, misfit]
    for k, lab in enumerate(g['labels']):
        if lab in blocks:
            an_line(a, ep, 100 * lf[:, k], lab, name=AN_STYLE[lab][0])
    an_halvings(a)
    a.set_xlabel('Epoch')
    a.set_ylabel('Power below %g Hz (%%)' % LOW_BAND)
    title(a, 4, 'Low band of the adjoint sources')
    a.set_ylim(0, 20)
    a.set_yticks([0, 5, 10, 15, 20])
    h, lab = ax[2].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color='0.75', lw=0.6))
    lab.append('Step halved')
    ax[5].axis('off')
    ax[5].legend(h, lab, loc='center', frameon=False, fontsize=8)
    save(fig, 'fig_analysis')


def fig_supp_siamesefit():
    """Marmousi2, the SiameseFit network against the operator with fixed blocks. (a) time-shift test; (b) cosine
    between the SiameseFit gradient and those of the block maxima along the SiameseFit inversion; (c) low band of the
    adjoint sources along the two inversions."""
    b = analysis('time_shift_seed0.npz')
    g = analysis('gradients_seed0.npz')
    sf = analysis('siamese_seed0.npz')
    f = g['freqs']
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.2), constrained_layout=True)
    blocks = ('B16', 'B8', 'B4')
    a = ax[0]
    for k, lab in enumerate(b['labels']):
        an_line(a, b['shifts'], b['j_shift'][k] / b['j_shift'][k].max(), lab, marker=False)
    a.set_xlabel('Time shift (s)')
    a.set_ylabel('Normalized misfit')
    title(a, 0, 'Time-shift test')
    a.set_ylim(-0.62, 1.05)
    a.set_yticks([0, 0.5, 1])
    a.legend(fontsize=6, loc='lower center', ncol=3, frameon=False, handlelength=1.6, columnspacing=0.8)
    a = ax[1]
    labels = list(sf['labels'])
    for lab in blocks:
        k = labels.index(lab)
        an_line(a, sf['epochs'], [cosine(sf['grads'][i, 0], sf['grads'][i, k]) for i in range(len(sf['epochs']))], lab)
    an_halvings(a)
    a.set_xlabel('Epoch of SiameseFit')
    a.set_ylabel('Cosine')
    title(a, 1, 'SiameseFit and block maxima')
    a.legend(fontsize=6, frameon=False, loc='lower right')
    a = ax[2]
    ep = g['epochs']
    lf = low_fraction(weighted_spectra(g['spec'], f), f)
    for k, lab in enumerate(g['labels']):
        if lab in blocks:
            an_line(a, ep, 100 * lf[:, k], lab, name=AN_STYLE[lab][0])
    lsf = low_fraction(weighted_spectra(sf['spec'][:, 0], f), f)
    an_line(a, sf['epochs'], 100 * lsf, 'SF', name='SiameseFit')
    an_halvings(a)
    a.set_xlabel('Epoch')
    a.set_ylabel('Power below %g Hz (%%)' % LOW_BAND)
    title(a, 2, 'Low band of the adjoint sources')
    a.set_ylim(0, 24)
    a.set_yticks([0, 5, 10, 15])
    a.legend(fontsize=6, frameon=False, loc='upper left', ncol=2, handlelength=1.2, columnspacing=0.8)
    save(fig, 'fig_supp_siamesefit')


DRAW_SEEDS = (0, 1, 2)


def shift_range(shifts, j):
    """Shifts on each side of zero up to which a time-shift curve keeps growing."""
    r = np.where(shifts > 0)[0][0]
    while r + 1 < len(j) and j[r + 1] > j[r]:
        r += 1
    l = np.where(shifts < 0)[0][-1]
    while l > 0 and j[l - 1] > j[l]:
        l -= 1
    return shifts[l], shifts[r]


def table_supp_draws():
    """Analysis of the block sizes with the filters of seeds 0-2 on both models: range of the time-shift test, share
    of the weighted adjoint power below 4 Hz in the initial model and along the proposed inversion, cosine between the
    gradients with B=16 and B=4, and cosine between the gradients of SiameseFit and of B=16 in the initial model."""
    lines = [r'\begin{tabular}{llcccccccc}', r'\hline',
             r' & & \multicolumn{4}{c}{Time-shift range (s)} & \multicolumn{2}{c}{Power below 4~Hz (\%)} & '
             r'\multicolumn{2}{c}{Cosine} \\ \cline{3-6} \cline{7-8} \cline{9-10}',
             r'Model & Seed & $B=16$ & $B=8$ & $B=4$ & L2 & Initial & Inversion & $B=16$, $B=4$ & '
             r'SiameseFit, $B=16$ \\', r'\hline']
    for model in MODELS:
        water = protocol.MODELS[model]['water_rows']
        for i, seed in enumerate(DRAW_SEEDS):
            tag = ('' if model == 'marm' else model + '_') + 'seed%d' % seed
            b, g, sf = (analysis('%s_%s.npz' % (n, tag)) for n in ('time_shift', 'gradients', 'siamese'))
            cells = []
            for lab in ('B16', 'B8', 'B4', 'L2'):
                lo, hi = shift_range(b['shifts'], b['j_shift'][list(b['labels']).index(lab)])
                cells.append(r'$\pm$%.3f' % hi if round(-lo, 3) == round(hi, 3) else r'$-$%.3f/$+$%.3f' % (-lo, hi))
            f, labels, ep = g['freqs'], list(g['labels']), g['epochs']
            low = 100 * low_fraction(weighted_spectra(g['spec'], f), f)            # [epoch, misfit]
            cells.append(' / '.join('%.0f' % low[0, labels.index(k)] for k in ('B16', 'B8', 'B4', 'L2')))
            cells.append(' / '.join('%.0f--%.0f' % (low[1:, labels.index(k)].min(), low[1:, labels.index(k)].max())
                                    for k in ('B16', 'B4')))
            i16, i4 = labels.index('B16'), labels.index('B4')
            c = np.array([cosine(g['grads'][e, i16], g['grads'][e, i4], water) for e in range(len(ep))])
            cells.append('%.2f / %.2f--%.2f' % (c[0], c[ep > 100].min(), c[ep > 100].max()))
            cells.append('%.2f' % cosine(sf['grads'][0, 0], sf['grads'][0, list(sf['labels']).index('B16')], water))
            name = {'marm': 'Marmousi2', 'over': 'Overthrust'}[model] if i == 0 else ''
            lines.append('%s & %d & %s \\\\' % (name, seed, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_draws', lines)


# ----------------------------------------------------------------------------- E. field data (Volve line 5049)

FIELD_NAMES = {'reference': '2008', 'start': 'Start', 'l2': 'L2', 'siamesefit': 'SiameseFit', 'proposed': 'Proposed'}
FIELD_STYLE = {'reference': ('#0072B2', '-'), 'start': ('0.35', ':'), **{m: STYLE[m][1:] for m in field.METHODS}}
FIELD_COLUMNS = ('start',) + field.METHODS
FIELD_WELL = volve.WELL_X / 1e3                                   # km along the line


def field_results(name):
    return json.load(open(os.path.join(RESULTS, 'volve', name)))


def field_runs(method):
    """Runs of a misfit with its default step (SiameseFit and the proposed misfit three seeds, L2 one run)."""
    if method in ('start', 'reference'):
        return [method]
    return [field.run_name(method, seed=k) for k in field.SEEDS[method]]


def field_model(name, data='field'):
    """Model 'reference' or 'start', or the final model of seed 0 of a misfit (not in the archive of the results)."""
    if name in ('reference', 'start'):
        return volve.load_model(name).astype(float)
    return np.load(os.path.join(RESULTS, 'volve', data, field.run_name(name), 'model_final.npy')).astype(float)


# rows of Table IV and their format
FIELD_ROWS = (('Held-out correlation', '%.2f'), ('Layer velocity (m/s)', '%.0f'), ('Error, 2.3--3.3~km (m/s)', '%.0f'),
              ('Error, 0.2--2~km (m/s)', '%.0f'), ('Lateral variation (m/s)', '%.0f'), ('Image similarity', '%.2f'))


def field_values(run):
    """Values of a run, or of the start, in FIELD_ROWS: fit to the held-out shots in 3-10 Hz, measures of the model
    against the horizontal velocity of 2008 and similarity of its image to that of the reference."""
    m = field_results('measures.json')[run]
    return [field_results(os.path.join('field', 'heldout_summary.json'))['3-10Hz'][run]['correlation_mean'],
            m['layer_velocity'], m['error_layer'], m['error_shallow'], m['lateral_variation'],
            float(np.mean(field_results('image_similarity.json')[run]['300']['reference']))]


def table_field():
    """Table IV: FIELD_ROWS of the start and of the three misfits, and time and peak GPU memory of one inversion run
    alone (results/volve/timing)."""
    values = {k: np.array([field_values(r) for r in field_runs(k)]) for k in FIELD_COLUMNS}
    lines = ['\\begin{tabular}{lcccc}', '\\hline', ' & Start & L2 & SiameseFit & Proposed \\\\', '\\hline']
    for i, (name, fmt) in enumerate(FIELD_ROWS):
        lines.append(name + ' & ' + ' & '.join(pm(values[k][:, i], fmt) for k in FIELD_COLUMNS) + ' \\\\')
    lines.append('\\hline')
    runs_ = [field_results(os.path.join('timing', field.run_name(m), 'summary.json')) for m in field.METHODS]
    for name, key, fmt in (('Time (min)', 'minutes', '%.1f'), ('Memory (GiB)', 'peak_memory_gib', '%.2f')):
        lines.append(name + ' & -- & ' + ' & '.join(fmt % r[key] for r in runs_) + ' \\\\')
    write_table('tab_field', lines + ['\\hline', '\\end{tabular}'])


def table_field_steps():
    """Supplementary: correlation with the validation shots in 3-10 Hz of the models inverted with each step; the best
    of each misfit, its default step, in bold."""
    fit = field_results(os.path.join('field', 'validation_summary.json'))['3-10Hz']
    steps = sorted({s for m in field.METHODS for s in field.STEP_GRID[m]})
    lines = ['\\begin{tabular}{l' + 'c' * len(steps) + '}', '\\hline',
             'Misfit & ' + ' & '.join('%g' % s for s in steps) + ' \\\\', '\\hline']
    for m in field.METHODS:
        score = {s: fit[field.run_name(m, s)]['correlation_mean'] for s in field.STEP_GRID[m]}
        cell = lambda s: ('\\textbf{%.3f}' if s == max(score, key=score.get) else '%.3f') % score[s]
        lines.append(FIELD_NAMES[m] + ' & ' + ' & '.join(cell(s) if s in score else '--' for s in steps) + ' \\\\')
    write_table('tab_supp_field_steps', lines + ['\\hline', '\\end{tabular}'])


def table_field_image():
    """Supplementary: similarity of the images to that of the reference in four ranges of depth, with the models
    smoothed over 300 m before the migration, and mean of the ranges with the other smoothings (seed 0)."""
    lines = ['\\begin{tabular}{lcccccccc}', '\\hline',
             ' & \\multicolumn{5}{c}{300~m, by depth (km)} & & \\multicolumn{2}{c}{Other smoothing} \\\\',
             '\\cline{2-6} \\cline{8-9}',
             'Velocity model & 0.4--1.0 & 1.0--1.7 & 1.7--2.4 & 2.4--3.3 & Mean & & 150~m & 600~m \\\\', '\\hline']
    s = field_results('image_similarity.json')
    for k in FIELD_COLUMNS:
        v = np.array([s[r]['300']['reference'] for r in field_runs(k)])                  # [runs, ranges of depth]
        first = s[field_runs(k)[0]]
        other = ['%.2f' % np.mean(first[w]['reference']) if w in first else '--' for w in ('150', '600')]
        depths = [pm(q, '%.2f') for q in list(v.T) + [v.mean(1)]]
        lines.append('%s & %s & & %s \\\\' % (FIELD_NAMES[k], ' & '.join(depths), ' & '.join(other)))
    write_table('tab_supp_field_image', lines + ['\\hline', '\\end{tabular}'])


def table_field_well():
    """Supplementary: interval velocities at well 15/9-19 SR of the check-shot and of the models converted to vertical
    velocity. Needs the check-shot (data/volve) and the final models of the runs (not in the archive)."""
    depths, checkshot = field.interval_velocities()
    path = lambda run: os.path.join(RESULTS, 'volve', 'field', run, 'model_final.npy')
    v = {k: [field.interval_velocities(volve.load_model(r if k == 'start' else path(r)))[1] for r in field_runs(k)]
         for k in FIELD_COLUMNS}
    lines = ['\\begin{tabular}{lccccc}', '\\hline', 'Depth (km) & Check-shot & Start & L2 & SiameseFit & Proposed \\\\',
             '\\hline']
    for j in range(len(checkshot)):
        cells = ' & '.join(pm([q[j] for q in v[k]], '%.0f') for k in FIELD_COLUMNS)
        lines.append('%.2f--%.2f & %.0f & %s \\\\' % (depths[j] / 1e3, depths[j + 1] / 1e3, checkshot[j], cells))
    write_table('tab_supp_field_well', lines + ['\\hline', '\\end{tabular}'])


def arrow(a, tip, tail, color='w'):
    a.annotate('', xy=tip, xytext=tail, arrowprops=dict(arrowstyle='-|>', color=color, lw=1.0, mutation_scale=7,
                                                        shrinkA=0, shrinkB=0))


def field_axes(a, j, name, xlim, ylim, yticks, well='w', lw=0.8):
    """Limits, ticks, title and position of the well of panel j of a row of sections of the line."""
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    a.axvline(FIELD_WELL, color=well, lw=lw, ls='--')
    a.set_title('(%s) %s' % (LETTERS[j], name), fontsize=8, pad=2)
    a.tick_params(labelsize=7)
    a.set_xticks([4, 6, 8, 10])
    a.set_yticks(yticks)
    a.set_xlabel('Distance (km)', fontsize=7)
    if j:
        a.set_yticklabels([])
    else:
        a.set_ylabel('Depth (km)', fontsize=7)


def field_model_panel(a, j, m, name):
    """Velocity model of the line, 3-11 km and the upper 3.6 km."""
    im = a.imshow(m, cmap='turbo', vmin=1450, vmax=4700, extent=[0, 14, 4, 0], aspect='auto', interpolation='nearest',
                  rasterized=True)
    field_axes(a, j, name, (3, 11), (3.6, 0), [0, 1, 2, 3])
    return im


def field_colorbar(fig, im, cell):
    cb = fig.colorbar(im, cax=fig.add_subplot(cell))
    cb.set_label('Velocity (m/s)', fontsize=7)
    cb.ax.tick_params(labelsize=7)


# arrows at the features discussed in the text, (tip, tail) in km
FIELD_ARROWS = {'l2': [((7.1, .85), (8.4, 1.45)), ((4.2, .45), (5.6, .95))],
                'siamesefit': [((6.4, 2.95), (5.3, 2.25))], 'proposed': [((6.4, 2.92), (5.3, 2.25))]}
IMAGE_ARROWS = {'l2': [((3.8, 2.75), (4.4, 1.95)), ((10.05, 3.0), (9.4, 2.2))],
                'siamesefit': [((4.55, 2.72), (3.95, 1.95)), ((10.1, 2.9), (9.45, 2.1))]}


def fig_field():
    """Fig. 5: horizontal velocity of 2008, starting model and the three inverted models (seed 0)."""
    top, row, bottom = .2, .75, .34
    h = top + row + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    gs = fig.add_gridspec(1, 6, width_ratios=[1] * 5 + [.05], wspace=.07, left=.05, right=.93, top=1 - top / h,
                          bottom=bottom / h)
    for j, k in enumerate(('reference',) + FIELD_COLUMNS):
        a = fig.add_subplot(gs[0, j])
        im = field_model_panel(a, j, field_model(k), FIELD_NAMES[k])
        for tip, tail in FIELD_ARROWS.get(k, ()):
            arrow(a, tip, tail)
    field_colorbar(fig, im, gs[0, 5])
    save(fig, 'fig_field')


def fig_field_gathers():
    """Fig. 6: held-out shot closest to the mean correlations, simulated (mirrored), observed and simulated records, and
    the correlation of every held-out shot (seed 0). Needs results/volve/gathers.npz (python -m utils.field gathers)."""
    G = np.load(os.path.join(RESULTS, 'volve', 'gathers.npz'))
    fit = field_results(os.path.join('field', 'heldout_summary.json'))['3-10Hz']
    dt, shot, sx = float(G['dt']), int(G['shot']), G['sx'] / 1e3
    off = G['gx'] - G['sx'][shot]
    o = np.argsort(off)
    o = o[off[o] >= 0]
    n, valid = len(o), G['valid'][o]
    t1 = int(3.2 / dt) + 1

    def panel(key):
        g = G[key][:t1][:, o] * valid
        return g / (np.percentile(np.abs(g), 99.0) + 1e-30)

    top, row, bottom = .19, 1.0, .34
    h = top + row + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    outer = fig.add_gridspec(1, 2, width_ratios=[4, 1.25], wspace=.17, left=.045, right=.99, top=1 - top / h,
                             bottom=bottom / h)
    gs = outer[0].subgridspec(1, 4, wspace=.06)
    ob = panel('observed')
    for j, k in enumerate(FIELD_COLUMNS):
        a = fig.add_subplot(gs[0, j])
        s = panel(field_runs(k)[0])
        a.imshow(np.concatenate([s[:, ::-1], ob, s[:, ::-1]], 1), cmap='gray', vmin=-1, vmax=1, aspect='auto',
                 interpolation='bilinear', extent=[0, 3 * n, t1 * dt, 0], rasterized=True)
        for e in (n, 2 * n):
            a.axvline(e, color='tab:red', lw=.5, ls='--')
        for c, lab in ((n / 2, 'Sim.'), (1.5 * n, 'Obs.'), (2.5 * n, 'Sim.')):
            a.text(c, .06, lab, ha='center', va='top', fontsize=6, bbox=dict(fc='w', ec='none', alpha=.8, pad=.8))
        a.add_patch(matplotlib.patches.Ellipse((n, 2.58), .75 * n, .42, fill=False, ec='#00BFFF', lw=1.0))
        a.set_xlim(0, 3 * n)
        a.set_xticks([n, 2 * n])
        a.set_xticklabels(['%.1f' % (off[o][0] / 1e3), '%.1f' % (off[o][-1] / 1e3)])
        a.tick_params(labelsize=6.5)
        a.set_title('(%s) %s' % (LETTERS[j], FIELD_NAMES[k]), fontsize=8, pad=2)
        a.set_xlabel('Offset (km)', fontsize=7)
        if j:
            a.set_yticklabels([])
        else:
            a.set_ylabel('Time (s)', fontsize=7)
    a = fig.add_subplot(outer[1])
    for k in FIELD_COLUMNS:
        color, ls = FIELD_STYLE[k]
        a.plot(sx, fit[field_runs(k)[0]]['by_shot'], color=color, ls=ls, lw=1.0, label=FIELD_NAMES[k])
    a.plot([sx[shot]] * 2, [.1, 1], color='.5', lw=.6, ls=':')          # ends above the legend
    a.set_xlim(sx.min(), sx.max())
    a.set_ylim(-.3, 1)
    a.set_xlabel('Source position (km)', fontsize=7)
    a.set_ylabel('Correlation', fontsize=7, labelpad=1)
    a.tick_params(labelsize=6.5)
    a.set_title('(e) Held-out shots', fontsize=8, pad=2)
    a.legend(fontsize=5.5, ncol=2, loc='lower center', frameon=False, handlelength=1.5, columnspacing=.7,
             borderaxespad=.2)
    save(fig, 'fig_field_gathers')


def fig_field_images():
    """Fig. 7: Kirchhoff migrations of the line in the reference and in the inverted models (seed 0), smoothed over
    300 m, at the depth of the vertical velocity of 2008, with one gain per depth (rms along the line over 500 m).
    Needs the images of utils.volve_migration (not in the archive of the results)."""
    z, x = volve_migration.ZC / 1e3, volve_migration.XC / 1e3
    top, row, bottom = .17, .95, .33
    h = top + row + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    gs = fig.add_gridspec(1, 4, wspace=.05, left=.05, right=.995, top=1 - top / h, bottom=bottom / h)
    for j, k in enumerate(('reference',) + field.METHODS):
        im = volve_migration.at_vertical_depth(os.path.join(RESULTS, 'volve', 'images', field_runs(k)[0] + '_s300.npz'))
        n = int(round(.5 / (z[1] - z[0]))) | 1
        gain = np.sqrt(np.convolve((im[:, (x >= 3.5) & (x <= 10.5)] ** 2).mean(1), np.ones(n) / n, 'same'))
        a = fig.add_subplot(gs[0, j])
        a.imshow(im / (gain[:, None] + 1e-3 * gain.max()), cmap='gray', vmin=-2, vmax=2,
                 extent=[x[0], x[-1], z[-1], z[0]], aspect='auto', interpolation='bilinear', rasterized=True)
        field_axes(a, j, FIELD_NAMES[k], (3.5, 10.5), (3.6, .4), [1, 2, 3], well='tab:red', lw=.7)
        for tip, tail in IMAGE_ARROWS.get(k, ()):
            arrow(a, tip, tail, '#00BFFF')
    save(fig, 'fig_field_images')


def fig_field_well():
    """Fig. 8: vertical velocity at well 15/9-19 SR of the model of 2008, of the start and of the inverted models
    (seed 0) against the interval velocity of the check-shot."""
    depths, checkshot = field.interval_velocities()
    z = np.arange(volve.NZ) * volve.DX / 1e3
    fig, a = plt.subplots(figsize=(COLUMN, 1.55))
    a.plot(np.repeat(depths / 1e3, 2)[1:-1], np.repeat(checkshot / 1e3, 2), color='k', lw=2.4, alpha=.35,
           label='Check-shot')
    for k in ('reference',) + FIELD_COLUMNS:
        color, ls = FIELD_STYLE[k]
        a.plot(z, field.vertical_velocity(field_model(k)) / 1e3, color=color, ls=ls, lw=1.0,
               label='Starting model' if k == 'start' else FIELD_NAMES[k])
    a.set_xlim(0, 3.4)
    a.set_ylim(1.4, 5.3)
    a.set_xlabel('Depth (km)', fontsize=8)
    a.set_ylabel('Vertical velocity (km/s)', fontsize=8)
    a.tick_params(labelsize=7)
    a.legend(fontsize=6.5, ncol=2, loc='upper left', frameon=False)
    fig.tight_layout(pad=.3)
    save(fig, 'fig_field_well')


def fig_supp_field_twins():
    """Fig. S4: models that the proposed misfit inverts from records simulated in the model of 2008 without and with its
    anisotropy (seed 0), and the mean profiles of the line."""
    reference = field_model('reference')
    iso, vti = (field_model('proposed', twin) for twin in ('twin_iso', 'twin_vti'))
    top, row, bottom = .2, 1.5, .36
    h = top + row + bottom
    fig = plt.figure(figsize=(WIDTH, h))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, .05, .47, .93], wspace=.09, left=.055, right=.99,
                          top=1 - top / h, bottom=bottom / h)
    for j, (m, name) in enumerate(((reference, '2008'), (iso, 'Isotropic records'), (vti, 'Anisotropic records'))):
        im = field_model_panel(fig.add_subplot(gs[0, j]), j, m, name)
    field_colorbar(fig, im, gs[0, 3])
    a = fig.add_subplot(gs[0, 5])
    x, z = np.arange(volve.NX) * volve.DX, np.arange(volve.NZ) * volve.DX / 1e3
    line = (x >= field.X_RANGE[0]) & (x <= field.X_RANGE[1])
    for m, name, (color, ls) in ((reference, '2008', FIELD_STYLE['reference']),
                                 (field_model('start'), 'Start', FIELD_STYLE['start']),
                                 (iso, 'Isotropic', ('#009E73', '-')), (vti, 'Anisotropic', ('#E69F00', '-')),
                                 (field_model('proposed'), 'Field', FIELD_STYLE['proposed'])):
        a.plot(m[:, line].mean(1) / 1e3, z, color=color, ls=ls, lw=1.0, label=name)
    a.set_ylim(3.6, 0)
    a.set_xlim(1.4, 4.9)
    a.set_xlabel('Mean velocity (km/s)', fontsize=7)
    a.set_ylabel('Depth (km)', fontsize=7, labelpad=3)
    a.tick_params(labelsize=7)
    a.set_title('(d) Mean of the line', fontsize=8, pad=2)
    a.legend(fontsize=6.5, loc='upper right', frameon=False, borderaxespad=.3, handlelength=1.4)
    save(fig, 'fig_supp_field_twins')


# ----------------------------------------------------------------------------- F. supplementary material

def table_seeds():
    """Final SNR and SSIM of every seed in the cycle-skipping test."""
    lines = [r'\begin{tabular}{llccccc}', r'\hline',
             r'Model & Misfit & Seed 0 & Seed 1 & Seed 2 & Seed 3 & Seed 4 \\', r'\hline']
    for k, model in enumerate(MODELS):
        if k:
            lines.append(r'\hline')
        for j, m in enumerate(['mpbae'] + [c for c in CYCLE if c not in DETERMINISTIC]):
            cells = ['%.2f / %.3f' % tuple(metrics(r)[-1, 3:5]) for r in runs(model, m)]
            lines.append(r'%s & %s & %s \\' % (NAMES[model] if j == 0 else '', STYLE[m][0], ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_seeds', lines)


MS_STEPS = (10, 20, 40)
MS_CASES = [('marm', None, 'Marmousi2'), ('over', None, 'Overthrust'),
            ('marm', 'lowcut3', 'Marmousi2, below 3 Hz removed'), ('marm', 'lowcut5', 'Marmousi2, below 5 Hz removed')]
MS_LOWCUT = [('marm', 'lowcut3', 'Marmousi2, below 3 Hz removed'), ('marm', 'lowcut5', 'Marmousi2, below 5 Hz removed'),
             ('over', 'lowcut3', 'Overthrust, below 3 Hz removed'), ('over', 'lowcut5', 'Overthrust, below 5 Hz removed')]


def table_supp_multiscale():
    """Final SNR and SSIM of multiscale L2 for every step of the grid, the selected step in bold."""
    lines = [r'\begin{tabular}{l' + 'c' * len(MS_STEPS) + '}', r'\hline',
             'Test & ' + ' & '.join('%d m/s' % s for s in MS_STEPS) + r' \\', r'\hline']
    for model, test, name in MS_CASES:
        sel = step(model, 'l2_multiscale')
        g = grid(model, 'l2_multiscale', test)
        cells = []
        for st in MS_STEPS:
            mt = metrics(g[st])[-1]
            c = '%.2f / %.3f' % (mt[3], mt[4])
            cells.append(('\\textbf{%s}' % c) if st == sel else c)
        lines.append(name + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_multiscale', lines)


def fig_supp_multiscale():
    """Final models of multiscale L2 at the selected steps without the low frequencies (name, SNR and SSIM above each
    panel)."""
    hr = [protocol.MODELS[m]['shape'][0] / protocol.MODELS[m]['shape'][1] for m, _, _ in MS_LOWCUT]
    fig, ax = plt.subplots(len(MS_LOWCUT), 1, figsize=(0.62 * WIDTH, 5.2), gridspec_kw={'height_ratios': hr,
                                                                                        'hspace': 0.28})
    for k, (a, (model, test, name)) in enumerate(zip(ax, MS_LOWCUT)):
        true = true_model(model)
        run = runs(model, 'l2_multiscale', test)[0]
        mt = metrics(run)[-1]
        im = a.imshow(np.load(os.path.join(run, 'model_final.npy')), cmap='turbo', vmin=true.min(), vmax=true.max(),
                      extent=extent_model(model), aspect='auto')
        a.set_title('(%s) %s' % (LETTERS[k], name), loc='left', fontsize=8, pad=2)
        a.set_title('%.2f dB, %.3f' % (mt[3], mt[4]), loc='right', fontsize=8, pad=2)
        a.set_ylabel('Depth (km)')
        if k < len(MS_LOWCUT) - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel('Distance (km)')
        cb = fig.colorbar(im, ax=a, fraction=0.03, pad=0.01)
        cb.set_label('m/s', fontsize=7)
        cb.ax.tick_params(labelsize=6)
    save(fig, 'fig_supp_multiscale')


SETTINGS = [('l2', 'L2'), ('l2_multiscale', 'Multiscale L2'), ('envelope', 'Envelope'), ('w2', 'W$_2$'),
            ('awi', 'AWI'), ('mpbae', 'MPBAE'), ('mpbaep', 'MPBAEP'), ('siamesefit', 'SiameseFit'),
            ('proposed', 'Proposed')]


def eps_tex(e):
    return '$10^{%d}$' % int(round(np.log10(e)))


def table_supp_settings():
    """Step and epsilon of Adam of each misfit (defaults of utils.fwi)."""
    lines = [r'\begin{tabular}{lccc}', r'\hline',
             r' & \multicolumn{2}{c}{Step (m/s)} & \\ \cline{2-3}',
             r'Misfit & Marmousi2 & Overthrust & $\epsilon$ of Adam \\', r'\hline']
    for m, name in SETTINGS:
        ms = m == 'l2_multiscale'
        st = [fwi.step_of(model, 'linear', 'l2' if ms else m, ms) for model in MODELS]
        lines.append(r'%s & %g & %g & %s \\' % (name, st[0][0], st[1][0], eps_tex(st[0][1])))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_settings', lines)


MAXIMA = [('proposed', 'Distance of SiameseFit (proposed)'), ('proposed_l2', 'L2'), ('proposed_w2', 'W$_2$'),
          ('proposed_awi', 'AWI')]


def table_supp_maxima():
    """Block maxima of the proposed operator compared by L2, W2 and AWI in place of the distance of SiameseFit."""
    lines = [r'\begin{tabular}{lcccccc}', r'\hline',
             r' & \multicolumn{3}{c}{Marmousi2} & \multicolumn{3}{c}{Overthrust} \\ \cline{2-4} \cline{5-7}',
             r'Distance & Step & SNR (dB) & SSIM & Step & SNR (dB) & SSIM \\', r'\hline']
    for m, name in MAXIMA:
        cells = []
        for model in MODELS:
            r = runs(model, m)
            cells.append('%g & %s & %s' % (step(model, m), pm(final(r, 3), '%.2f'), pm(final(r, 4), '%.3f')))
        lines.append(r'%s & %s \\' % (name, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_maxima', lines)


def table_supp_classical():
    """Final SNR (dB) / SSIM of the classical misfits for every step of their grid (seed 0), the selected step in
    bold."""
    grids = {(model, c): grid(model, c) for model in MODELS for c in CLASSICAL}
    steps = sorted({v for g in grids.values() for v in g})
    lines = [r'\begin{tabular}{ll' + 'c' * len(steps) + '}', r'\hline',
             r' & & \multicolumn{%d}{c}{Step (m/s)} \\ \cline{3-%d}' % (len(steps), len(steps) + 2),
             r'Model & Misfit & ' + ' & '.join('%g' % v for v in steps) + r' \\', r'\hline']
    for k, model in enumerate(MODELS):
        if k:
            lines.append(r'\hline')
        for j, c in enumerate(CLASSICAL):
            cells = []
            for v in steps:
                r = grids[model, c].get(v)
                if r is None:
                    cells.append('--')
                    continue
                t = '%.2f / %.3f' % (metrics(r)[-1, 3], metrics(r)[-1, 4])
                cells.append(r'\textbf{%s}' % t if v == step(model, c) else t)
            lines.append(r'%s & %s & %s \\' % (NAMES[model] if j == 0 else '', STYLE[c][0], ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_classical', lines)


DD_MODELS = [('initial', 'Initial model', ('0.35', ':')), ('l2', 'L2', STYLE['l2'][1:]),
             ('l2_ms', 'Multiscale L2', STYLE['l2_multiscale'][1:]), ('mpbaep', 'MPBAEP', STYLE['mpbaep'][1:]),
             ('siamesefit', 'SiameseFit', STYLE['siamesefit'][1:]), ('proposed', 'Proposed', STYLE['proposed'][1:])]


def fig_supp_datadomain():
    """Escape seen in the data (utils.analysis datadomain): lag of the early arrivals between simulated and observed
    traces of the Marmousi2 model, maps for the initial model, L2 and the proposed misfit, share of cycle-skipped
    traces against offset and trace overlays."""
    d = analysis('datadomain.npz')
    hp, dt = float(d['half_period']), float(d['dt'])
    off, shot, rec = d['offset'] / 1000, d['shot'], d['receiver']
    fig = plt.figure(figsize=(WIDTH, 4.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    k = 0
    top = []
    for j, (m, lab) in enumerate((('initial', 'Initial model'), ('l2', 'L2'), ('proposed', 'Proposed'))):
        a = fig.add_subplot(gs[0, j])
        top.append(a)
        sc = a.scatter(d['rx'][shot, rec] / 1000, d['sx'][shot] / 1000, c=d['lag_' + m], cmap='coolwarm', vmin=-0.4,
                       vmax=0.4, s=1.5, lw=0, rasterized=True)
        a.set_xlabel('Receiver (km)')
        if j == 0:
            a.set_ylabel('Source (km)')
        title(a, k, '%s, %.0f%% skipped' % (lab, 100 * np.mean(np.abs(d['lag_' + m]) > hp)))
        k += 1
    cb = fig.colorbar(sc, ax=top, location='right', shrink=0.9, pad=0.02)
    cb.set_label('Lag (s)')
    a = fig.add_subplot(gs[1, 0])
    edges = np.arange(5.5, 14.5, 1.0)
    mid = 0.5 * (edges[1:] + edges[:-1])
    for m, lab, (color, ls) in DD_MODELS:
        frac = [np.mean(np.abs(d['lag_' + m][(off >= u) & (off < v)]) > hp) if ((off >= u) & (off < v)).any()
                else np.nan for u, v in zip(edges[:-1], edges[1:])]
        a.plot(mid, frac, color=color, ls=ls, marker='o', ms=2.5, lw=1.0, label=lab)
    a.set_xlabel('Offset (km)')
    a.set_ylabel('Share with |lag| > %.0f ms' % (1e3 * hp))
    a.set_ylim(-0.03, 1.03)
    title(a, k, 'Cycle-skipped traces')
    k += 1
    i = int(d['overlay_shot'])
    # a trace typical of the escape: skipped for the initial model and L2, within 20 ms for the proposed misfit,
    # offset nearest 10 km
    sel = np.where((shot == i) & (np.abs(d['lag_initial']) > hp) & (np.abs(d['lag_l2']) > hp)
                   & (np.abs(d['lag_proposed']) < 0.02))[0]
    r = sel[np.argmin(np.abs(off[sel] - 10.0))]
    t0, t1 = float(d['win_start'][r]) - 0.3, float(d['win_end'][r]) + 0.4
    it = np.arange(int(t0 / dt), int(t1 / dt))
    obs = d['obs_overlay'][it, rec[r]]
    for j, group in enumerate((('initial', 'l2'), ('proposed', 'siamesefit'))):
        a = fig.add_subplot(gs[1, 1 + j])
        a.plot(it * dt, obs / np.abs(obs).max(), color='0.6', lw=2.0, label='Observed')
        for m in group:
            lab, (color, ls) = [(l_, st) for mm, l_, st in DD_MODELS if mm == m][0]
            sim = d['sim_overlay_' + m][it, rec[r]]
            a.plot(it * dt, sim / np.abs(sim).max(), color=color, ls=ls if m != 'initial' else '-', lw=1.0,
                   label='%s (lag %+.0f ms)' % (lab, 1e3 * d['lag_' + m][r]))
        a.axvspan(float(d['win_start'][r]), float(d['win_end'][r]), color='0.92', zorder=0)
        a.set_xlabel('Time (s)')
        a.set_yticks([])
        a.legend(loc='lower left', fontsize=6, frameon=False)
        title(a, k, 'Shot %d, offset %.1f km' % (i + 1, off[r]))
        k += 1
    h, lab = fig.axes[-3].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=6, bbox_to_anchor=(0.5, 0.0), frameon=False)
    save(fig, 'fig_supp_datadomain')


# masked metrics: the layer is located on the true model, its top in each column being the first cell with a velocity
# of at least LAYER_VELOCITY; "above" is every cell above that top (water included), "below" the rest. The SNR is
# computed on the cells of each part; the SSIM is the mean over the cells of each part of the SSIM map of the whole
# model (window and constants of utils.utils.ComputeSSIM).
LAYER_VELOCITY = 4000.0
MASKED = [('initial', 'Initial model'), ('l2', 'L2'), ('l2_multiscale', 'Multiscale L2'), ('envelope', 'Envelope'),
          ('w2', 'W$_2$'), ('awi', 'AWI'), ('mpbaep', 'MPBAEP'), ('siamesefit', 'SiameseFit'), ('proposed', 'Proposed')]


def ssim_map(rec, true, window_size=11):
    """SSIM map of utils.utils.ComputeSSIM (float64)."""
    a = torch.from_numpy(rec).view(1, 1, *rec.shape)
    b = torch.from_numpy(true).view(1, 1, *true.shape)
    w = create_window(window_size, 1).type_as(a)
    p = window_size // 2
    mu1, mu2 = F.conv2d(a, w, padding=p), F.conv2d(b, w, padding=p)
    s1 = F.conv2d(a * a, w, padding=p) - mu1 ** 2
    s2 = F.conv2d(b * b, w, padding=p) - mu2 ** 2
    s12 = F.conv2d(a * b, w, padding=p) - mu1 * mu2
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2))
    return m[0, 0].numpy()


def masked_metrics(rec, true, masks):
    rec, true = rec.astype(np.float64), true.astype(np.float64)
    smap = ssim_map(rec, true)
    out = {}
    for name, mk in masks.items():
        err = np.sum((rec[mk] - true[mk]) ** 2)
        out[name] = (10 * np.log10(np.sum(true[mk] ** 2) / err), float(smap[mk].mean()))
    assert abs(float(ComputeSSIM(rec, true)) - float(smap.mean())) < 1e-9
    return out


def table_supp_masked():
    """SNR and SSIM of the Marmousi2 models above and below the high-velocity layer."""
    true = true_model('marm').astype(np.float64)
    nz, nx = true.shape
    top = np.array([np.argmax(true[:, j] >= LAYER_VELOCITY) for j in range(nx)])
    above = np.arange(nz)[:, None] < top[None, :]
    masks = {'above': above, 'below': ~above}
    lines = [r'\begin{tabular}{lcccc}', r'\hline',
             r' & \multicolumn{2}{c}{Above the layer} & \multicolumn{2}{c}{Below the layer} \\ \cline{2-3} \cline{4-5}',
             r'Misfit & SNR (dB) & SSIM & SNR (dB) & SSIM \\', r'\hline']
    for m, name in MASKED:
        recs = [initial_model('marm').numpy()] if m == 'initial' else \
            [np.load(os.path.join(p, 'model_final.npy')) for p in runs('marm', m)]
        vals = [masked_metrics(rec, true, masks) for rec in recs]
        cells = []
        for part in ('above', 'below'):
            s = np.array([v[part][0] for v in vals])
            q = np.array([v[part][1] for v in vals])
            if len(vals) > 1:
                cells += [r'%.2f $\pm$ %.2f' % (s.mean(), s.std(ddof=1)), r'%.3f $\pm$ %.3f' % (q.mean(), q.std(ddof=1))]
            else:
                cells += ['%.2f' % s.mean(), '%.3f' % q.mean()]
        lines.append(r'%s & %s \\' % (name, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_masked', lines)


NOISE_TESTS = [(None, 'Noise-free'), ('noise20', 'White, 20 dB'), ('noise10', 'White, 10 dB'),
               ('bandnoise20', '2--20 Hz, 20 dB'), ('bandnoise10', '2--20 Hz, 10 dB')]
NOISE_METHODS = ['l2', 'huber', 'siamesefit', 'proposed', 'proposed_corrected']
NOISE_INITS = [('smooth', 'Smooth initial model'), ('linear', 'Linear initial model')]
NOISE_SEEDS = 3


def table_supp_noise():
    """Final SNR and SSIM of the noise test, smooth and linear initial models of the Marmousi2 model (seeds 0-2)."""
    lines = [r'\begin{tabular}{ll' + 'c' * len(NOISE_TESTS) + '}', r'\hline',
             r'Misfit & & ' + ' & '.join(n for _, n in NOISE_TESTS) + r' \\', r'\hline']
    for b, (init, iname) in enumerate(NOISE_INITS):
        if b:
            lines.append(r'\hline')
        lines.append(r'\multicolumn{%d}{l}{\textit{%s}} \\' % (2 + len(NOISE_TESTS), iname))
        for m in NOISE_METHODS:
            rs = [runs('marm', m, test, init, n=NOISE_SEEDS) for test, _ in NOISE_TESTS]
            if not any(rs):
                continue
            for col, metric, fmt in ((3, 'SNR', '%.2f'), (4, 'SSIM', '%.3f')):
                cells = [pm(final(r, col), fmt) if r else '--' for r in rs]
                lines.append(r'%s & %s & %s \\' % (STYLE[m][0] if col == 3 else '', metric, ' & '.join(cells)))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_noise', lines)


def fig_supp_noise_curves():
    """SNR and SSIM along the inversions with noise at 10 dB, smooth and linear initial models."""
    cases = [(init, iname, test, cname) for init, iname in NOISE_INITS
             for test, cname in (('noise10', 'white noise'), ('bandnoise10', 'noise in 2–20 Hz'))]
    fig, ax = plt.subplots(len(cases), 2, figsize=(WIDTH, 1.65 * len(cases)), constrained_layout=True)
    k = 0
    for i, (init, iname, test, cname) in enumerate(cases):
        im = initial_metrics('marm', init)
        for j, (col, name) in enumerate(((3, 'SNR (dB)'), (4, 'SSIM'))):
            a = ax[i, j]
            for m in NOISE_METHODS:
                r = runs('marm', m, test, init, n=NOISE_SEEDS)
                if not r:
                    continue
                x = metrics(r[0])[:, 0]
                std_band(a, x, [metrics(p)[:, col] for p in r], STYLE[m][1], STYLE[m][2], STYLE[m][0])
            a.axhline(im[j], color='0.45', ls=':', lw=1.0, label='Initial model')
            for e in (100, 200):
                a.axvline(e, color='0.75', lw=0.6, zorder=0)
            a.set_ylabel(name)
            if i == len(cases) - 1:
                a.set_xlabel('Epoch')
            title(a, k, '%s, %s, 10 dB' % (iname.split(' ')[0], cname))
            k += 1
    handles = {}
    for a in ax.ravel():
        for h, lab in zip(*a.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles.keys()), loc='upper center', ncol=6, bbox_to_anchor=(0.5, 0.0),
               frameon=False)
    save(fig, 'fig_supp_noise_curves')


SMOOTH_CONTROL = [('L2', 'l2', [None]), ('SiameseFit', 'siamesefit', [None]), ('Proposed', 'proposed', [None, 50]),
                  ('Envelope', 'envelope', [2.5, None]), ('W$_2$', 'w2', [5, None]), ('AWI', 'awi', [5, None])]


def table_supp_smooth_control():
    """Final SNR and SSIM from the smooth initial model of the Marmousi2 model (mean +- std when several seeds)."""
    init = initial_metrics('marm', 'smooth')
    lines = [r'\begin{tabular}{lccc}', r'\hline', r'Misfit & Step (m/s) & SNR (dB) & SSIM \\', r'\hline',
             r'Initial model & -- & %.2f & %.3f \\' % (init[0], init[1])]
    for lab, m, steps in SMOOTH_CONTROL:
        for j, lr in enumerate(steps):
            v = np.array([metrics(p)[-1, 3:5] for p in seeds(method_dir('marm', m, init='smooth', lr=lr))])
            if len(v) > 1:
                cell = r'%.2f $\pm$ %.2f & %.3f $\pm$ %.3f' % (v[:, 0].mean(), v[:, 0].std(ddof=1), v[:, 1].mean(),
                                                                v[:, 1].std(ddof=1))
            else:
                cell = '%.2f & %.3f' % tuple(v[0])
            lines.append(r'%s & %g & %s \\' % (lab if j == 0 else '', fwi.SMOOTH_STEP if lr is None else lr, cell))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_smooth_control', lines)


def table_supp_classical_check():
    """W2 and AWI misfits of the models on the straight line from the smooth initial model to the true model and of
    the final models from the smooth model, with their rms error against the true model."""
    c = json.load(open(os.path.join(RESULTS, 'analysis', 'check_w2_awi.json')))['data']
    rows = [('Initial model', c['line']['0.00']), ('25\\% of the way', c['line']['0.25']),
            ('50\\% of the way', c['line']['0.50']), ('75\\% of the way', c['line']['0.75']),
            ('True model', c['line']['1.00']), None,
            ('L2, 10 m/s', c['runs']['l2']), ('Proposed, 10 m/s', c['runs']['proposed']),
            ('W$_2$, 5 m/s', c['runs']['w2_lr5']), ('AWI, 5 m/s', c['runs']['awi_lr5'])]
    lines = [r'\begin{tabular}{lccc}', r'\hline',
             r'Model & W$_2$ ($\times 10^{3}$) & AWI ($\times 10^{3}$) & RMS error (m/s) \\', r'\hline']
    for row in rows:
        if row is None:
            lines.append(r'\hline')
            continue
        lab, v = row
        lines.append(r'%s & %.2f & %.2f & %.0f \\' % (lab, 1e3 * v['w2'], 1e3 * v['awi'], v['model_rms_error']))
    lines += [r'\hline', r'\end{tabular}']
    write_table('tab_supp_classical_check', lines)


# ----------------------------------------------------------------------------- G. Method section

INK, BACK = '0.15', '#C0392B'   # forward and backward paths
FEAT_C = '#F3E3EE'              # fixed operator (light tone of the colour of the proposed misfit)
METHOD_BLOCKS = (16, 8, 4)      # block sizes along the inversion (epochs 1-100, 101-200, 201-300 on the Marmousi2)


class Canvas:
    """Figure whose drawing coordinates are inches; thumbnails are axes placed in inches."""

    def __init__(self, width, height):
        self.W, self.H = width, height
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis('off')
        self.ax.set_zorder(10)  # arrows above the thumbnails

    def image(self, x, y, w, h, img, cmap, signed=False):
        """Thumbnail; signed fields get a symmetric scale clipped at the 99th percentile, the others the range between
        the 1st and 99th percentiles."""
        a = self.fig.add_axes([x / self.W, y / self.H, w / self.W, h / self.H])
        a.set_xticks([])
        a.set_yticks([])
        clip = np.percentile(np.abs(img), 99)
        lim = (-clip, clip) if signed else tuple(np.percentile(img, [1, 99]))
        a.imshow(img, cmap=cmap, aspect='auto', interpolation='bilinear', vmin=lim[0], vmax=lim[1])

    def stack(self, x, y, w, h, img, cmap, n=2, off=0.035):
        """Thumbnail with n empty frames behind it (a stack of feature maps)."""
        for k in range(n, 0, -1):
            a = self.fig.add_axes([(x + off * k) / self.W, (y + off * k) / self.H, w / self.W, h / self.H])
            a.set_xticks([])
            a.set_yticks([])
        self.image(x, y, w, h, img, cmap)

    def box(self, x, y, w, h, text='', fc='white', ec=INK, fontsize=8, lw=1.0):
        self.ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fc, ec=ec, lw=lw))
        if text:
            self.ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize)

    def arrow(self, p0, p1, color=INK, dashed=False, head=True, lw=1.2):
        self.ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(
            arrowstyle='-|>' if head else '-', color=color, lw=lw, linestyle=(0, (4, 2)) if dashed else '-',
            shrinkA=0, shrinkB=0, mutation_scale=9))

    def text(self, x, y, s, **kw):
        kw.setdefault('fontsize', 8)
        self.ax.text(x, y, s, **kw)


def method_pipeline(c):
    """Intermediate arrays of the proposed misfit for the shot of utils.analysis method (same filters)."""
    w, b = torch.from_numpy(c['weight']).float(), torch.from_numpy(c['bias']).float()
    out = {}
    with torch.no_grad():
        for key in ('o', 'u'):
            x = to_image(torch.from_numpy(c['d_obs' if key == 'o' else 'd_sim']).float())
            f = F.leaky_relu(F.conv2d(x / torch.norm(x, p=2), w, b, padding=w.shape[-1] // 2), 0.5)
            out['f' + key] = f[0]
            for B in METHOD_BLOCKS:
                out['p%s%d' % (key, B)] = nn.MaxPool2d(B, stride=B)(f)[0]
    return out


def save_method(fig, name):
    d = os.path.join(OUT, 'figures')
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.pdf'), dpi=300)
    fig.savefig(os.path.join(d, name + '.png'), dpi=200)
    plt.close(fig)
    print('saved', name)


def channel(out):
    """Channel shown in the figures: the one whose filtered observed record varies the most."""
    return int(torch.argmax(out['fo'].flatten(1).std(1)))


def fig_fwi_loop():
    """One iteration of FWI with the proposed misfit. Forward path (solid): the velocity model is simulated, both
    records go through the same fixed operator and the distance compares the outputs. Backward path (dashed): the
    distance is back-propagated through the operator to the adjoint source, and the adjoint wave equation gives the
    gradient that updates the model."""
    c = dict(analysis('method_shot.npz'))
    out = method_pipeline(c)
    cv = Canvas(6.9, 3.3)
    r1, r3, r4 = 2.72, 1.66, 0.55                  # centres of the observed, simulated and backward rows
    gw, gh, mw, mh = 0.5, 0.62, 1.25, 0.42          # gather and model thumbnails
    xm, xb, xg, xn, xz, xd = 0.1, 1.6, 2.75, 3.85, 5.3, 5.85
    bw, bh, nw, zw, zh, dw = 0.92, 0.46, 1.2, 0.24, 0.36, 0.75
    obs, sim = c['d_obs'][:, 0], c['d_sim'][:, 0]

    cv.image(xm, r3 - mh / 2, mw, mh, c['model'], 'turbo')
    cv.text(xm + mw / 2, r3 + mh / 2 + 0.06, r'Velocity model $\mathbf{m}$', ha='center', va='bottom')
    cv.box(xb, r3 - bh / 2, bw, bh, 'Wave equation')
    cv.arrow((xm + mw, r3), (xb, r3))
    cv.arrow((xb + bw, r3), (xg, r3))
    cv.image(xg, r3 - gh / 2, gw, gh, sim, 'gray', signed=True)
    cv.text(xg + gw / 2, r3 - gh / 2 - 0.05, r'Simulated $\mathbf{U}_s(\mathbf{m})$', ha='center', va='top')
    cv.image(xg, r1 - gh / 2, gw, gh, obs, 'gray', signed=True)
    cv.text(xg + gw / 2, r1 + gh / 2 + 0.05, r'Observed $\mathbf{D}_s$', ha='center', va='bottom')

    ny0, ny1 = r3 - 0.3, r1 + 0.3
    cv.box(xn, ny0, nw, ny1 - ny0, fc=FEAT_C)
    yc = (ny0 + ny1) / 2
    cv.text(xn + nw / 2, yc + 0.36, r'Fixed operator $\Phi$', ha='center', va='center', fontsize=8.5)
    steps = ['normalization', r'32 random filters, $g$', r'block maxima $\mathcal{M}_B$',
             r'$B=16\rightarrow8\rightarrow4$']
    for k, s in enumerate(steps):
        cv.text(xn + nw / 2, yc + 0.12 - 0.17 * k, s, ha='center', va='center', fontsize=6.5)
    cv.text(xn + nw / 2, ny0 + 0.1, 'no trained weights', ha='center', va='center', fontsize=6.5, style='italic')
    cv.arrow((xg + gw, r1), (xn, r1))
    cv.arrow((xg + gw, r3), (xn, r3))

    dy0, dy1 = r3 - 0.25, r1 + 0.25
    cv.box(xd, dy0, dw, dy1 - dy0, 'Distance\n' + r'$J$', fc='#EEEEEE', fontsize=8.5)
    ch = channel(out)
    for r, p in ((r1, out['po16']), (r3, out['pu16'])):
        cv.stack(xz, r - zh / 2, zw, zh, p[ch].numpy(), 'magma')
        cv.arrow((xn + nw, r), (xz, r))
        cv.arrow((xz + zw + 0.08, r), (xd, r))
    cv.text(xz + zw / 2 + 0.035, r1 + zh / 2 + 0.09, r'$\Phi(\bar{\mathbf{D}}_s)$', ha='center', va='bottom')
    cv.text(xz + zw / 2 + 0.035, r3 - zh / 2 - 0.05, r'$\Phi(\bar{\mathbf{U}}_s)$', ha='center', va='top')

    xc = xd + dw / 2
    cv.arrow((xc, dy0), (xc, r4), color=BACK, dashed=True, head=False)
    cv.arrow((xc, r4), (xg + gw, r4), color=BACK, dashed=True)
    cv.text((xc + xg + gw) / 2, r4 + 0.05, r'back-propagation through $\Phi$', color=BACK, ha='center',
            va='bottom', fontsize=7.5)
    cv.image(xg, r4 - gh / 2, gw, gh, c['adjoint'][:, 0], 'seismic', signed=True)
    cv.text(xg + gw / 2, r4 - gh / 2 - 0.05, r'Adjoint source $\partial J/\partial\mathbf{U}_s$', ha='center',
            va='top')
    cv.box(xb, r4 - bh / 2, bw, bh, 'Adjoint\nwave equation', ec=BACK)
    cv.arrow((xg, r4), (xb + bw, r4), color=BACK, dashed=True)
    cv.arrow((xb, r4), (xm + mw, r4), color=BACK, dashed=True)
    cv.image(xm, r4 - mh / 2, mw, mh, c['grad'], 'seismic', signed=True)
    cv.text(xm + mw / 2, r4 - mh / 2 - 0.05, r'Gradient $\partial J/\partial\mathbf{m}$', ha='center', va='top')
    cv.arrow((xm + mw / 2, r4 + mh / 2), (xm + mw / 2, r3 - mh / 2), color=BACK, dashed=True)
    cv.text(xm + mw / 2 + 0.05, (r3 + r4) / 2, 'model update: Adam,\n' + r'clipped to $[v_{\min},v_{\max}]$',
            color=BACK, ha='left', va='center', fontsize=7)
    save_method(cv.fig, 'fig_fwi_loop')


def fig_method():
    """The misfit on the two records. Rows: observed, simulated, difference of the maxima. Columns: record, one
    channel of the filtered and rectified record (largest spread), and its block maxima with blocks of 16, 8 and 4
    samples; the third row holds the difference of the maxima for each block size. Records clipped at their 98th
    percentile; the filtered records share one colour scale, each block size one scale for the two records, and the
    three differences one scale."""
    c = dict(analysis('method_shot.npz'))
    out = method_pipeline(c)
    W, H = WIDTH, 4.55
    fig = plt.figure(figsize=(W, H))
    nt = c['d_obs'].shape[0]
    x_km = c['x_r'][0, :, 1] / 1000.0
    ext = [x_km[0], x_km[-1], nt * protocol.DT, 0]

    def ext_b(B):  # extent covered by the blocks of size B
        p = out['po%d' % B]
        return [x_km[0], x_km[p.shape[-1] * B - 1], p.shape[-2] * B * protocol.DT, 0]

    ch = channel(out)
    pw, ph = 1.1, 1.0
    xs = [0.62, 1.98, 3.34, 4.62, 5.90]
    ys = {'o': 3.0, 'u': 1.86, 'd': 0.42}

    def axes(x, y):
        a = fig.add_axes([x / W, y / H, pw / W, ph / H])
        a.tick_params(labelsize=6, length=2, pad=1)
        return a

    def show(a, img, cmap, vmax, sym, extent):
        a.imshow(img, cmap=cmap, aspect='auto', vmin=-vmax if sym else 0, vmax=vmax, extent=extent,
                 interpolation='nearest')

    ax = {(r, k): axes(xs[k], ys[r]) for r in 'ou' for k in range(5)}
    ax.update({('d', k): axes(xs[k], ys['d']) for k in (2, 3, 4)})
    for r, key in (('o', 'd_obs'), ('u', 'd_sim')):
        img = c[key][:, 0]
        show(ax[r, 0], img, 'gray', np.percentile(np.abs(img), 98), True, ext)
    fo, fu = out['fo'][ch].numpy(), out['fu'][ch].numpy()
    v = max(np.percentile(fo, 99.5), np.percentile(fu, 99.5))
    show(ax['o', 1], fo, 'magma', v, False, ext)
    show(ax['u', 1], fu, 'magma', v, False, ext)
    diffs = {B: (out['po%d' % B] - out['pu%d' % B])[ch].numpy() for B in METHOD_BLOCKS}
    vd = max(np.percentile(np.abs(d), 99.5) for d in diffs.values())
    for k, B in zip((2, 3, 4), METHOD_BLOCKS):
        o, u = out['po%d' % B][ch].numpy(), out['pu%d' % B][ch].numpy()
        v = max(np.percentile(o, 99.5), np.percentile(u, 99.5))
        show(ax['o', k], o, 'magma', v, False, ext_b(B))
        show(ax['u', k], u, 'magma', v, False, ext_b(B))
        show(ax['d', k], diffs[B], 'seismic', vd, True, ext_b(B))
    for (r, k), a in ax.items():
        left = (k == 0) or (r == 'd' and k == 2)
        bottom = (r == 'd') or (r == 'u' and k < 2)
        a.set_yticks([0, 2, 4, 6] if left else [])
        a.set_xticks([0, 5, 10, 15] if bottom else [])
        if left:
            a.set_ylabel('Time (s)', fontsize=6.5, labelpad=1)
        if bottom:
            a.set_xlabel('Position (km)', fontsize=6.5, labelpad=1)
    order = [('o', k) for k in range(5)] + [('u', k) for k in range(5)] + [('d', k) for k in (2, 3, 4)]
    for letter, key in zip('abcdefghijklm', order):
        ax[key].text(0.04, 0.97, '(%s)' % letter, transform=ax[key].transAxes, ha='left', va='top', fontsize=6.5,
                     bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    y_head = ys['o'] + ph + 0.06
    heads = ['Record', 'Filters and rectifier\n' + r'$g(\mathbf{w}_c\ast\cdot)$, one channel']
    heads += [r'$B=%d$' % B + '\n(epochs %d–%d)' % (100 * j + 1, 100 * (j + 1)) for j, B in enumerate(METHOD_BLOCKS)]
    for x, s in zip(xs, heads):
        fig.text((x + pw / 2) / W, y_head / H, s, ha='center', va='bottom', fontsize=7.5, linespacing=1.15)
    x0, x1 = xs[2], xs[4] + pw
    fig.text((x0 + x1) / 2 / W, (y_head + 0.36) / H, r'Block maxima $\mathcal{M}_B$', ha='center', va='bottom',
             fontsize=7.5)
    fig.add_artist(matplotlib.lines.Line2D([x0 / W, x1 / W], [(y_head + 0.33) / H] * 2, color=INK, lw=0.6))
    fig.text(0.16 / W, (ys['o'] + ph / 2) / H, 'Observed\n' + r'$\mathbf{D}_s$', rotation=90, ha='center',
             va='center', fontsize=7.5, linespacing=1.15)
    fig.text(0.16 / W, (ys['u'] + ph / 2) / H, 'Simulated\n' + r'$\mathbf{U}_s(\mathbf{m}_0)$', rotation=90,
             ha='center', va='center', fontsize=7.5, linespacing=1.15)
    fig.text((xs[2] - 0.55) / W, (ys['d'] + ph / 2) / H,
             'Difference of the maxima\n' + r'$\Phi_c(\bar{\mathbf{D}}_s)-\Phi_c(\bar{\mathbf{U}}_s)$',
             ha='right', va='center', fontsize=7.5, linespacing=1.3)

    def arrow(p, q):
        fig.add_artist(matplotlib.patches.FancyArrowPatch((p[0] / W, p[1] / H), (q[0] / W, q[1] / H),
                                                          transform=fig.transFigure, arrowstyle='-|>',
                                                          mutation_scale=6, lw=0.8, color=INK))
    for r in 'ou':
        y = ys[r] + ph / 2
        arrow((xs[0] + pw + 0.03, y), (xs[1] - 0.03, y))
        arrow((xs[1] + pw + 0.03, y), (xs[2] - 0.03, y))
    save_method(fig, 'fig_method')


# ----------------------------------------------------------------------------- map of the article

# drawn with the default style
METHOD_FIGURES = {'fig_fwi_loop': fig_fwi_loop, 'fig_method': fig_method}
FIGURES = {
    # article
    'fig_cycle_models': fig_cycle_models, 'fig_cycle_curves': fig_cycle_curves, 'tab_cycle': table_cycle,
    'tab_ablation': table_ablation, 'fig_schedule_curves': fig_schedule_curves, 'tab_lowcut': table_lowcut,
    'fig_analysis': fig_analysis, 'tab_field': table_field, 'fig_field': fig_field,
    'fig_field_gathers': fig_field_gathers, 'fig_field_images': fig_field_images, 'fig_field_well': fig_field_well,
    # supplementary material
    'tab_supp_seeds': table_seeds, 'tab_supp_settings': table_supp_settings, 'tab_supp_classical': table_supp_classical,
    'tab_supp_multiscale': table_supp_multiscale, 'fig_supp_multiscale': fig_supp_multiscale,
    'fig_lowcut_curves': fig_lowcut_curves, 'tab_supp_operators': table_supp_operators,
    'tab_supp_siamesefit': table_supp_siamesefit, 'fig_supp_siamesefit': fig_supp_siamesefit,
    'tab_supp_draws': table_supp_draws,
    'tab_supp_maxima': table_supp_maxima, 'tab_supp_masked': table_supp_masked,
    'fig_supp_datadomain': fig_supp_datadomain, 'tab_supp_noise': table_supp_noise,
    'fig_supp_noise_curves': fig_supp_noise_curves, 'tab_supp_smooth_control': table_supp_smooth_control,
    'tab_supp_classical_check': table_supp_classical_check, 'tab_supp_field_steps': table_field_steps,
    'tab_supp_field_well': table_field_well, 'tab_supp_field_image': table_field_image,
    'fig_supp_field_twins': fig_supp_field_twins,
}


def main():
    global RESULTS, OUT
    names = list(METHOD_FIGURES) + list(FIGURES)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', nargs='+', default=names, choices=names)
    p.add_argument('--results', default=RESULTS, help='folder of the runs (default: results)')
    p.add_argument('--out', default=None, help='output folder (default: <results>/paper)')
    a = p.parse_args()
    RESULTS = os.path.abspath(a.results)
    OUT = os.path.abspath(a.out or os.path.join(RESULTS, 'paper'))
    skipped = []

    def make(name, f):
        try:
            f()
        except (FileNotFoundError, KeyError, IndexError) as e:   # runs or evaluations not done yet
            plt.close('all')
            skipped.append(name)
            print('skipped %s: %s: %s' % (name, type(e).__name__, e))

    for name in a.only:
        if name in METHOD_FIGURES:
            with plt.rc_context({'font.family': 'sans-serif', 'mathtext.fontset': 'dejavusans'}):
                make(name, METHOD_FIGURES[name])
    set_style()
    for name in a.only:
        if name in FIGURES:
            make(name, FIGURES[name])
    if skipped:
        print('%d of %d items skipped (missing results): %s' % (len(skipped), len(a.only), ' '.join(skipped)))


if __name__ == '__main__':
    main()

"""Quick check of the code: seed 0 of the cycle-skipping test (Table I) on both models and the three field inversions
from the horizontal velocity of the 2008 Volve model (protocol 'main', Table IV), compared with the runs of the
article.

    ./run_all.sh quick                          # the runs, in results_quick/, then this comparison
    python -m utils.quick                       # the comparison only (runs in BMFWI_RESULTS, default results/)
    python -m utils.quick --write-reference     # utils/quick_reference.json from the full results of the article

The reference holds the final SNR and SSIM of each synthetic run of the article (seed 0, and the mean and standard
deviation over its seeds) and, for each field run, the correlation with the held-out shots per band (seed 0, and the
mean and standard deviation over its seeds) and the two-way time error at the well. Runs on the GPU are not bit-for-bit reproducible (see the README), so a new seed 0 is expected to fall close to
the article, within the spread of its seeds, rather than to repeat it digit for digit.
"""
import argparse
import json
import os

import numpy as np

from utils import figures as F
from utils import protocol

REFERENCE = os.path.join(protocol.ROOT, 'utils', 'quick_reference.json')
SYNTHETIC = ['l2', 'l2_multiscale'] + F.CLASSICAL + F.CYCLE[1:]     # rows of Table I
LABELS = {'l2_multiscale': 'Multiscale L2', 'envelope': 'Envelope', 'w2': 'W2', 'awi': 'AWI'}


def label(method):
    return LABELS.get(method) or F.STYLE[method][0]


def synthetic(model, method, all_seeds):
    """[SNR, SSIM] at the last epoch of seed 0, or of every seed."""
    rs = F.runs(model, method)
    return [[float(v) for v in F.metrics(p)[-1, 3:5]] for p in (rs if all_seeds else rs[:1])]


FIELD = ['l2', 'siamesefit', 'proposed']                                   # field runs from vh2008, protocol 'main'
BANDS = ('3-5Hz', '3-7Hz', '3-10Hz')


def field(all_seeds):
    """Correlation with the held-out shots per band and two-way time error at the well (ms, epsilon conversion) of
    the field runs from vh2008, seed 0 or every seed."""
    held, well = F.field_summary('main'), F.field_summary('main', 'checkshot')
    out = {}
    for m in FIELD:
        seeds = F.FIELD_SEEDS if all_seeds and m != 'l2' else (0,)
        keys = [F.field_key('vh2008', m, k) for k in seeds]
        out[m] = {'correlation': [[held[b][k]['correlation_mean'] for b in BANDS] for k in keys],
                  'well_ms': [well[k]['epsilon_ms'] for k in keys]}
    return out


def write_reference():
    ref = {'synthetic': {}, 'field': {}}
    for m, v in field(True).items():
        c = np.array(v['correlation'])
        ref['field'][m] = {'seed0': c[0].tolist(), 'mean': c.mean(0).tolist(), 'n': len(c),
                           'std': (c.std(0, ddof=1) if len(c) > 1 else 0 * c[0]).tolist(), 'well_ms': v['well_ms'][0]}
    for model in F.MODELS:
        ref['synthetic'][model] = {}
        for m in SYNTHETIC:
            v = np.array(synthetic(model, m, True))
            ref['synthetic'][model][m] = {'seed0': v[0].tolist(), 'mean': v.mean(0).tolist(), 'n': len(v),
                                          'std': (v.std(0, ddof=1) if len(v) > 1 else 0 * v[0]).tolist()}
    json.dump(ref, open(REFERENCE, 'w'), indent=1)
    print('written:', REFERENCE)


def compare():
    ref = json.load(open(REFERENCE))
    print('Synthetic tests from the linear initial models: final SNR (dB) and SSIM')
    print('%-11s %-14s %-16s %-16s %s' % ('Model', 'Misfit', 'This run', 'Article, seed 0', 'Article, all seeds'))
    for model in F.MODELS:
        for m in SYNTHETIC:
            r = ref['synthetic'][model][m]
            try:
                snr, ssim = synthetic(model, m, False)[0]
                new = '%6.2f  %.3f' % (snr, ssim)
            except (IndexError, OSError):
                new = '   not run'
            seeds = ('%.2f +- %.2f  %.3f +- %.3f  (%d seeds)' % (r['mean'][0], r['std'][0], r['mean'][1], r['std'][1],
                                                                  r['n']) if r['n'] > 1 else 'deterministic')
            print('%-11s %-14s %-16s %6.2f  %.3f    %s' % (F.NAMES[model], label(m), new, r['seed0'][0], r['seed0'][1],
                                                         seeds))
    print('\nVolve, protocol main, from the horizontal velocity of the 2008 model: correlation with the held-out shots '
          'per band and two-way time error at the well (ms), this run / article seed 0 (article mean +- std over its '
          'seeds)')
    print('%-11s' % 'Misfit' + ''.join('%-27s' % b.replace('Hz', ' Hz') for b in BANDS) + 'Well')
    try:
        new = field(False)
    except (OSError, KeyError):
        new = {}
    for m in FIELD:
        r, n = ref['field'][m], new.get(m)
        cells = []
        for i in range(len(BANDS)):
            c = ('%.2f' % n['correlation'][0][i] if n else '--') + ' / %.2f' % r['seed0'][i]
            if r['n'] > 1:
                c += ' (%.2f +- %.2f)' % (r['mean'][i], r['std'][i])
            cells.append(c)
        cells.append(('%+.0f' % n['well_ms'][0] if n else '--') + ' / %+.0f' % r['well_ms'])
        print('%-11s' % label(m) + ''.join('%-27s' % c for c in cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write-reference', action='store_true', help='write the reference from the results of the article')
    p.add_argument('--results', default=None, help='folder of the runs (default: BMFWI_RESULTS or results)')
    a = p.parse_args()
    if a.results:
        F.RESULTS = os.path.abspath(a.results)
    write_reference() if a.write_reference else compare()


if __name__ == '__main__':
    main()

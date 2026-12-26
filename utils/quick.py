"""Quick check of the code: seed 0 of the cycle-skipping test (Table I) on both models and of the three inversions of
the Volve line, with their migrated images (Table IV), compared with the runs of the article.

    ./run_all.sh quick                          # the runs, in results_quick/, then this comparison
    python -m utils.quick                       # the comparison only (runs in BMFWI_RESULTS, default results/)
    python -m utils.quick --write-reference     # utils/quick_reference.json from the full results of the article

The reference holds the final SNR and SSIM of each synthetic run of the article and the values of Table IV of each field
run, for seed 0 and as the mean and standard deviation over the seeds. Runs on the GPU are not bit-for-bit reproducible
(see the README), so a new seed 0 is expected to fall close to the article, within the spread of its seeds, rather than
to repeat it digit for digit.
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


def statistics(values):
    """Seed 0, and mean and sample standard deviation over the seeds, of the rows of `values` (one per seed)."""
    v = np.array(values, float)
    return {'seed0': v[0].tolist(), 'mean': v.mean(0).tolist(), 'n': len(v),
            'std': (v.std(0, ddof=1) if len(v) > 1 else 0 * v[0]).tolist()}


def write_reference():
    ref = {'synthetic': {k: {m: statistics(synthetic(k, m, True)) for m in SYNTHETIC} for k in F.MODELS},
           'field': {m: statistics([F.field_values(r) for r in F.field_runs(m)]) for m in F.field.METHODS}}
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
    print('\nVolve line (Table IV): this run / article, seed 0 (article, mean +- standard deviation over its seeds)')
    new = {}
    for m in F.field.METHODS:
        try:
            new[m] = F.field_values(F.field.run_name(m))
        except (OSError, KeyError):
            pass
    print('%-26s' % '' + ''.join('%-32s' % label(m) for m in F.field.METHODS))
    for i, (name, fmt) in enumerate(F.FIELD_ROWS):
        line = '%-26s' % name.replace('--', '-').replace('~', ' ')
        for m in F.field.METHODS:
            r = ref['field'][m]
            cell = (fmt % new[m][i] if m in new else 'not run') + ' / ' + fmt % r['seed0'][i]
            if r['n'] > 1:
                cell += (' (' + fmt + ' +- ' + fmt + ')') % (r['mean'][i], r['std'][i])
            line += '%-32s' % cell
        print(line)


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

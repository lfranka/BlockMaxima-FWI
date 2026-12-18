"""Residual moveout of the common-image gathers of utils.volve_rtm (Table S12 of the supplementary material): how far
the images of the offset classes lie from each other in depth. With the right velocity, a reflector is imaged at the
same depth from every offset and the gather is flat.

At every position from X_RANGE[0] to X_RANGE[1] every X_STEP km, the gather is the mean over NX_AVG traces of the
Laplacian images of the offset classes, each trace scaled by its rms over AGC m. In windows of WIN m with a Hann taper,
every STEP m from Z_RANGE[0] to Z_RANGE[1] km, each class is cross-correlated with the sum of the classes, over lags of
up to MAX_LAG m; the depth shift of the class is the lag of the largest normalized correlation, kept if that is above
MIN_CORR. The residual moveout of the model is the mean absolute shift weighted by the correlation, overall and at each
position.

    python -m utils.volve_rtm_eval --root results/volve/rtm/gathers --out results/volve/rtm/moveout.json
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import uniform_filter1d

DX = 12.5                    # m, grid of the images
X_RANGE, X_STEP = (5.0, 9.5), 0.25
Z_RANGE = (2.0, 3.5)         # km
NX_AVG = 9
AGC = 500.0                  # m
WIN, STEP, MAX_LAG = 400.0, 100.0, 200.0   # m
MIN_CORR = 0.5


def moveout(cls, x_range=X_RANGE, z_range=Z_RANGE, dx=DX):
    """Mean absolute depth shift (m) of the classes, overall and at each position, and the number of shifts kept."""
    K, nz, nx = cls.shape
    win, step, lag = int(round(WIN / dx)), int(round(STEP / dx)), int(round(MAX_LAG / dx))
    taper = np.hanning(win)
    shifts, weights, per_x = [], [], []
    for xc in np.arange(x_range[0], x_range[1] + 1e-6, X_STEP):
        j = int(round(xc * 1000 / dx))
        g = cls[:, :, j - NX_AVG // 2:j + NX_AVG // 2 + 1].mean(2)
        g = g / (np.sqrt(uniform_filter1d(g ** 2, int(round(AGC / dx)), axis=-1)) + 1e-30)
        pilot = g.sum(0)
        s_x, w_x = [], []
        for i0 in range(int(z_range[0] * 1000 / dx), int(z_range[1] * 1000 / dx) - win, step):
            p = pilot[i0:i0 + win] * taper
            for k in range(K):
                c = np.full(2 * lag + 1, -1.0)
                for n, l in enumerate(range(-lag, lag + 1)):
                    if 0 <= i0 + l and i0 + l + win <= nz:
                        t = g[k, i0 + l:i0 + l + win] * taper
                        c[n] = (p * t).sum() / (np.sqrt((p ** 2).sum() * (t ** 2).sum()) + 1e-30)
                if c.max() > MIN_CORR:
                    s_x.append(abs(int(c.argmax()) - lag) * dx)
                    w_x.append(c.max())
        per_x.append(float(np.average(s_x, weights=w_x)) if s_x else float('nan'))
        shifts += s_x
        weights += w_x
    return float(np.average(shifts, weights=weights)), per_x, len(shifts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='output folder of utils.volve_rtm (one subfolder per model)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    models = {}
    for name in sorted(os.listdir(a.root)):
        f = os.path.join(a.root, name, 'classes_lap.npy')
        if not os.path.exists(f):
            continue
        m, per_x, n = moveout(np.load(f).astype(np.float64))
        models[name] = dict(moveout_m=m, moveout_per_x_m=per_x, shifts=n)
        print('%-22s %.1f m (%d shifts)' % (name, m, n))
    json.dump(dict(x_range_km=X_RANGE, x_step_km=X_STEP, z_range_km=Z_RANGE, traces=NX_AVG, agc_m=AGC, window_m=WIN,
                   step_m=STEP, max_lag_m=MAX_LAG, min_corr=MIN_CORR, models=models), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

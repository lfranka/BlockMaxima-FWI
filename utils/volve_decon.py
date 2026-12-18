"""Trace-by-trace predictive deconvolution of the Volve records before the reverse-time migration, against the
reverberation in the water layer (period about 0.12 s, the two-way time of the 80-100 m of water).

For each trace, the prediction filter a (LENGTH samples) predicts x(t + GAP) from x(t), ..., x(t - LENGTH + 1); it solves
the normal equations R a = r_gap, with R the Toeplitz autocorrelation over the design window (from DESIGN_DELAY after the
direct wave to the end of the record) and PREWHITEN of the zero lag added. The output is x(t) - sum_k a_k x(t - GAP - k),
which keeps the first GAP seconds of the wavelet and removes the periodic part predicted from earlier samples.
"""
import numpy as np
from scipy.linalg import solve_toeplitz

GAP = 0.08          # s, below the period of the reverberation
LENGTH = 0.32       # s, about 2.5 periods
PREWHITEN = 0.01
DESIGN_DELAY = 0.15  # s after the direct wave


def decon(d, t_direct, dt, gap=GAP, length=LENGTH, prewhiten=PREWHITEN, valid=None):
    """d [nt, shots, nrec] (band-passed records), t_direct [shots, nrec] (s). Returns the deconvolved records."""
    nt, ns, nr = d.shape
    g, n = int(round(gap / dt)), int(round(length / dt))
    t = np.arange(nt) * dt
    out = np.zeros_like(d)
    for i in range(ns):
        for j in range(nr):
            if valid is not None and not valid[i, j]:
                continue
            x = d[:, i, j].astype(np.float64)
            w = x * (t > t_direct[i, j] + DESIGN_DELAY)
            if not np.any(w):
                out[:, i, j] = x
                continue
            nfft = 1 << int(np.ceil(np.log2(2 * nt)))
            X = np.fft.rfft(w, nfft)
            r = np.fft.irfft(np.abs(X) ** 2, nfft)[:g + n]
            if r[0] <= 0:
                out[:, i, j] = x
                continue
            c = r[:n].copy()
            c[0] *= 1.0 + prewhiten
            a = solve_toeplitz(c, r[g:g + n])
            pred = np.convolve(x, a)[:nt]                    # sum_k a_k x(t - k)
            y = x.copy()
            y[g:] -= pred[:nt - g]
            out[:, i, j] = y
    return out

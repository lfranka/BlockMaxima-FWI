"""The PZ depth migration of Equinor (ST0202R08_PZ_PSDM_FULL_OFFSET_DEPTH, Kirchhoff migration of the whole 3D
ocean-bottom survey in the anisotropic model of 2008) along the line of the inversions, for panel (a) of Fig. 8, and
the similarity of the reverse-time migrations of utils.volve_rtm to it (Table S13 of the supplementary material).

    python -m utils.volve_psdm            # writes data/volve/stacks/psdm_line.npz
    python -m utils.volve_psdm similarity --rtm results/volve/rtm/stack --illum results/volve/rtm/illum \
        --out results/volve/rtm/psdm_similarity.json

The stack is not distributed with the repository: copy PSDM_FILE from the folder Seismic/ST0202/Stacks/ of the Volve
Data Village into data/volve/stacks/ (main() checks its SHA-256). The line of the inversions runs along the receiver
cable, with x = (XL - XL0) * XL_STEP in the crossline numbering of the 2008 model; the section is taken at the median
inline of the midpoints of the line (about 5050.6, 40 m off the cable towards the source line). The corners of both
grids (EBCDIC headers) give the UTM position of every point of the line and its inline and crossline in the grid of
the stack, which is interpolated bilinearly in (inline, crossline) every 12.5 m in x, at its own depth samples (5 m).

Similarity: each image (Laplacian of the stack compensated by the source and receiver illuminations,
utils.volve_rtm_illum.compensate) and the Equinor section are put on the grid of the section, band-passed in depth to
wavelengths of SIM_BAND and cut to SIM_X along the line. In windows of SIM_WINDOW (along the line, in depth), every
SIM_STEP, the normalized cross-correlation along depth is maximized over depth shifts of up to SIM_LAG; the similarity
of a range of depths (SIM_RANGES) is the mean of these maxima over its windows, written with the mean absolute shift.
The section is derived from the Volve data and stays out of the archive of the results; the similarity (scalars) does
not.
"""
import argparse
import hashlib
import json
import os

import numpy as np

from utils import volve

PSDM_FILE = 'ST0202R08_PZ_PSDM_FULL_OFFSET_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy'
PSDM_SHA = 'f31759d70429dfee87f4135de87ffa99023389dd3475c7940d9aafa833dff071'
STACK = os.path.join(volve.DATA, 'stacks', PSDM_FILE)
OUT = os.path.join(volve.DATA, 'stacks', 'psdm_line.npz')
# corners (inline, crossline, UTM x, UTM y) from the EBCDIC headers
VEL_CORNERS = ((4953, 1748, 440716.8, 6473987.7), (4953, 2732, 428782.2, 6476963.4), (5225, 1748, 442361.9, 6480585.7))
STACK_CORNERS = ((9985, 1932, 438727.0, 6475514.4), (9985, 2536, 431401.3, 6477341.0), (10369, 1932, 439888.3, 6480171.9))
DX_OUT = 12.5
SIM_BAND = (60.0, 500.0)          # m, wavelengths kept in depth
SIM_X = (3.5, 10.5)               # km along the line
SIM_WINDOW = (1.0, 0.6)           # km, along the line and in depth
SIM_STEP = (0.5, 0.3)             # km
SIM_LAG = 150.0                   # m, largest depth shift
SIM_RANGES = (('0.4-1.0 km', 0.4, 1.0), ('1.0-2.4 km', 1.0, 2.4), ('2.4-3.3 km', 2.4, 3.3))


def basis(corners):
    (i0, x0, e0, n0), (_, x1, e1, n1), (i2, _, e2, n2) = corners
    o = np.array([e0, n0])
    u_xl = (np.array([e1, n1]) - o) / (x1 - x0)
    u_il = (np.array([e2, n2]) - o) / (i2 - i0)
    return o, u_il, u_xl, i0, x0


def to_utm(il, xl, corners):
    o, u_il, u_xl, i0, x0 = basis(corners)
    return o + np.outer(il - i0, u_il) + np.outer(xl - x0, u_xl)


def to_grid(p, corners):
    o, u_il, u_xl, i0, x0 = basis(corners)
    a = np.linalg.solve(np.stack([u_il, u_xl], 1), (p - o).T)
    return a[0] + i0, a[1] + x0


def read_stack(path=STACK):
    f = np.memmap(path, dtype=np.uint8, mode='r')
    ns = int.from_bytes(bytes(f[3220:3222]), 'big')
    dz = int.from_bytes(bytes(f[3216:3218]), 'big') / 1000.0
    fmt = int.from_bytes(bytes(f[3224:3226]), 'big')
    tl = 240 + 4 * ns
    n = (len(f) - 3600) // tl
    raw = f[3600:3600 + n * tl].reshape(n, tl)
    il = raw[:, 188:192].copy().view('>i4').ravel()
    xl = raw[:, 192:196].copy().view('>i4').ravel()
    return raw, il, xl, ns, dz, fmt


def check(path=STACK):
    if not os.path.exists(path):
        raise SystemExit('missing: %s (Volve Data Village: Seismic/ST0202/Stacks/)' % path)
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    if h.hexdigest() != PSDM_SHA:
        raise SystemExit('SHA-256 differs: %s' % path)


def extract():
    """The Equinor section along the line -> OUT."""
    check()
    raw, il, xl, ns, dz, fmt = read_stack()
    print('traces %d, samples %d, dz %.2f, format %d, inlines %d-%d, crosslines %d-%d'
          % (len(il), ns, dz, fmt, il.min(), il.max(), xl.min(), xl.max()))
    x = np.arange(0, (volve.NX - 1) * volve.DX + 1e-6, DX_OUT)
    xl_vel = volve.XL0 + x / volve.XL_STEP
    r = np.load(volve.LINE)
    il_mid = float(np.median(0.5 * (r['s_il'] + r['g_il'])))
    print('midpoint inline (2008 grid) %.2f' % il_mid)
    p = to_utm(np.full_like(xl_vel, il_mid), xl_vel, VEL_CORNERS)
    ilp, xlp = to_grid(p, STACK_CORNERS)
    print('line in the stack grid: inline %.2f-%.2f, crossline %.1f-%.1f' % (ilp.min(), ilp.max(), xlp.min(), xlp.max()))
    lines = np.arange(int(np.floor(ilp.min())), int(np.ceil(ilp.max())) + 1)
    cube = {}
    for L in lines:
        k = np.where(il == L)[0]
        k = k[np.argsort(xl[k])]
        tr = raw[k, 240:].copy().view('>u4')
        data = volve.ibm2ieee(tr) if fmt == 1 else tr.view('>f4').astype(np.float64)
        cube[L] = (xl[k], data)
    sec = np.full((ns, len(x)), np.nan)
    for j in range(len(x)):
        i0 = int(np.floor(ilp[j]))
        wi = ilp[j] - i0
        acc = np.zeros(ns)
        wsum = 0.0
        for L, w in ((i0, 1 - wi), (i0 + 1, wi)):
            if L not in cube or w == 0:
                continue
            xls, d = cube[L]
            c = np.searchsorted(xls, xlp[j]) - 1
            if c < 0 or c + 1 >= len(xls) or xls[c + 1] - xls[c] != 1:
                continue
            wx = xlp[j] - xls[c]
            acc += w * ((1 - wx) * d[c] + wx * d[c + 1])
            wsum += w
        if wsum > 0.99:
            sec[:, j] = acc / wsum
    z = np.arange(ns) * dz
    np.savez(OUT, section=sec.astype(np.float32), x=x, z=z, inline=ilp, crossline=xlp)
    print('saved', OUT, 'live columns', np.isfinite(sec[0]).sum(), 'of', len(x), 'x %.2f-%.2f km'
          % (x[np.isfinite(sec[0])].min() / 1e3, x[np.isfinite(sec[0])].max() / 1e3))


def similarity(rtm, illum, out, names=None):
    """Similarity to the Equinor section (see the docstring) of the images of the models in rtm (stack_lap.npy),
    compensated by the illuminations in illum (illum.npy, illum_rec.npy) -> out (json)."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.signal import butter, sosfiltfilt
    from utils.volve_rtm_illum import compensate
    d = np.load(OUT)
    xp, zp = d['x'] / 1e3, d['z'] / 1e3
    dz = (zp[1] - zp[0]) * 1e3
    cols = (xp >= SIM_X[0]) & (xp <= SIM_X[1])
    xs = xp[cols]
    sos = butter(4, [1.0 / SIM_BAND[1], 1.0 / SIM_BAND[0]], 'bandpass', fs=1.0 / dz, output='sos')
    band = lambda img: sosfiltfilt(sos, np.nan_to_num(img), axis=0)
    ps = band(d['section'].astype(float))[:, cols]
    lag = int(round(SIM_LAG / dz))
    names = names or sorted(n for n in os.listdir(rtm) if os.path.exists(os.path.join(rtm, n, 'stack_lap.npy')))
    res = {}
    for name in names:
        img = np.load(os.path.join(rtm, name, 'stack_lap.npy')).astype(float)
        H = (np.load(os.path.join(illum, name, 'illum.npy')).astype(float)
             * np.load(os.path.join(illum, name, 'illum_rec.npy')).astype(float))
        img = compensate(img, H)
        z = np.arange(img.shape[0]) * DX_OUT / 1e3
        x = np.arange(img.shape[1]) * DX_OUT / 1e3
        f = RegularGridInterpolator((z, x), img, bounds_error=False, fill_value=0.0)
        Z, X = np.meshgrid(zp, xp, indexing='ij')
        im = band(f(np.stack([Z.ravel(), X.ravel()], 1)).reshape(Z.shape))[:, cols]
        res[name] = {}
        for label, za, zb in SIM_RANGES:
            cs, ls = [], []
            for x0 in np.arange(SIM_X[0], SIM_X[1] - SIM_WINDOW[0] + 1e-6, SIM_STEP[0]):
                jj = (xs >= x0) & (xs < x0 + SIM_WINDOW[0])
                for z0 in np.arange(za, zb - SIM_WINDOW[1] + 1e-6, SIM_STEP[1]):
                    ii = np.where((zp >= z0) & (zp < z0 + SIM_WINDOW[1]))[0]
                    a = ps[ii][:, jj]
                    best, best_lag = -1.0, 0
                    for L in range(-lag, lag + 1, 2):
                        b = im[ii + L][:, jj]
                        c = np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-30)
                        if c > best:
                            best, best_lag = c, L
                    cs.append(best)
                    ls.append(abs(best_lag) * dz)
            res[name][label] = {'similarity': float(np.mean(cs)), 'shift_m': float(np.mean(ls))}
        print('%-24s' % name + ''.join('%8.3f' % res[name][r[0]]['similarity'] for r in SIM_RANGES), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({'ranges': [r[0] for r in SIM_RANGES], 'models': res,
               'settings': {'band_m': SIM_BAND, 'x_km': SIM_X, 'window_km': SIM_WINDOW, 'step_km': SIM_STEP,
                            'max_shift_m': SIM_LAG}}, open(out, 'w'), indent=1)
    print('wrote', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', nargs='?', default='extract', choices=('extract', 'similarity'))
    p.add_argument('--rtm', default=os.path.join(volve.RESULTS, 'volve', 'rtm', 'stack'))
    p.add_argument('--illum', default=os.path.join(volve.RESULTS, 'volve', 'rtm', 'illum'))
    p.add_argument('--out', default=os.path.join(volve.RESULTS, 'volve', 'rtm', 'psdm_similarity.json'))
    p.add_argument('--names', nargs='*', default=None)
    a = p.parse_args()
    if a.step == 'extract':
        extract()
    else:
        similarity(a.rtm, a.illum, a.out, a.names)


if __name__ == '__main__':
    main()

"""Kirchhoff depth migration of the Volve line in the starting, reference and inverted models, and similarity of the
images to that of the reference, the horizontal velocity of 2008. No GPU is needed.

    python -m utils.volve_migration records       # up-going records of the 482 shots -> data/volve/prepared/up.npz
    python -m utils.volve_migration images        # the 17 images of the article -> results/volve/images/
    python -m utils.volve_migration images --only proposed_lr2 --smoothing 300
    python -m utils.volve_migration similarity    # -> results/volve/image_similarity.json

The sequence is that of the depth migration of Equinor (header of its stack) as far as a two-dimensional isotropic
migration allows. Records (Upgoing): removal of the recording delay, editing of the traces, PZ sum, conversion to a
zero-phase wavelet, attenuation of the slow waves of the shallow water and predictive deconvolution. Images (image_of):
migration in the smoothed model with utils.kirchhoff to common-offset gathers, residual moveout, parabolic Radon
demultiple, mute of the opening angles and stack.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import scipy.fft as sf
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import solve_toeplitz
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from utils import field, kirchhoff, volve

RECORDS = os.path.join(volve.DATA, 'prepared', 'up.npz')
IMAGES_DIR = os.path.join(volve.RESULTS, 'volve', 'images')
WORKERS = kirchhoff.THREADS
SMOOTHING = 300                                 # m, full width at half maximum of the smoothing of the models
H = 6.25                                        # m, grid of the traveltimes
GRID = (2900., 12.5, 653, 5., 801)              # image points: x 2.9-11.05 km every 12.5 m, z 0-4 km every 5 m
NOFF, DOFF, TMAX = 50, 100., 5.0                # classes of offset and their width (m), length of the records (s)
SLOWNESS_SMOOTHING = 40.                        # m, standard deviation of the smoothing for the eikonal equation
ANGLES = (3., 41.)                              # degrees, half-opening angles stacked
DEEP, DEEP_OFFSET = 2300., 2600.                # m, largest offset below DEEP (critical reflection of the fast layer)


def ramp(q):
    return np.clip(q, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- up-going records

class Upgoing:
    """Hydrophone P and vertical geophone Z of the line, [240 stations, 482 shots, nt], and the steps that turn them
    into the up-going pressure U with a zero-phase wavelet, in the order of run()."""

    def __init__(self):
        r = np.load(volve.LINE)
        raw, trid, self.dt = r['data'], r['trid'], float(r['dt'])
        self.nt = raw.shape[1]
        x_s, x_r = volve.x_of_xl(r['s_xl']), volve.x_of_xl(r['g_xl'])
        stations, si = np.unique(r['gpt'], return_inverse=True)
        shots, hi = np.unique(r['ffid'], return_inverse=True)
        xs = np.array([x_s[hi == k].mean() for k in range(len(shots))])
        order = np.argsort(xs)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        hi, self.xs = rank[hi], xs[order]
        self.xr = np.array([x_r[si == k].mean() for k in range(len(stations))])
        self.zr = np.array([r['g_wdep'][si == k].mean() for k in range(len(stations))])
        self.P, self.Z = (np.zeros((len(stations), len(shots), self.nt), np.float32) for _ in range(2))
        live = np.zeros((2,) + self.P.shape[:2], bool)
        for c, (code, A) in enumerate(((volve.HYDROPHONE, self.P), (volve.GEOPHONE, self.Z))):
            k = np.where(trid == code)[0]
            A[si[k], hi[k]] = raw[k]
            live[c, si[k], hi[k]] = True
        self.offset = self.xs[None] - self.xr[:, None]
        self.aoff = np.abs(self.offset)
        self.t = np.arange(self.nt) * self.dt
        self.nf = sf.next_fast_len(2 * self.nt)
        self.f = np.fft.rfftfreq(self.nf, self.dt)
        path = np.sqrt(self.aoff ** 2 + (self.zr[:, None] - volve.SOURCE_DEPTH) ** 2)
        self.t_direct = (path / volve.WATER_VELOCITY).astype(np.float32)
        # recording delay, band of 3-82 Hz; traces far from the level of their neighbours left out
        f = self.f
        band = np.sqrt(1 / (1 + (3.0 / np.maximum(f, 1e-6)) ** 8)) / np.sqrt(1 + (f / 82.) ** 24)
        for c, name in enumerate('PZ'):
            A = self.filtered(getattr(self, name), band * np.exp(2j * np.pi * f * volve.DELAY))
            setattr(self, name, A)
            e = np.sqrt((A ** 2).mean(-1))
            m = median_filter(e, size=(1, 15), mode='nearest')
            live[c] &= (e > m / 4) & (e < 4 * m) & (e > 0)
        self.ok = live.all(0)
        self.P[~self.ok], self.Z[~self.ok] = 0, 0

    def rfft(self, a):
        return sf.rfft(a, self.nf, axis=-1, workers=WORKERS)

    def irfft(self, a):
        return sf.irfft(a, self.nf, axis=-1, workers=WORKERS)[..., :self.nt]

    def filtered(self, A, response):
        """A [stations, shots, nt] times a response [frequencies]."""
        out = np.empty_like(A)
        for a in range(0, len(A), 40):
            out[a:a + 40] = self.irfft(self.rfft(A[a:a + 40]) * response.astype(np.complex64))
        return out

    def pz_sum(self):
        """U = (P - k F Z) / 2. The filter F matches Z to P: its modulus is the ratio of their energies in the
        reflections, its phase that of the direct wave, a down-going wave in both; k is a factor per station."""
        t, near = self.t, self.ok & (self.aoff < 1200)
        i, j = (q[::3] for q in np.where(near))
        td = self.t_direct[i, j][:, None]
        self.near = i, j, ramp((t[None] - td - 0.15) / 0.05) * (t < 4)
        direct = ((t[None] > td - 0.03) & (t[None] < td + 0.08)).astype(np.float32)
        PR, ZR, PD, ZD = (self.rfft(a[i, j] * w) for a, w in ((self.P, self.near[2]), (self.Z, self.near[2]),
                                                              (self.P, direct), (self.Z, direct)))
        smooth = lambda q, hz: gaussian_filter1d(q, hz / self.f[1], mode='nearest')
        modulus = np.sqrt(smooth((np.abs(PR) ** 2).sum(0), 2.) / smooth((np.abs(ZR) ** 2).sum(0), 2.))
        cross = (PD * np.conj(ZD)).sum(0)
        phase = np.unwrap(np.angle(smooth(cross.real, 1.5) + 1j * smooth(cross.imag, 1.5)))
        self.Z = self.filtered(self.Z, modulus * np.exp(1j * phase))
        k = np.ones(len(self.xr))
        for s in range(len(k)):
            q = self.ok[s] & (self.aoff[s] < 1500)
            if q.sum() > 10:
                w = ramp((t[None] - self.t_direct[s, q][:, None] - 0.15) / 0.05) * (t < 4)
                k[s] = np.sqrt(((self.P[s, q] * w) ** 2).sum() / ((self.Z[s, q] * w) ** 2).sum())
        self.Z *= k[:, None, None].astype(np.float32)
        self.U = 0.5 * (self.P - self.Z)
        del self.P, self.Z

    def zero_phase(self):
        """Minimum-phase wavelet of the mean spectrum of the reflections (first 0.12 s of the cepstrum, before the
        reverberation) to a zero-phase wavelet of 5-70 Hz."""
        f, nf = self.f, self.nf
        i, j, w = self.near
        x = self.U[i, j] * w * ramp((self.t[None] - 0.6) / 0.1)
        S = np.sqrt((np.abs(self.rfft(x)) ** 2).mean(0))
        c = np.fft.irfft(np.log(S + 1e-3 * S.max()), nf)
        q = np.arange(nf) * self.dt
        log_s = np.fft.rfft(c * np.clip((0.12 - np.minimum(q, nf * self.dt - q)) / 0.04, 0, 1), nf).real
        fold = np.zeros(nf)
        fold[0], fold[1:(nf + 1) // 2] = 1, 2
        wavelet = np.exp(np.fft.rfft(np.fft.irfft(log_s, nf) * fold, nf))
        target = np.sin(np.pi / 2 * np.clip((f - 3) / 4, 0, 1) * np.clip((80 - f) / 20, 0, 1)) ** 2
        energy = np.abs(wavelet) ** 2
        self.U = self.filtered(self.U, target * np.conj(wavelet) / (energy + (0.03 * np.abs(wavelet).max()) ** 2))

    def subtract_slow_waves(self):
        """After a linear moveout at the water velocity, the slow waves of the shallow water are nearly flat along the
        shots: the part of each side of a station with slopes below 7e-5 s/m, under 45 Hz, is subtracted around the
        direct wave, which is then muted."""
        t, f, ns = self.t, self.f, len(self.xs)
        nx = 32 + ns
        kx = np.abs(np.fft.fftfreq(nx, 25.))[:, None]
        cut = (7e-5 * f + 4e-4)[None]
        keep = np.clip((1.5 * cut - kx) / (0.5 * cut), 0, 1) * np.clip((45 - f) / 5, 0, 1)
        for s in range(len(self.xr)):
            a, td = self.aoff[s][:, None], self.t_direct[s][:, None]
            G = self.rfft(self.U[s])
            shift = np.exp(2j * np.pi * f[None] * a / volve.WATER_VELOCITY).astype(np.complex64)
            for side in (-1, 1):
                m = (np.sign(self.offset[s]) == side) & self.ok[s]
                if m.sum() < 20:
                    continue
                L = np.zeros((nx, len(f)), np.complex64)
                L[:ns][m] = (G * shift)[m]
                K = sf.fft(L, axis=0, workers=WORKERS)
                K *= keep
                N = self.irfft(sf.ifft(K, axis=0, workers=WORKERS)[:ns] * np.conj(shift))
                end = td + 0.35 + 0.12 * a / 1000
                w = ramp((t[None] - td + 0.15) / 0.05) * ramp((end - t[None]) / 0.2) * ramp((a - 150) / 150)
                self.U[s][m] -= (N * w)[m]
            self.U[s] *= ramp((t[None] - td - 0.06) / 0.05)

    def deconvolve(self):
        """Predictive deconvolution, gap 32 ms, length 240 ms, in three gates of time, with autocorrelations averaged
        over five shots and offset bins of 200 m."""
        t, dt, ns = self.t, self.dt, len(self.xs)
        gap, n, nb = int(.032 / dt), int(.24 / dt), 25
        gates = ((0.3, 1.5), (1.2, 2.6), (2.2, 4.4))
        ib = np.minimum((self.aoff / 200).astype(int), nb - 1)
        A, count = np.zeros((3, ns, nb, gap + n)), np.zeros((ns, nb))
        for h in range(ns):
            g = np.where(self.ok[:, h] & (self.aoff[:, h] < 5000))[0]
            for q, (a, b) in enumerate(gates):
                x = self.U[g, h] * (ramp((t - a) / 0.1) * ramp((b - t) / 0.1))
                ac = sf.irfft(np.abs(self.rfft(x)) ** 2, self.nf, axis=-1, workers=WORKERS)[:, :gap + n]
                np.add.at(A[q, h], ib[g, h], ac / (ac[:, :1] + 1e-20))
            np.add.at(count[h], ib[g, h], 1)
        count = uniform_filter1d(count, 5, axis=0, mode='nearest')
        A = uniform_filter1d(A, 5, axis=1, mode='nearest') / (count[None, ..., None] + 1e-9)
        op = np.zeros((3, ns, nb, gap + n))
        op[..., 0] = 1
        for q, h, b in np.ndindex(3, ns, nb):
            a = A[q, h, b]
            if a[0] >= 0.5:                                        # bins without traces keep the identity
                c = a[:n].copy()
                c[0] *= 1.01
                op[q, h, b, gap:gap + n] = -solve_toeplitz(c, a[gap:gap + n])
        O = self.rfft(op.astype(np.float32))
        gate = np.array([np.interp(t, (0.9, 1.9, 3.3), e) for e in np.eye(3)], np.float32)
        for h in range(ns):
            X = self.rfft(self.U[:, h])
            self.U[:, h] = sum(self.irfft(X * O[q, h][ib[:, h]]) * gate[q] for q in range(3))

    def run(self):
        t0 = time.time()
        for step in (self.pz_sum, self.zero_phase, self.subtract_slow_waves, self.deconvolve):
            step()
            print('%-20s %.0f s' % (step.__name__, time.time() - t0), flush=True)
        e = np.sqrt((self.U ** 2).mean(-1))
        self.ok &= e < 5 * np.median(e[self.ok])
        self.U[~self.ok] = 0
        np.savez(RECORDS, d=self.U, ok=self.ok, xs=self.xs, xr=self.xr, zr=self.zr, dt=self.dt)
        print('wrote %s: %d of %d traces' % (RECORDS, self.ok.sum(), self.ok.size))


# ----------------------------------------------------------------------------- migration

def smoothed(v, width):
    """Model [nz, nx] with the slowness smoothed by a Gaussian of full width at half maximum `width` (m), the water
    kept."""
    rows = np.load(volve.PREPARED['inverted'])['water_rows']
    u = 1 / v.astype(float)
    for j in range(u.shape[1]):
        u[:rows[j], j] = u[rows[j], j]
    m = 1 / gaussian_filter(u, width / 2.3548 / volve.DX, mode='nearest')
    m[np.arange(volve.NZ)[:, None] < rows[None]] = volve.WATER_VELOCITY
    return m.astype(np.float32)


def eikonal_model(v):
    """Model on the grid of the traveltimes, with the slowness smoothed below the seabed, which keeps the vertical
    times."""
    z, x = np.arange(volve.NZ) * volve.DX, np.arange(volve.NX) * volve.DX
    Z, X = np.meshgrid(np.clip(np.arange(0, 4200 + 1, H), 0, z[-1]), np.arange(0, x[-1] + 1, H), indexing='ij')
    g = RegularGridInterpolator((z, x), v.astype(float))(np.stack([Z.ravel(), X.ravel()], 1)).reshape(Z.shape)
    water = g < 1520
    water &= np.cumsum(~water, 0) == 0
    s = 1 / g
    fill = np.where(water, s[np.argmax(~water, 0), np.arange(X.shape[1])][None], s)
    return 1 / np.where(water, s, gaussian_filter(fill, SLOWNESS_SMOOTHING / H, mode='nearest'))


def read_records():
    """Up-going records resampled to 2 ms and low-passed for the anti-aliasing, and the geometry of the traces."""
    d = np.load(RECORDS)
    irec, isrc = np.where(d['ok'])
    u, dt = d['d'][d['ok']], float(d['dt']) / 2
    n = u.shape[1]
    fine = np.zeros((len(u), int(TMAX / dt)), np.float32)
    for a in range(0, len(u), 8000):
        X = np.fft.rfft(u[a:a + 8000], 2 * n, axis=1)
        fine[a:a + 8000] = 2 * np.fft.irfft(np.pad(X, ((0, 0), (0, n))), 4 * n, axis=1)[:, :fine.shape[1]]
    return dict(data=kirchhoff.low_passed(fine, dt), dt=dt, isrc=isrc, irec=irec, xsrc=d['xs'], xrec=d['xr'],
                zsrc=np.full(len(d['xs']), volve.SOURCE_DEPTH), zrec=d['zr'])


def shift(g, s, dz):
    """Gathers [no, nx, nz] read at z + s [no, nx, nz] (m), linear in a copy sampled four times finer."""
    nz = g.shape[-1]
    X = np.fft.rfft(g, axis=-1)
    fine = 4 * np.fft.irfft(np.pad(X, ((0, 0), (0, 0), (0, 4 * nz // 2 + 1 - X.shape[-1]))), 4 * nz, axis=-1)
    p = np.clip((np.arange(nz)[None, None] + s / dz) * 4, 0, 4 * nz - 5)
    i = p.astype(int)
    f = p - i
    return ((1 - f) * np.take_along_axis(fine, i, -1) + f * np.take_along_axis(fine, i + 1, -1)).astype(np.float32)


def residual_moveout(g, w, off, dz, cmin=-120., cmax=480., nc=61):
    """Residual moveout s = c u(h, z) (m) of the gathers, u = h^2 / (h^2 + 4 z^2) over its value at a half-opening
    angle of 41 degrees: c of the largest semblance in windows of 450 m by 105 m, smoothed."""
    no, nx, nz = g.shape
    z = np.arange(nz) * dz
    u = off[:, None] ** 2 / (off[:, None] ** 2 + 4 * np.maximum(z, 50)[None] ** 2) / 0.43
    ix = np.arange(0, nx, 4)
    window = lambda q: uniform_filter1d(uniform_filter1d(q, 21, axis=-1), 9, axis=0)
    cs = np.linspace(cmin, cmax, nc)
    semblance = np.zeros((nc, len(ix), nz), np.float32)
    for k, c in enumerate(cs):
        a = shift(g[:, ix], np.repeat((c * u)[:, None], len(ix), 1), dz) * w[:, ix]
        d = window((a ** 2).sum(0) * np.maximum((w[:, ix] > .1).sum(0), 1))
        semblance[k] = window(a.sum(0) ** 2) / (d + 1e-12 * d.max())
    best = median_filter(cs[semblance.argmax(0)], (9, 41), mode='nearest')
    q = np.clip(semblance.max(0) - 0.05, 0, None) ** 2
    num, den = (gaussian_filter(v, (6., 30.), mode='nearest') for v in (best * q, q))
    c = num / (den + 1e-12)
    return np.stack([np.interp(np.arange(nx), ix, c[:, j]) for j in range(nz)], 1)[None] * u[:, None]


def multiples(g, w, off, dz, cut=160., qmin=-300., qmax=1000., nq=131, eps=0.5):
    """Events of the gathers whose moveout exceeds `cut` (m at the largest offset), from a parabolic Radon transform
    g(h) = sum_q m(q) exp(-i k q (h / hmax)^2) fitted by least squares for each vertical wavenumber k."""
    no, nx, nz = g.shape
    qs = np.linspace(qmin, qmax, nq)
    nf = 2 * nz
    G = sf.rfft(g * (w > 0.05), nf, axis=-1, workers=WORKERS).transpose(2, 0, 1)            # [nk, no, nx]
    k = 2 * np.pi * np.fft.rfftfreq(nf, dz)
    keep = np.clip((qs - cut) / 15. + .5, 0, 1)
    M = np.zeros_like(G)
    for i in np.where((k > 2 * np.pi / 500) & (k < 2 * np.pi / 25.))[0]:
        A = np.exp(-1j * k[i] * np.outer((off / off[-1]) ** 2, qs))
        m = A.conj().T @ np.linalg.solve(A @ A.conj().T + eps * no * np.eye(no) * nq / no, G[i])
        M[i] = A @ (m * keep[:, None])
    return sf.irfft(M.transpose(1, 2, 0), nf, axis=-1, workers=WORKERS)[..., :nz].astype(np.float32)


def stack(g, fold, angle, z, dz):
    """Image [nx, nz] from the common-offset gathers [no, nx, nz], their fold and their mean half-opening angle."""
    off = (np.arange(len(g)) + .5) * DOFF
    fr = np.stack([gaussian_filter(f, (4, 4)) for f in fold])
    g = g / (fr + 0.05 * fr.max(-1, keepdims=True).max(1, keepdims=True) + 1e-12)      # coverage of each class
    coverage = fr / (np.nanmedian(np.where(fr > 0, fr, np.nan), axis=1, keepdims=True) + 1e-12)
    taper = np.clip((angle - ANGLES[0]) / 2 + .5, 0, 1) * np.clip((ANGLES[1] - angle) / 4 + .5, 0, 1)
    w = (taper * np.nan_to_num(np.clip((coverage - .15) / .3, 0, 1))).astype(np.float32)
    w *= np.clip((np.where(z > DEEP, DEEP_OFFSET, 1e9)[None, None] - off[:, None, None]) / 200 + .5, 0, 1)
    gain = np.sqrt(gaussian_filter1d((g ** 2 * w).sum((0, 1)) / (w.sum((0, 1)) + 1e-9), 60)) + 1e-30    # one per depth
    g = (g / gain).astype(np.float32)
    g = shift(g, residual_moveout(g, w, off, dz), dz)
    g = g - multiples(g, w, off, dz)
    return ((g * w).sum(0) / np.maximum(w.sum(0), 1.0)).astype(np.float32)


def image_of(v, records):
    """Image [nx, nz] of the line migrated in a model v on the grid of the inversion, and the velocity at its
    points."""
    x0, dx, nx, dz, nz = GRID
    z = np.arange(nz) * dz
    m = eikonal_model(v)
    im, fold, angle = kirchhoff.migrate(v=m, h=H, grid=GRID, noff=NOFF, doff=DOFF, **records)
    m = np.float32(m[::2, ::2])
    columns = ((x0 + np.arange(nx) * dx) / 12.5).astype(int)
    velocity = np.stack([np.interp(z, np.arange(len(m)) * 12.5, m[:, j]) for j in columns]).astype(np.float32)
    return stack(im, fold, angle, z, dz), velocity


def image_path(name, smoothing=SMOOTHING):
    return os.path.join(IMAGES_DIR, '%s_s%g.npz' % (name, smoothing))


def article_images():
    """(model, smoothing in m) of the images of the article: every model smoothed over 300 m, and the reference and
    seed 0 of the inverted models also over 150 and 600 m."""
    seed0 = ['reference'] + [field.run_name(m) for m in field.METHODS]
    return ([(n, SMOOTHING) for n in ['reference', 'start'] + field.selected_runs()] +
            [(n, w) for w in (150, 600) for n in seed0])


def images(wanted):
    """Migrate the line in the models of `wanted`, (name, smoothing in m); the images already made are skipped."""
    wanted = [q for q in wanted if not os.path.exists(image_path(*q))]
    if not wanted:
        return
    os.makedirs(IMAGES_DIR, exist_ok=True)
    x0, dx, nx, dz, nz = GRID
    records = read_records()
    for name, width in wanted:
        t0 = time.time()
        path = name if name in ('reference', 'start') else os.path.join(field.RESULTS, 'field', name, 'model_final.npy')
        im, v = image_of(smoothed(volve.load_model(path), width), records)
        np.savez(image_path(name, width), image=im, velocity=v, x=x0 + np.arange(nx) * dx, z=np.arange(nz) * dz)
        print('%s, smoothed over %g m: %.0f s' % (name, width, time.time() - t0), flush=True)


# ----------------------------------------------------------------------------- similarity

ZC, XC = np.arange(901) * 5., np.arange(1121) * 12.5             # m, grid of the comparisons, that of the Equinor stack
RANGES = ((0.4, 1.0), (1.0, 1.7), (1.7, 2.4), (2.4, 3.3))        # km, ranges of depth
X0, X1 = field.X_RANGE
WAVELENGTHS = (30., 300.)                                        # m
MAX_SHIFT = 60.                                                  # m
CHANCE_SHIFTS = (-600, -450, -300, 300, 450, 600)                # m


def at_vertical_depth(path):
    """Image of a file of images() on the grid (ZC, XC): to vertical time in its model and from vertical time to depth
    in the vertical velocity of 2008, the depth of the Equinor image."""
    f, m = np.load(path), np.load(os.path.join(volve.MODELS_DIR, 'model2008.npz'))
    img, v, x, z = (f[k].astype(float) for k in ('image', 'velocity', 'x', 'z'))
    out = np.zeros((len(ZC), len(XC)))
    for j, q in enumerate(XC):
        if x[0] <= q <= x[-1]:
            i = int(round((q - x[0]) / (x[1] - x[0])))
            t = np.concatenate([[0], np.cumsum(4 * (z[1] - z[0]) / (v[i, 1:] + v[i, :-1]))])
            w = np.interp(ZC, m['z'], m['v0'][:, j])
            t2008 = np.concatenate([[0], np.cumsum(4 * (ZC[1] - ZC[0]) / (w[1:] + w[:-1]))])
            out[:, j] = np.interp(np.interp(t2008, t, z), z, img[i])
    return out


def at_own_depth(path):
    """Image of a file of images() on the grid (ZC, XC), at the depth of its migration."""
    f = np.load(path)
    x, img = f['x'], f['image'].astype(float)
    column = lambda q: np.interp(ZC, f['z'], img[int(round((q - x[0]) / (x[1] - x[0])))])
    return np.stack([column(q) if x[0] <= q <= x[-1] else 0 * ZC for q in XC], 1)


def similarity(image, reference, roll=0.):
    """Similarity in each range of depth of RANGES: in windows of 1 km by 0.4 km, every 0.5 km by 0.1 km between X0 and
    X1, largest normalized correlation over depth shifts of up to MAX_SHIFT, of the images band-passed to WAVELENGTHS in
    depth; mean over the windows. roll (m): shift the image in depth beforehand, for the chance level."""
    dz = ZC[1] - ZC[0]
    sos = butter(4, [1 / WAVELENGTHS[1], 1 / WAVELENGTHS[0]], 'bandpass', fs=1 / dz, output='sos')
    line = (XC >= X0) & (XC <= X1)
    r, e = (sosfiltfilt(sos, np.nan_to_num(q.astype(float)), axis=0)[:, line] for q in (reference, image))
    e, xc, n = np.roll(e, int(roll / dz), 0), XC[line], int(MAX_SHIFT / dz)
    out = []
    for a, b in RANGES:
        c = []
        for x0 in np.arange(X0, X1 - 999, 500.):
            J = (xc >= x0) & (xc < x0 + 1000)
            for z0 in np.arange(a * 1e3, b * 1e3 - 399, 100.):
                I = np.where((ZC >= z0) & (ZC < z0 + 400))[0]
                p, q = r[I][:, J], [e[I + k][:, J] for k in range(-n, n + 1)]
                c.append(max(np.sum(p * s) / np.sqrt(np.sum(p * p) * np.sum(s ** 2) + 1e-30) for s in q))
        out.append(float(np.mean(c)))
    return out


def similarities(item):
    """Similarities of one image to that of the reference with the same smoothing, at the depth of the vertical velocity
    of 2008 and at the depth of each migration, its chance level, and the similarity to the Equinor image (None without
    its file)."""
    name, width = item
    paths = image_path(name, width), image_path('reference', width)
    e, r = (at_vertical_depth(p) for p in paths)
    equinor = os.path.join(volve.MODELS_DIR, 'equinor.npz')
    return {'reference': similarity(e, r), 'own_depth': similarity(*(at_own_depth(p) for p in paths)),
            'chance': np.mean([similarity(e, r, s) for s in CHANCE_SHIFTS], 0).tolist(),
            'equinor': similarity(e, np.load(equinor)['image']) if os.path.exists(equinor) else None}


def compare_images():
    """Similarities of every image of the article -> results/volve/image_similarity.json, {model: {smoothing: ...}}."""
    exists = lambda name, width: os.path.exists(image_path(name, width))
    done = [q for q in article_images() if exists(*q) and exists('reference', q[1])]
    with Pool(min(WORKERS, 12)) as pool:
        values = pool.map(similarities, done, chunksize=1)
    out = {}
    for (name, width), v in zip(done, values):
        out.setdefault(name, {})['%g' % width] = v
        print('%-20s smoothed over %3g m: %.2f to the reference' % (name, width, np.mean(v['reference'])))
    json.dump(out, open(os.path.join(volve.RESULTS, 'volve', 'image_similarity.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['records', 'images', 'similarity'])
    p.add_argument('--only', nargs='+', help="models of 'images': reference, start or runs of the field records")
    p.add_argument('--smoothing', type=float, nargs='+', default=[SMOOTHING], help='with --only (m)')
    a = p.parse_args()
    if a.step == 'records':
        if not os.path.exists(RECORDS):
            Upgoing().run()
    elif a.step == 'images':
        images([(n, w) for n in a.only for w in a.smoothing] if a.only else article_images())
    else:
        compare_images()


if __name__ == '__main__':
    main()

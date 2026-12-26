"""Two-dimensional prestack Kirchhoff depth migration in an isotropic model (utils/kirchhoff.c), with the first-arrival
times of the factored eikonal equation, amplitude weights of point sources in a two-dimensional medium, anti-aliasing
and a taper of the dips. The C code is compiled with gcc (or $CC) at the first use; the number of threads is that of
the machine less two (or $KIRCHHOFF_THREADS).
"""
import ctypes as C
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE, LIBRARY = os.path.join(HERE, 'kirchhoff.c'), os.path.join(HERE, 'libkirchhoff.so')
THREADS = int(os.environ.get('KIRCHHOFF_THREADS') or max(1, (os.cpu_count() or 4) - 2))
BANK = (10., 14., 20., 28., 40., 56., 85.)      # Hz, low-pass filters of the anti-aliasing
_LIB = None


def library():
    """The compiled code, built when it is missing or older than its source."""
    global _LIB
    if _LIB is None:
        if not os.path.exists(LIBRARY) or os.path.getmtime(LIBRARY) < os.path.getmtime(SOURCE):
            subprocess.run([os.environ.get('CC', 'gcc'), '-O3', '-march=native', '-ffast-math', '-fopenmp', '-shared',
                            '-fPIC', SOURCE, '-o', LIBRARY, '-lm'], check=True)
        _LIB = C.CDLL(LIBRARY)
        f, d, i = (np.ctypeslib.ndpointer(t, flags='C') for t in (np.float32, np.float64, np.int32))
        i_, d_, l_ = C.c_int, C.c_double, C.c_long
        _LIB.tables.argtypes = [i_, i_, d_, f, i_, d, d, i_, i_, d_, d_, d_, f, f, i_, i_]
        _LIB.migrate.argtypes = [i_, l_, i_, d_, f, d, i, i, d, d, i_, i_, f, f, f, f, i_, i_, d_, d_, d_, i_, d_, d_,
                                 d_, d_, d_, d_, f, f, f, i_]
    return _LIB


def traveltimes(v, h, zs, xs, grid, niter=3):
    """Tables [n, nx, nz] of time and direction from the points (zs, xs) in v [nz, nx] (square cells of h m);
    grid = (x0, dx, nx, dz, nz), the image points."""
    x0, dx, nx, dz, nz = grid
    T, P = (np.zeros((len(xs), nx, nz), np.float32) for _ in range(2))
    library().tables(v.shape[0], v.shape[1], h, np.ascontiguousarray(1.0 / v, np.float32), len(xs),
                     np.array(zs, float), np.array(xs, float), nx, nz, x0, dx, dz, T, P, niter, THREADS)
    return T, P


def low_passed(d, dt, chunk=8000):
    """Low-passed copies [len(BANK), ntr, nt] of the half-derivative sqrt(-i omega) of d [ntr, nt], which cancels the
    phase of the sum along the operator."""
    out = np.zeros((len(BANK),) + d.shape, np.float32)
    nfft = 2 * d.shape[1]
    f = np.fft.rfftfreq(nfft, dt)
    w = np.sqrt(2 * np.pi * f) * np.exp(-1j * np.pi / 4)
    for a in range(0, len(d), chunk):
        X = np.fft.rfft(d[a:a + chunk], nfft, axis=1) * w
        for k, fc in enumerate(BANK):
            out[k, a:a + chunk] = np.fft.irfft(X / (1 + (f / fc) ** 12), nfft, axis=1)[:, :d.shape[1]]
    return out


def migrate(data, dt, isrc, irec, zsrc, xsrc, zrec, xrec, v, h, grid, noff=50, doff=100., spacing=25., dip=(18., 28.),
            amax=50., vsurf=1500.):
    """Common-offset images, fold and mean half-opening angle (degrees), each [noff, nx, nz].

    Args:
        data: low_passed copies of the records [len(BANK), ntr, nt], time from the shot, sampled at dt (s)
        isrc, irec: source and receiver of each trace, at the depths zsrc, zrec and the positions xsrc, xrec (m)
        v, h: velocity [nz, nx] (m/s) in square cells of h m
        grid: image points (x0, dx, nx, dz, nz)
        noff, doff: number and width (m) of the classes of offset
        spacing: distance between the traces (m), for the anti-aliasing
        dip: dips (degrees) where the taper starts and ends; amax: largest half-opening angle (degrees)
        vsurf: velocity at the surface (m/s), for the obliquity"""
    x0, dx, nx, dz, nz = grid
    Ts, Fs = traveltimes(v, h, zsrc, xsrc, grid)
    Tr, Fr = traveltimes(v, h, zrec, xrec, grid)
    im, fo, an = (np.zeros((noff, nx, nz), np.float32) for _ in range(3))
    library().migrate(data.shape[0], data.shape[1], data.shape[2], dt, data, np.array(BANK), np.array(isrc, np.int32),
                      np.array(irec, np.int32), np.array(xsrc, float), np.array(xrec, float), len(xsrc), len(xrec),
                      Ts, Fs, Tr, Fr, nx, nz, x0, dx, dz, noff, doff, spacing, dip[0], dip[1], amax, vsurf, im, fo, an,
                      THREADS)
    return im, fo, an

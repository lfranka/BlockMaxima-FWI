"""Volve ocean-bottom cable field data (Equinor, survey ST0202): a 2-D line along receiver cable 5049 with the 482
shots of source line 5051 (48 m crossline from the cable), and the inputs of its inversions and migrations.

The Volve data are not distributed with this repository. They are released by Equinor and the former Volve license
partners in the Volve Data Village under the Equinor Open Data Licence. Download the files of INPUTS into data/volve/
(see the README), then, at the root of the repository:

    python -m utils.volve all        # every step below, in order (skips the steps already done)
    python -m utils.volve check      # SHA-256 of the input files
    python -m utils.volve extract    # hydrophone and geophone of receiver line 5049 -> data/volve/line5049_sl5051.npz
    python -m utils.volve prepare    # inverted, validation and held-out shots -> data/volve/prepared/
    python -m utils.volve models     # model of 2008 along the line -> data/volve/models/
    python -m utils.volve start      # starting model (utils.volve_start) -> data/volve/models/start.npy

Preparation of the hydrophone records: the 48.07 ms delay of the recording filter is removed, the records are cut at
6.4 s, corrected from three to two dimensions (amplitude sqrt(t), filter (i omega)^(-1/2)) and high-passed at 1.5 Hz,
and the traces whose rms departs from the running median of their shot by more than a factor of four are flagged.

The inversion compares two windows of the records (Windows): the early arrivals, before the direct wave in the water,
and the reflections, after the direct, guided and Scholte waves of the 82-107 m water layer, which depend on the shear
properties of the seabed that acoustic modelling ignores, and before T_END, when the multiples start to dominate.
"""
import argparse
import functools
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# folder of the results (environment variable BMFWI_RESULTS, default results/ at the root of the repository)
RESULTS = os.path.abspath(os.environ.get('BMFWI_RESULTS') or os.path.join(ROOT, 'results'))
DATA = os.path.join(ROOT, 'data', 'volve')

# input files: name in data/volve/, folder in the Volve Data Village, SHA-256
RAW_FILE = 'ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161.00005051.sgy'
VP_FILE = 'ST0202R08_P_WAVE_PSDM_FIELD_DEPTH.MIG_VEL.VELOCITY.3D.JS-017527.segy'
EPS_FILE = 'ST0202R08_PSDM_EPSILON_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy'
DELTA_FILE = 'ST0202R08_PSDM_DELTA_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy'
CHECKSHOT_FILE = 'checkshot_15_9_19_SR.txt'
STACK_FILE = 'ST0202R08_PZ_PSDM_FULL_OFFSET_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy'
INPUTS = {
    RAW_FILE: ('Seismic/ST0202/Raw_data/ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161',
               '49cd3ac4e5c2f4759135ac3846ca796c3112d7eb9e79c44bb03f9952a0621b4b'),
    VP_FILE: ('Seismic/ST0202/Velocities/VTI_model_2008',
              'ddd07eae074b8f080c16a8600004e353bc1bb8ac16048ea3b81f31a0f45188d9'),
    EPS_FILE: ('Seismic/ST0202/Velocities/VTI_model_2008',
               '16b93ae7e358426099f188104357d3d6eb93f54d892f6d37d148c16df9dbbd81'),
    DELTA_FILE: ('Seismic/ST0202/Velocities/VTI_model_2008',
                 '38678ab01b3ac6cbb84fbde32306c24cc853bda6a3d3b489d0ee98005ff0989b'),
    CHECKSHOT_FILE: ('Seismic/VSP/Checkshots',
                     '8a8c698c28caa129ffc653ebe67837a5fbc5b8cf2a486cbcd92e5298546560b8'),
    STACK_FILE: ('Seismic/ST0202/Stacks',
                 'f31759d70429dfee87f4135de87ffa99023389dd3475c7940d9aafa833dff071'),
}
OPTIONAL = (STACK_FILE,)         # depth migration of Equinor: only the check of the reference image needs it
LINE = os.path.join(DATA, 'line5049_sl5051.npz')
PREPARED = {'inverted': os.path.join(DATA, 'prepared', 'volve_stride8.npz'),
            'heldout': os.path.join(DATA, 'prepared', 'volve_stride8_offset4.npz'),
            'validation': os.path.join(DATA, 'prepared', 'volve_stride8_offset2.npz'),
            # inverted shots with the records simulated in the model of 2008 (utils.volve_twins)
            'twin_iso': os.path.join(DATA, 'prepared', 'twin_iso.npz'),
            'twin_vti': os.path.join(DATA, 'prepared', 'twin_vti.npz')}
MODELS_DIR = os.path.join(DATA, 'models')

HYDROPHONE, GEOPHONE = 11, 12    # trace identification codes (vertical geophone)
NS = 1876                        # samples per raw trace (4 ms, 7.5 s)
DX = 25.0
NZ, NX = 160, 561
XL0 = 1680                       # crossline number at x = 0
XL_STEP = 12.5                   # m per crossline number
RL = 5049                        # receiver line (inline number of the cable)
WELL_XL = 2078.6                 # crossline of well 15/9-19 SR (ED50 position of the log header), 525 m off the line
WATER_VELOCITY = 1480.0          # m/s (2008 model; check-shot 1487 m/s over the water column)
DELAY = 0.04807                  # s, recording filter delay not applied in the raw data
T_MAX = 6.4                      # s
SOURCE_DEPTH = 6.0               # m
T_END = 3.2                      # s, end of the window of the reflections
WAVELET_BAND = (2.0, 12.0)       # Hz, broadband wavelet of the modelling
# survey grid (EBCDIC header of the raw data): positions of three corners and their inline and crossline numbers
GRID_P1, GRID_P2, GRID_P3 = (440625.68, 6474242.34), (428957.88, 6477151.45), (442161.89, 6480403.71)
GRID_IL, GRID_XL = (4962, 5216), (1760, 2722)
# the same for the cubes (inline, crossline, UTM x, UTM y): the model of 2008, numbered as the survey, and the stack
MODEL_CORNERS = ((4953, 1748, 440716.8, 6473987.7), (4953, 2732, 428782.2, 6476963.4),
                 (5225, 1748, 442361.9, 6480585.7))
STACK_CORNERS = ((9985, 1932, 438727.0, 6475514.4), (9985, 2536, 431401.3, 6477341.0),
                 (10369, 1932, 439888.3, 6480171.9))
DX_SECTION = 12.5                # m, sampling of the sections of the cubes along the line


def x_of_xl(xl):
    return (np.asarray(xl, dtype=np.float64) - XL0) * XL_STEP


WELL_X = float(x_of_xl(WELL_XL))


def ibm2ieee(u):
    u = u.astype(np.uint32)
    sign = np.where(u >> 31, -1.0, 1.0)
    return sign * ((u & 0x00ffffff) / 2.0 ** 24) * 16.0 ** (((u >> 24) & 0x7f).astype(np.int64) - 64)


# ----------------------------------------------------------------------------- input files

def check():
    """SHA-256 of the input files in data/volve/; raises if one is missing (the optional ones aside) or differs."""
    bad = []
    for name, (folder, sha) in INPUTS.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            where = '%s (Volve Data Village: %s/)' % (path, folder)
            if name in OPTIONAL:
                print('optional file not found: %s' % where)
            else:
                bad.append('missing: %s' % where)
            continue
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 24), b''):
                h.update(chunk)
        ok = h.hexdigest() == sha
        print('%-4s %s' % ('ok' if ok else 'BAD', name), flush=True)
        if not ok:
            bad.append('SHA-256 differs: %s' % path)
    if bad:
        raise SystemExit('\n'.join(bad))


def extract(rline=RL):
    """Hydrophone and vertical geophone traces of receiver line rline in the raw source-line file (SEG-Y, IBM float,
    4 ms, 7.5 s), with their geometry in survey coordinates (inline and crossline numbers), into LINE (1.7 GB)."""
    p1, p2, p3 = np.array(GRID_P1), np.array(GRID_P2), np.array(GRID_P3)
    m = np.column_stack([(p3 - p1) / (GRID_IL[1] - GRID_IL[0]), (p2 - p1) / (GRID_XL[1] - GRID_XL[0])])
    tl = 240 + 4 * NS
    mm = np.memmap(os.path.join(DATA, RAW_FILE), dtype=np.uint8, mode='r', offset=3600)
    n = mm.size // tl
    tr = mm[:n * tl].reshape(n, tl)
    h = np.asarray(tr[:, :240])
    i4 = lambda o: h[:, o - 1:o + 3].copy().view('>i4').ravel()
    i2 = lambda o: h[:, o - 1:o + 1].copy().view('>i2').ravel()
    keep = np.where((i4(197) == rline) & np.isin(i2(29), (HYDROPHONE, GEOPHONE)))[0]
    print('traces in the file %d, traces of receiver line %d: %d' % (n, rline, keep.size), flush=True)
    data = np.empty((len(keep), NS), np.float32)
    for a in range(0, len(keep), 10000):
        data[a:a + 10000] = ibm2ieee(np.asarray(tr[keep[a:a + 10000], 240:]).copy().view('>u4'))

    def coords(x, y):
        il, xl = np.linalg.solve(m, np.vstack([x, y]) - p1[:, None])
        return il + GRID_IL[0], xl + GRID_XL[0]

    s_il, s_xl = coords(i4(181)[keep] / 100.0, i4(185)[keep] / 100.0)
    g_il, g_xl = coords(i4(189)[keep] / 100.0, i4(193)[keep] / 100.0)
    # bytes 61-64: water depth at the source; bytes 65-68: water depth at the receiver group
    np.savez(LINE, data=data, ffid=i4(9)[keep], trid=i2(29)[keep], gpt=i4(201)[keep], s_il=s_il, s_xl=s_xl,
             g_il=g_il, g_xl=g_xl, s_wdep=i4(61)[keep], g_wdep=i4(65)[keep], dt=0.004)
    print('wrote %s: %d traces, %d shots' % (LINE, len(keep), len(np.unique(i4(9)[keep]))))


def read_checkshot():
    """Check-shot of well 15/9-19 SR (the sonic logs of the Volve wells start below 3.1 km): depth below sea level (m)
    and two-way time (s) of its 167 levels, 0-3064 m."""
    lines = open(os.path.join(DATA, CHECKSHOT_FILE)).read().splitlines()[1:]
    cs = np.array([[float(v) for v in ln.split()[1:5]] for ln in lines if ln.strip()])
    return np.abs(cs[:, 2]), cs[:, 3] / 1000.0


# ----------------------------------------------------------------------------- prepared records

def correct_3d_to_2d(d, dt):
    """d [nt, ...]: amplitude sqrt(t) and half-integration (i omega)^(-1/2), then a 1.5 Hz high-pass (zero phase)."""
    from scipy.signal import butter, sosfiltfilt
    nt = d.shape[0]
    nfft = 2 * nt
    w = 2 * np.pi * np.fft.rfftfreq(nfft, dt)
    filt = np.zeros_like(w, dtype=np.complex128)
    filt[1:] = w[1:] ** -0.5 * np.exp(-1j * np.pi / 4)
    shape = (-1,) + (1,) * (d.ndim - 1)
    D = np.fft.rfft(d.astype(np.float64), n=nfft, axis=0) * filt.reshape(shape)
    d2 = np.fft.irfft(D, n=nfft, axis=0)[:nt] * np.sqrt(np.arange(nt) * dt).reshape(shape)
    sos = butter(4, 1.5, 'highpass', fs=1 / dt, output='sos')
    return sosfiltfilt(sos, d2, axis=0)


def flag_traces(d, factor=4.0):
    """Valid traces [shots, nrec]: rms within a factor of the running median (11 receivers) of the shot."""
    from scipy.ndimage import median_filter
    rms = np.sqrt((d.astype(np.float64) ** 2).mean(0))            # [shots, nrec]
    med = median_filter(rms, size=(1, 11), mode='nearest')
    return (rms > med / factor) & (rms < med * factor) & (rms > 0)


def prepare(stride=8, offset=0):
    """Prepared data: every stride-th shot (in order along the line) from the offset-th. Writes
    data/volve/prepared/volve_stride<k>[_offset<j>].npz with
        d_obs [nt, shots, 240] float32, valid [shots, 240] bool, t_direct [shots, 240] (s, direct wave in the water),
        sx [shots], gx [shots, 240] (m), g_depth [shots, 240] (water depth at the receivers, m), ffid, dt,
        water_rows [561] (rows in the water per column), water_depth [561] (m), dx, water_velocity,
        well_x, cs_depth, cs_twt (check-shot of well 15/9-19 SR)"""
    z = np.load(LINE)
    hyd = z['trid'] == HYDROPHONE
    ffid, gpt = z['ffid'][hyd], z['gpt'][hyd]
    s_xl, g_xl, s_il, g_il = z['s_xl'][hyd], z['g_xl'][hyd], z['s_il'][hyd], z['g_il'][hyd]
    g_wd = z['g_wdep'][hyd].astype(np.float64)
    s_wd = z['s_wdep'][hyd].astype(np.float64)
    data = z['data'][hyd]
    dt = float(z['dt'])
    shots_all = np.unique(ffid)
    sxl_shot = np.array([s_xl[ffid == s].mean() for s in shots_all])
    shots_all = shots_all[np.argsort(sxl_shot)]
    shots = shots_all[offset::stride]
    nrec = 240
    n0, nt = int(round(DELAY / dt)), int(round(T_MAX / dt)) + 1
    d = np.zeros((nt, len(shots), nrec), np.float32)
    have = np.zeros((len(shots), nrec), bool)
    sx, gx = np.zeros(len(shots)), np.zeros((len(shots), nrec))
    g_depth, t_direct = np.zeros((len(shots), nrec)), np.zeros((len(shots), nrec))
    r_all = (np.arange(nrec) * 2 + 2001)
    for k, s in enumerate(shots):
        idx = np.where(ffid == s)[0]
        idx = idx[np.argsort(gpt[idx])]                     # np.interp below needs increasing station numbers
        r = (gpt[idx] - 2001) // 2
        d[:, k, r] = data[idx, n0:n0 + nt].T
        have[k, r] = True
        sx[k] = x_of_xl(s_xl[idx].mean())
        # receivers without a trace keep the position of their station
        gx[k] = x_of_xl(np.interp(r_all, gpt[idx], g_xl[idx]))
        g_depth[k] = np.interp(r_all, gpt[idx], g_wd[idx])
        dist_cross = (np.interp(r_all, gpt[idx], g_il[idx]) - s_il[idx].mean()) * 25.0
        path = np.sqrt((gx[k] - sx[k]) ** 2 + dist_cross ** 2 + (g_depth[k] - SOURCE_DEPTH) ** 2)
        t_direct[k] = path / WATER_VELOCITY
    d = correct_3d_to_2d(d, dt).astype(np.float32)
    valid = have & flag_traces(d)
    # one global scale: rms 1 over the early arrivals of the valid traces (keeps the gradient of L2 far above the
    # eps of Adam; the other misfits do not depend on it)
    early = (np.arange(nt)[:, None, None] * dt < t_direct[None] - 0.15) & valid[None]
    scale = 1.0 / np.sqrt(np.mean(d[early].astype(np.float64) ** 2))
    d *= np.float32(scale)

    # water layer: depths at the sources and receivers of every shot of the line, interpolated on the columns
    xs = np.concatenate([x_of_xl(sxl_shot), gx.ravel()])
    ws = np.concatenate([np.array([s_wd[ffid == s].mean() for s in np.unique(ffid)]), g_depth.ravel()])
    o = np.argsort(xs)
    wd = np.interp(np.arange(NX) * DX, xs[o], ws[o])
    water_rows = (np.floor(wd / DX) + 1).astype(int)        # rows whose centre (i dx) lies above the seabed
    cs_depth, cs_twt = read_checkshot()
    out = dict(d_obs=d, scale=scale, valid=valid, t_direct=t_direct, sx=sx, gx=gx, g_depth=g_depth, ffid=shots, dt=dt,
               water_rows=water_rows, water_depth=wd, dx=DX, water_velocity=WATER_VELOCITY, well_x=WELL_X,
               cs_depth=cs_depth, cs_twt=cs_twt)
    path = os.path.join(DATA, 'prepared', 'volve_stride%d%s.npz' % (stride, '_offset%d' % offset if offset else ''))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    print('wrote %s | shots %d, nt %d, dt %.3f s, valid traces %.1f%%, source x %.0f-%.0f m, water %.0f-%.0f m'
          % (path, len(shots), nt, dt, 100 * valid.mean(), sx.min(), sx.max(), wd.min(), wd.max()))
    return path


# ----------------------------------------------------------------------------- model of 2008 along the line

def _basis(corners):
    (i0, x0, e0, n0), (_, x1, e1, n1), (i2, _, e2, n2) = corners
    o = np.array([e0, n0])
    return o, (np.array([e2, n2]) - o) / (i2 - i0), (np.array([e1, n1]) - o) / (x1 - x0), i0, x0


def to_utm(il, xl, corners):
    """UTM positions [n, 2] of the points (il, xl) of a grid."""
    o, u_il, u_xl, i0, x0 = _basis(corners)
    return o + np.outer(il - i0, u_il) + np.outer(xl - x0, u_xl)


def to_grid(p, corners):
    """Inline and crossline numbers of the UTM positions p [n, 2] in a grid."""
    o, u_il, u_xl, i0, x0 = _basis(corners)
    a = np.linalg.solve(np.stack([u_il, u_xl], 1), (p - o).T)
    return a[0] + i0, a[1] + x0


def section(name, il, xl):
    """Vertical section of a SEG-Y cube of data/volve/ at the points (il, xl) of its grid, bilinear in inline and
    crossline: values [nz, n] (NaN outside the cube), depths (m), and the UTM positions of the points interpolated in
    the same way from the trace headers, to check the geometry."""
    f = np.memmap(os.path.join(DATA, name), dtype=np.uint8, mode='r')
    ns = int.from_bytes(bytes(f[3220:3222]), 'big')
    dz = int.from_bytes(bytes(f[3216:3218]), 'big') / 1000.0      # m (stored like a sample interval in microseconds)
    tl = 240 + 4 * ns
    raw = f[3600:3600 + (len(f) - 3600) // tl * tl].reshape(-1, tl)
    i4 = lambda byte: raw[:, byte - 1:byte + 3].copy().view('>i4').ravel()
    ils, xls, xy = i4(189), i4(193), np.stack([i4(181), i4(185)], 1) / 100.0
    i_min, x_min = ils.min(), xls.min()
    i_step, x_step = np.diff(np.unique(ils)).min(), np.diff(np.unique(xls)).min()
    trace = {(a, b): k for k, (a, b) in enumerate(zip(ils.tolist(), xls.tolist()))}
    out, pos = np.full((ns, len(xl)), np.nan), np.full((len(xl), 2), np.nan)
    for j in range(len(xl)):
        fi, fx = (il[j] - i_min) / i_step, (xl[j] - x_min) / x_step
        i0, x0 = int(np.floor(fi)), int(np.floor(fx))
        value, p, inside = 0.0, 0.0, True
        for a, wa in ((0, 1 - (fi - i0)), (1, fi - i0)):
            for b, wb in ((0, 1 - (fx - x0)), (1, fx - x0)):
                if wa * wb < 1e-9:
                    continue
                k = trace.get((i_min + (i0 + a) * i_step, x_min + (x0 + b) * x_step))
                if k is None:
                    inside = False
                    continue
                value = value + wa * wb * ibm2ieee(raw[k, 240:].copy().view('>u4'))
                p = p + wa * wb * xy[k]
        if inside:
            out[:, j], pos[j] = value, p
    return out, np.arange(ns) * dz, pos


def to_model_grid(values, z, columns):
    """Section [nz, n] on the grid of the inversion: the columns `columns` (one per grid column), linear in depth, and
    the closest column inside the cube beyond its ends."""
    zg = np.arange(NZ) * DX
    g = np.stack([np.interp(zg, z, values[:, j]) for j in columns], 1)
    inside = np.where(np.isfinite(g[0]))[0]
    return g[:, np.clip(np.arange(NX), inside[0], inside[-1])]


def models():
    """The anisotropic model built in 2008 for the depth migration of the survey (vertical velocity v0, Thomsen
    epsilon and delta), into data/volve/models/:
      model2008.npz     v0 and the horizontal velocity vh = v0 sqrt(1 + 2 epsilon) in the vertical plane of the
                        midpoints of the line (inline 5050.6), every 12.5 m, at the depths of its file;
      reference.npy     this horizontal velocity on the grid of the inversion, the reference of the article;
      cable_v0.npy, cable_vh.npy, cable_epsilon.npy, cable_delta.npy
                        the model along the cable (inline 5049) on the grid of the inversion, with the water of the
                        line, for the simulated records (utils.volve_twins) and the vertical velocity at the well;
      equinor.npz       the depth migration of Equinor in the plane of the midpoints, if STACK_FILE is there."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    save = lambda name, m: np.save(os.path.join(MODELS_DIR, name + '.npy'), m.astype(np.float32))
    r = np.load(LINE)
    il = float(np.median(0.5 * (r['s_il'] + r['g_il'])))
    x = np.arange(0, (NX - 1) * DX + 1e-6, DX_SECTION)
    xl = XL0 + x / XL_STEP
    utm = to_utm(np.full_like(xl, il), xl, MODEL_CORNERS)

    def at_midpoints(name, il_, xl_):
        s, z, pos = section(name, il_, xl_)
        inside = np.isfinite(pos[:, 0])
        error = np.hypot(*(pos[inside] - utm[inside]).T).max()
        print('%s: x %.2f-%.2f km, largest position error %.2f m'
              % (name, x[inside].min() / 1e3, x[inside].max() / 1e3, error), flush=True)
        assert error < 1.0
        return s, z

    v0, z = at_midpoints(VP_FILE, np.full_like(xl, il), xl)
    eps, _ = at_midpoints(EPS_FILE, np.full_like(xl, il), xl)
    np.savez(os.path.join(MODELS_DIR, 'model2008.npz'), x=x, z=z, v0=v0.astype(np.float32),
             vh=(v0 * np.sqrt(1 + 2 * eps)).astype(np.float32), inline=il)
    vh = np.load(os.path.join(MODELS_DIR, 'model2008.npz'))['vh'].astype(float)
    save('reference', to_model_grid(vh, z, 2 * np.arange(NX)))

    cable = {}
    for key, name in (('v0', VP_FILE), ('epsilon', EPS_FILE), ('delta', DELTA_FILE)):
        s, z, _ = section(name, np.full(NX, float(RL)), xl[::2])
        cable[key] = to_model_grid(s, z, np.arange(NX))
    water = np.arange(NZ)[:, None] < np.load(PREPARED['inverted'])['water_rows'][None, :]
    cable['v0'] = np.where(water, WATER_VELOCITY, cable['v0']).astype(np.float32).astype(float)
    cable['vh'] = np.where(water, WATER_VELOCITY, cable['v0'] * np.sqrt(1 + 2 * cable['epsilon']))
    for key, m in cable.items():
        save('cable_' + key, m)

    if os.path.exists(os.path.join(DATA, STACK_FILE)):
        s, z = at_midpoints(STACK_FILE, *to_grid(utm, STACK_CORNERS))
        np.savez(os.path.join(MODELS_DIR, 'equinor.npz'), x=x, z=z, image=s.astype(np.float32))


def load_model(name):
    """A model of data/volve/models/ by name ('reference', 'start', 'cable_vh', ...) or a .npy on the grid of the
    inversion by its path."""
    return np.load(name if name.endswith('.npy') else os.path.join(MODELS_DIR, name + '.npy'))


# ----------------------------------------------------------------------------- operators of the inversion

def _rise(q):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(q, 0, 1))


def window_tapers(prep, t_end=T_END):
    """Time [nt, 1, 1] and weights [nt, shots, 240] of the two windows, each with a wider version, applied before the
    band-pass, and a narrower one, applied after it: early arrivals, until 0.15 s before the direct wave (cosine taper
    of 0.1 s), and reflections, from 0.35 s plus 0.12 s per km of offset after it (0.15 s) until t_end (0.3 s)."""
    t = (np.arange(prep['d_obs'].shape[0]) * float(prep['dt']))[:, None, None]
    s, off = t - prep['t_direct'][None], np.abs(prep['gx'] - prep['sx'][:, None])[None]
    late = .35 + .12 * off / 1000
    early_pre, early_post = 1 - _rise((s + .1) / .1), 1 - _rise((s + .25) / .1)
    late_pre, late_post = _rise((s - late + .15) / .15), _rise((s - late) / .15)
    if t_end:
        late_pre = late_pre * (1 - _rise((t - t_end) / .3))
        late_post = late_post * (1 - _rise((t - t_end + .3) / .3))
    return t, early_pre, early_post, late_pre, late_post


def _windowed(prep, band, t_end):
    """Time [nt, 1, 1] and the records of prep in each of the two windows, band-passed between the two tapers."""
    from scipy.signal import butter, sosfiltfilt
    t, early_pre, early_post, late_pre, late_post = window_tapers(prep, t_end)
    sos = butter(4, band, 'bandpass', fs=1 / float(prep['dt']), output='sos')
    d = prep['d_obs'] * prep['valid'][None]
    return t, sosfiltfilt(sos, d * early_pre, axis=0) * early_post, sosfiltfilt(sos, d * late_pre, axis=0) * late_post


@functools.lru_cache(maxsize=None)
def window_weights(path, t_end=T_END):
    """Weights of the samples, from the inverted records (`path`) in 3-10 Hz: the exponent n of the gain t^n that
    corrects the decay of the reflections with time at offsets below 2 km, and the constant c that gives the
    reflections the energy of the early arrivals over the inverted shots."""
    prep = np.load(path)
    t, early, late = _windowed(prep, (3, 10), t_end)
    near = np.abs(prep['gx'] - prep['sx'][:, None]) < 2000
    tt = t[:, 0, 0]
    q = (tt > 1.4) & (tt < (t_end - .3 if t_end else 5.))
    n = float(np.clip(-np.polyfit(np.log(tt[q]), np.log(np.sqrt((late[:, near] ** 2).mean(1))[q]), 1)[0], 0, 3))
    c = float(np.sqrt((early ** 2 * t ** (2 * n)).sum() / (late ** 2 * t ** (2 * n)).sum()))
    return {'gain_exponent': n, 'reflection_factor': c}


def late_energy(path, bands, after=4.0):
    """Share of the energy of the window of the reflections that comes later than `after` (s) when the window goes to
    the end of the records, by band: the reason for T_END."""
    n = window_weights(path, None)['gain_exponent']
    out = {}
    for band in bands:
        t, _, late = _windowed(np.load(path), band, None)
        energy = (late ** 2 * t ** (2 * n)).sum((1, 2))
        out['%g-%gHz' % band] = float(energy[t[:, 0, 0] > after].sum() / energy.sum())
    return out


class Windows:
    """Operator applied in the same way to observed and modelled records before any misfit: P d = W BP (M d), M the
    wider mutes of window_tapers, BP a zero-phase Butterworth band-pass (4 poles, applied forward and backward: |H|^2
    in the frequency domain) and W the narrower mutes times the weights of window_weights, (t / 3)^n in the early
    window and c (t / 3)^n in the reflections. Muting before the band-pass keeps the zero-phase filter from spreading
    the direct wave, 20-30 dB stronger than the early arrivals at 3-5 Hz, into the windows. The modelled records are
    computed with a broadband wavelet, so both sides see the same filter. The weights always come from the inverted
    records, `weights` (default PREPARED['inverted']). reflections=False keeps the early arrivals only, without the
    gain."""

    def __init__(self, prep, band, device='cuda', t_end=T_END, weights=None, reflections=True):
        from scipy.signal import butter, sosfreqz
        self.nt = prep['d_obs'].shape[0]
        dt = float(prep['dt'])
        self.nfft = 2 * self.nt
        sos = butter(4, band, 'bandpass', fs=1.0 / dt, output='sos')
        _, h = sosfreqz(sos, worN=np.fft.rfftfreq(self.nfft, dt), fs=1.0 / dt)
        self.h2 = torch.tensor(np.abs(h) ** 2, dtype=torch.float32, device=device)[:, None, None]
        t, pre, post, late_pre, late_post = window_tapers(prep, t_end)
        if reflections:
            w = window_weights(weights or PREPARED['inverted'], t_end)
            pre = np.maximum(pre, late_pre)
            post = (post + w['reflection_factor'] * late_post) * (t / 3) ** w['gain_exponent']
        self.pre, self.post = (torch.tensor((q * prep['valid'][None]).astype(np.float32), device=device)
                               for q in (pre, post))

    def __call__(self, d, i):
        """d [nt, 1, nrec] (torch) of shot i -> P d."""
        import torch.fft
        x = d * self.pre[:, i:i + 1]
        x = torch.fft.irfft(torch.fft.rfft(x, n=self.nfft, dim=0) * self.h2, n=self.nfft, dim=0)[:self.nt]
        return x * self.post[:, i:i + 1]


def geometry(prep, device):
    """Source and receiver positions for Deepwave, on grid nodes (Deepwave truncates positions to cells): sources at
    the surface row, receivers in the deepest water row of their column."""
    sx, gx = prep['sx'], prep['gx']
    n, nrec = gx.shape
    cs = np.clip(np.round(sx / DX), 0, NX - 1)
    cr = np.clip(np.round(gx / DX), 0, NX - 1).astype(int)
    x_s = torch.zeros(n, 1, 2, device=device)
    x_s[:, 0, 1] = torch.tensor(cs * DX, dtype=torch.float32)
    x_r = torch.zeros(n, nrec, 2, device=device)
    x_r[:, :, 0] = torch.tensor((prep['water_rows'][cr] - 1) * DX, dtype=torch.float32)
    x_r[:, :, 1] = torch.tensor(cr * DX, dtype=torch.float32)
    return x_s, x_r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['all', 'check', 'extract', 'prepare', 'models', 'start'],
                   help="'all' skips the steps whose outputs exist")
    a = p.parse_args()

    def want(step, output):
        if a.step == step:
            return True
        if a.step == 'all' and os.path.exists(output):
            print('%s: done (%s)' % (step, output))
            return False
        return a.step == 'all'

    if want('extract', LINE):          # the input check runs before the extraction
        check()
        extract()
    elif a.step == 'check':
        check()
    if want('prepare', PREPARED['heldout']):
        prepare(8, 0)      # inverted
        prepare(8, 2)      # validation (selection of the step)
        prepare(8, 4)      # held-out (evaluation only)
    if want('models', os.path.join(MODELS_DIR, 'cable_vh.npy')):
        models()
    if want('start', os.path.join(MODELS_DIR, 'start.npy')):
        subprocess.run([sys.executable, '-m', 'utils.volve_start'], check=True, cwd=ROOT)      # one BLAS thread each
    if a.step in ('all', 'prepare'):   # numbers of the supplementary material
        out = {**window_weights(PREPARED['inverted']),
               'energy after 4 s without the end': late_energy(PREPARED['inverted'], ((3, 5), (3, 7), (3, 10)))}
        os.makedirs(os.path.join(RESULTS, 'volve'), exist_ok=True)
        json.dump(out, open(os.path.join(RESULTS, 'volve', 'windows.json'), 'w'), indent=1)
        print('gain t^%.2f, reflections x %.2f' % (out['gain_exponent'], out['reflection_factor']))


if __name__ == '__main__':
    main()

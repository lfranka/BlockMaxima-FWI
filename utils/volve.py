"""Volve ocean-bottom cable field data (Equinor, survey ST0202): a 2-D line along receiver cable 5049 with the 482
shots of source line 5051 (48 m crossline from the cable), hydrophone component, and the inputs of its inversion.

The Volve data are not distributed with this repository. They are released by Equinor and the former Volve license
partners in the Volve Data Village under the Equinor Open Data Licence. Download the five files of INPUTS into
data/volve/ (see the README), then, at the root of the repository:

    python -m utils.volve all        # every step below, in order (skips the steps already done)
    python -m utils.volve check      # SHA-256 of the five input files
    python -m utils.volve extract    # hydrophone traces of receiver line 5049 -> data/volve/line5049_sl5051.npz
    python -m utils.volve prepare    # inverted, validation and held-out shots -> data/volve/prepared/
    python -m utils.volve models     # starting models and Thomsen parameters of the 2008 model -> data/volve/models/
    python -m utils.volve delays     # first-arrival delays of the starting models -> results/volve/

Preparation of the hydrophone records: the 48.07 ms delay of the recording filter is removed, the records are cut at
6.4 s, corrected from three to two dimensions (amplitude sqrt(t), filter (i omega)^(-1/2)) and high-passed at 1.5 Hz,
and the traces whose rms departs from the running median of their shot by more than a factor of four are flagged.
The inversion fits the early arrivals only, the samples before the direct wave in the water (EarlyArrivals): the
direct and guided waves of the 82-107 m water layer, the strongest energy of the records, depend on the shear
properties of the seabed that acoustic modelling ignores.
"""
import argparse
import hashlib
import json
import os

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
}
LINE = os.path.join(DATA, 'line5049_sl5051.npz')
PREPARED = {'inverted': os.path.join(DATA, 'prepared', 'volve_stride8.npz'),
            'heldout': os.path.join(DATA, 'prepared', 'volve_stride8_offset4.npz'),
            'validation': os.path.join(DATA, 'prepared', 'volve_stride8_offset2.npz')}
MODELS_DIR = os.path.join(DATA, 'models')
DELAYS = os.path.join(RESULTS, 'volve', 'first_arrival_delays.json')

STARTS = ('vh2008', 'vp2008', 'scale95', 'scale90', 'scale85', 'lin3500')
HYDROPHONE = 11                  # trace identification code of the hydrophone (12: vertical geophone)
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
MUTE_TAPER = 0.1                 # s
PRE_GAP = 0.0                    # s, end of the mute before the band-pass, relative to the direct wave
WAVELET_BAND = (2.0, 12.0)       # Hz, broadband wavelet of the modelling
# survey grid (EBCDIC header of the raw data): positions of three corners and their inline and crossline numbers
GRID_P1, GRID_P2, GRID_P3 = (440625.68, 6474242.34), (428957.88, 6477151.45), (442161.89, 6480403.71)
GRID_IL, GRID_XL = (4962, 5216), (1760, 2722)


def x_of_xl(xl):
    return (np.asarray(xl, dtype=np.float64) - XL0) * XL_STEP


WELL_X = float(x_of_xl(WELL_XL))


def ibm2ieee(u):
    u = u.astype(np.uint32)
    sign = np.where(u >> 31, -1.0, 1.0)
    return sign * ((u & 0x00ffffff) / 2.0 ** 24) * 16.0 ** (((u >> 24) & 0x7f).astype(np.int64) - 64)


# ----------------------------------------------------------------------------- input files

def check():
    """SHA-256 of the input files in data/volve/; raises if one is missing or differs."""
    bad = []
    for name, (folder, sha) in INPUTS.items():
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            bad.append('missing: %s (Volve Data Village: %s/)' % (path, folder))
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
    """Hydrophone traces of receiver line rline in the raw source-line file (SEG-Y, IBM float, 4 ms, 7.5 s), with
    their geometry in survey coordinates (inline and crossline numbers), into data/volve/line5049_sl5051.npz."""
    p1, p2, p3 = np.array(GRID_P1), np.array(GRID_P2), np.array(GRID_P3)
    m = np.column_stack([(p3 - p1) / (GRID_IL[1] - GRID_IL[0]), (p2 - p1) / (GRID_XL[1] - GRID_XL[0])])
    tl = 240 + 4 * NS
    mm = np.memmap(os.path.join(DATA, RAW_FILE), dtype=np.uint8, mode='r', offset=3600)
    n = mm.size // tl
    tr = mm[:n * tl].reshape(n, tl)
    h = np.asarray(tr[:, :240])
    i4 = lambda o: h[:, o - 1:o + 3].copy().view('>i4').ravel()
    i2 = lambda o: h[:, o - 1:o + 1].copy().view('>i2').ravel()
    keep = np.where((i4(197) == rline) & (i2(29) == HYDROPHONE))[0]
    print('traces in the file %d, hydrophones of receiver line %d: %d' % (n, rline, keep.size), flush=True)
    data = ibm2ieee(np.asarray(tr[keep, 240:]).copy().view('>u4')).astype(np.float32)

    def coords(x, y):
        il, xl = np.linalg.solve(m, np.vstack([x, y]) - p1[:, None])
        return il + GRID_IL[0], xl + GRID_XL[0]

    s_il, s_xl = coords(i4(181)[keep] / 100.0, i4(185)[keep] / 100.0)
    g_il, g_xl = coords(i4(189)[keep] / 100.0, i4(193)[keep] / 100.0)
    # bytes 61-64: water depth at the source; bytes 65-68: water depth at the receiver group
    np.savez(LINE, data=data, ffid=i4(9)[keep], trid=i2(29)[keep], gpt=i4(201)[keep], s_il=s_il, s_xl=s_xl,
             g_il=g_il, g_xl=g_xl, s_wdep=i4(61)[keep], g_wdep=i4(65)[keep], dt=0.004)
    print('wrote %s: %d traces, %d shots' % (LINE, len(keep), len(np.unique(i4(9)[keep]))))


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


def velocity_2008(name=VP_FILE, il_line=RL):
    """A cube of the 2008 VTI model (vertical P velocity, epsilon or delta) on an inline, on the grid of the inversion
    (25 m, x from XL0, nearest value outside the model)."""
    from scipy.interpolate import RegularGridInterpolator
    f = open(os.path.join(DATA, name), 'rb').read()
    ns = int.from_bytes(f[3220:3222], 'big')
    dz = int.from_bytes(f[3216:3218], 'big') / 1000.0      # m (stored like a sample interval in microseconds)
    tl = 240 + 4 * ns
    n = (len(f) - 3600) // tl
    raw = np.frombuffer(f[3600:3600 + n * tl], dtype=np.uint8).reshape(n, tl)
    il = raw[:, 188:192].copy().view('>i4').ravel()
    xl = raw[:, 192:196].copy().view('>i4').ravel()
    k = np.where(il == il_line)[0]
    k = k[np.argsort(xl[k])]
    sec = ibm2ieee(raw[k, 240:].copy().view('>u4'))       # [nx_model, ns]
    xs, zs = x_of_xl(xl[k]), np.arange(ns) * dz
    xg = np.clip(np.arange(NX) * DX, xs.min(), xs.max())
    zg = np.clip(np.arange(NZ) * DX, zs.min(), zs.max())
    interp = RegularGridInterpolator((xs, zs), sec)
    X, Z = np.meshgrid(xg, zg)
    return interp(np.stack([X.ravel(), Z.ravel()], 1)).reshape(NZ, NX)


def read_checkshot():
    """Check-shot of well 15/9-19 SR (the sonic logs of the Volve wells start below 3.1 km, beyond the diving waves):
    depth below sea level (m) and two-way time (s) of its 167 levels, 0-3064 m."""
    lines = open(os.path.join(DATA, CHECKSHOT_FILE)).read().splitlines()[1:]
    cs = np.array([[float(v) for v in ln.split()[1:5]] for ln in lines if ln.strip()])
    return np.abs(cs[:, 2]), cs[:, 3] / 1000.0


# ----------------------------------------------------------------------------- prepared data and starting models

def flag_traces(d, factor=4.0):
    """Valid traces [shots, nrec]: rms within a factor of the running median (11 receivers) of the shot."""
    from scipy.ndimage import median_filter
    rms = np.sqrt((d.astype(np.float64) ** 2).mean(0))            # [shots, nrec]
    med = median_filter(rms, size=(1, 11), mode='nearest')
    return (rms > med / factor) & (rms < med * factor) & (rms > 0)


def prepare(stride=8, offset=0, line=None, out_dir=None):
    """Prepared data: every stride-th shot (in order along the line) from the offset-th, from the line file `line`
    (default LINE, the hydrophone; utils.volve_pz gives the up-going wavefield). Writes
    <out_dir>/volve_stride<k>[_offset<j>].npz (default out_dir data/volve/prepared) with
        d_obs [nt, shots, 240] float32, valid [shots, 240] bool, t_direct [shots, 240] (s, direct wave in the water),
        sx [shots], gx [shots, 240] (m), g_depth [shots, 240] (water depth at the receivers, m), ffid, dt,
        vp0 [160, 561] (2008 model), water_rows [561] (rows in the water per column), dx, water_velocity,
        well_x, cs_depth, cs_twt (check-shot of well 15/9-19 SR)"""
    z = np.load(line or LINE)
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
        t_direct[k] = np.sqrt((gx[k] - sx[k]) ** 2 + dist_cross ** 2 + (g_depth[k] - SOURCE_DEPTH) ** 2) / WATER_VELOCITY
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
    vp0 = velocity_2008()
    for j in range(NX):
        vp0[:water_rows[j], j] = WATER_VELOCITY
    cs_depth, cs_twt = read_checkshot()
    out = dict(d_obs=d, scale=scale, valid=valid, t_direct=t_direct, sx=sx, gx=gx, g_depth=g_depth, ffid=shots, dt=dt,
               vp0=vp0.astype(np.float32), water_rows=water_rows, water_depth=wd, dx=DX, water_velocity=WATER_VELOCITY,
               well_x=WELL_X, cs_depth=cs_depth, cs_twt=cs_twt)
    out_dir = out_dir or os.path.dirname(PREPARED['inverted'])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'volve_stride%d%s.npz' % (stride, '_offset%d' % offset if offset else ''))
    np.savez(path, **out)
    print('wrote %s | shots %d, nt %d, dt %.3f s, valid traces %.1f%%, source x %.0f-%.0f m, water %.0f-%.0f m'
          % (path, len(shots), nt, dt, 100 * valid.mean(), sx.min(), sx.max(), wd.min(), wd.max()))
    return path


def starting_models():
    """Starting models, the water always at its velocity:
      vh2008     horizontal velocity of the 2008 VTI model, vp0 sqrt(1 + 2 epsilon) (the diving waves travel close
                 to horizontally);
      vp2008     vertical velocity vp0 of the 2008 model;
      scale95/90/85   vh2008 below the seabed times 0.95, 0.90, 0.85;
      lin3500    linear from 1500 m/s at the surface to 3500 m/s at 4 km.
    Also writes eps2008.npy and delta2008.npy (Thomsen parameters of the 2008 model on the grid) and models.json."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    prep = np.load(PREPARED['inverted'])
    v0, wr = prep['vp0'].astype(np.float64), prep['water_rows']
    eps, delta = velocity_2008(EPS_FILE), velocity_2008(DELTA_FILE)
    np.save(os.path.join(MODELS_DIR, 'eps2008.npy'), eps.astype(np.float32))
    np.save(os.path.join(MODELS_DIR, 'delta2008.npy'), delta.astype(np.float32))
    water = np.arange(NZ)[:, None] < wr[None, :]
    vh = np.where(water, v0, v0 * np.sqrt(1 + 2 * eps))
    models = {'vh2008': vh.copy(), 'vp2008': v0.copy()}
    for s in (95, 90, 85):
        models['scale%d' % s] = np.where(water, vh, vh * s / 100.0)
    models['lin3500'] = np.repeat(np.linspace(1500.0, 3500.0, NZ)[:, None], NX, 1)
    summary = {}
    for name, m in models.items():
        m[water] = WATER_VELOCITY
        np.save(os.path.join(MODELS_DIR, name + '.npy'), m.astype(np.float32))
        summary[name] = {'vmin': float(m.min()), 'vmax': float(m.max()),
                         'rms_difference_from_vh2008_m_s': float(np.sqrt(np.mean((m - vh) ** 2)))}
        print('%-8s %6.0f-%6.0f m/s  rms difference from vh2008 %5.0f m/s'
              % (name, m.min(), m.max(), summary[name]['rms_difference_from_vh2008_m_s']))
    json.dump(summary, open(os.path.join(MODELS_DIR, 'models.json'), 'w'), indent=1)


def starting_model(start):
    """A starting model by name (STARTS) or a path to a .npy on the grid of the inversion."""
    return np.load(os.path.join(MODELS_DIR, start + '.npy') if start in STARTS else start)


def first_arrival_delays(sources=(1000, 2000, 13000, 12000), offsets=(5000, 7000, 9000)):
    """First-arrival time of each starting model by shortest paths on the grid (Dijkstra, edges to the cells within
    three cells), sources at the surface and receivers in the deepest water cell of their column, and its delay
    behind vh2008 averaged over the source positions, at each offset (receivers within 4-10 km only). Writes DELAYS."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    prep = np.load(PREPARED['inverted'])
    wr = prep['water_rows']
    idx = np.arange(NZ * NX).reshape(NZ, NX)
    stencil = [(a, b) for a in range(-3, 4) for b in range(-3, 4) if (a, b) != (0, 0) and np.gcd(abs(a), abs(b)) == 1]

    def times(v, src_col):
        s = 1.0 / v
        rows, cols, w = [], [], []
        for a, b in stencil:
            z0, z1 = max(0, -a), NZ - max(0, a)
            x0, x1 = max(0, -b), NX - max(0, b)
            i, j = idx[z0:z1, x0:x1], idx[z0 + a:z1 + a, x0 + b:x1 + b]
            rows.append(i.ravel())
            cols.append(j.ravel())
            w.append((DX * np.hypot(a, b) * 0.5 * (s[z0:z1, x0:x1] + s[z0 + a:z1 + a, x0 + b:x1 + b])).ravel())
        g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(NZ * NX,) * 2)
        return dijkstra(g.tocsr(), indices=idx[0, src_col]).reshape(NZ, NX)

    pairs = []
    for sx in sources:
        for off in offsets:
            gx = sx + off if sx < 7000 else sx - off
            if 4000 <= gx <= 10000:
                pairs.append((sx, gx, off))
    t = {}
    for name in STARTS:
        v = starting_model(name).astype(float)
        t[name] = {}
        for sx in sorted({p[0] for p in pairs}):
            tt = times(v, int(round(sx / DX)))
            for p in pairs:
                if p[0] == sx:
                    c = int(round(p[1] / DX))
                    t[name][p] = tt[wr[c] - 1, c]
    out = {}
    for name in STARTS:
        out[name] = {'%d m' % off: float(np.mean([1000 * (t[name][p] - t['vh2008'][p]) for p in pairs if p[2] == off]))
                     for off in offsets}
        print('%-8s ' % name + '  '.join('%s %+.0f ms' % kv for kv in out[name].items()))
    os.makedirs(os.path.dirname(DELAYS), exist_ok=True)
    json.dump(out, open(DELAYS, 'w'), indent=1)


# ----------------------------------------------------------------------------- operators of the inversion

def early_mask(prep, gap, taper=MUTE_TAPER):
    """Weights [nt, shots, 240] of the early arrivals: 1 before t_direct - gap - taper, cosine taper to 0 at
    t_direct - gap, 0 after, and 0 on flagged traces."""
    nt = prep['d_obs'].shape[0]
    t = np.arange(nt)[:, None, None] * float(prep['dt'])
    edge = (prep['t_direct'] - gap)[None]
    w = np.clip((edge - t) / taper, 0.0, 1.0)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    return (w * prep['valid'][None]).astype(np.float32)


class EarlyArrivals:
    """Operator applied in the same way to observed and modelled records before any misfit:
    P d = M_gap BP (M_pre d), M_pre the mute just before the direct wave in the water (t_direct - PRE_GAP), BP a
    zero-phase Butterworth band-pass (4 poles, applied forward and backward: |H|^2 in the frequency domain) and
    M_gap the mute at t_direct - gap. Muting before the band-pass keeps the zero-phase filter from spreading the
    direct wave, 20-30 dB stronger than the early arrivals at 3-5 Hz, back into the window. The modelled records are
    computed with a broadband wavelet, so both sides see the same filter."""

    def __init__(self, prep, band, gap=0.15, device='cuda'):
        from scipy.signal import butter, sosfreqz
        self.nt = prep['d_obs'].shape[0]
        dt = float(prep['dt'])
        self.nfft = 2 * self.nt
        f = np.fft.rfftfreq(self.nfft, dt)
        sos = butter(4, band, 'bandpass', fs=1.0 / dt, output='sos')
        _, h = sosfreqz(sos, worN=f, fs=1.0 / dt)
        self.h2 = torch.tensor(np.abs(h) ** 2, dtype=torch.float32, device=device)[:, None, None]
        self.m_pre = torch.tensor(early_mask(prep, PRE_GAP), device=device)
        self.m_gap = torch.tensor(early_mask(prep, gap), device=device)

    def __call__(self, d, i):
        """d [nt, 1, nrec] (torch) of shot i -> P d."""
        import torch.fft
        x = d * self.m_pre[:, i:i + 1]
        x = torch.fft.irfft(torch.fft.rfft(x, n=self.nfft, dim=0) * self.h2, n=self.nfft, dim=0)[:self.nt]
        return x * self.m_gap[:, i:i + 1]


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
    p.add_argument('step', choices=['all', 'check', 'extract', 'prepare', 'models', 'delays'],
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
    if want('models', os.path.join(MODELS_DIR, 'models.json')):
        starting_models()
    if want('delays', DELAYS):
        first_arrival_delays()


if __name__ == '__main__':
    main()

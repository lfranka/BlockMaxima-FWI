"""Up-going pressure of the Volve line by the PZ sum, for the reverse-time migrations of utils.volve_rtm (Fig. 8 of
the article). Each station of the ocean-bottom cable records the pressure P (hydrophone) and the vertical particle
velocity Z (geophone). Z is calibrated to P on the down-going direct wave, so that U = (P - k F Z) / 2 keeps the
up-going wavefield and removes the down-going one, the ghost of the reflections at the seabed.

    python -m utils.volve_pz all         # every step below, in order (skips the steps already done)
    python -m utils.volve_pz extract     # geophone traces of receiver line 5049 -> data/volve/pz/line5049_sl5051_z.npz
    python -m utils.volve_pz calibrate   # filter F and scalars k of the calibration -> data/volve/pz/calibration.npz
    python -m utils.volve_pz up          # up-going pressure U -> data/volve/pz/line5049_sl5051_up.npz
    python -m utils.volve_pz prepare     # the eight sets of every eighth shot of U -> data/volve/pz/prepared/, and
                                         # the five hydrophone sets that utils.volve leaves out -> data/volve/prepared/

It needs the hydrophone line file of utils.volve (python -m utils.volve extract). The calibration is one filter
F(f) = |F| exp(i phi) for the whole line times a scalar k per station. |F| is the square root of the ratio of the
energies of P and Z over the reflections (from REF_DELAY after the direct wave, offsets below REF_OFFSET), phi the
phase of their cross-spectrum on the direct wave (offsets below DIR_OFFSET), which both components record as a
down-going wave, and k matches the energies of P and F Z over the reflections at each station. F acts in BAND with
cosine tapers of TAPER, so that U = P / 2 outside it. Hydrophone traces without a geophone trace of the same shot and
station are dropped. The outputs are derived from the Volve data, which are not distributed: they stay out of the
repository and of the archive of the results.
"""
import argparse
import os

import numpy as np

from utils import volve
from utils.field import bandpass

GEOPHONE = 12                     # trace identification code of the vertical geophone
PZ_DIR = os.path.join(volve.DATA, 'pz')
LINE_Z = os.path.join(PZ_DIR, 'line5049_sl5051_z.npz')
CALIBRATION = os.path.join(PZ_DIR, 'calibration.npz')
LINE_UP = os.path.join(PZ_DIR, 'line5049_sl5051_up.npz')
PREPARED = os.path.join(PZ_DIR, 'prepared')
STRIDE = 8                        # sets of every eighth shot (utils.volve.prepare), all 482 shots in the eight
BAND = (3.0, 25.0)                # Hz, band of the calibration and of the filter F
TAPER = 1.0                       # Hz, cosine tapers of F outside BAND
CAL_TMAX = 4.0                    # s, length of the records in the calibration
REF_OFFSET = 1500.0               # m, offsets of the energy ratio and of the scalars k
REF_DELAY = 0.15                  # s after the direct wave, start of the reflections (ramp of REF_RAMP)
REF_RAMP = 0.05                   # s
DIR_OFFSET = 1000.0               # m, offsets of the phase
DIR_WINDOW = (-0.03, 0.08)        # s around the direct wave, window of the phase
CHUNK = 8000                      # traces per block in the PZ sum


def extract(rline=volve.RL):
    """Vertical-geophone traces of receiver line rline in the raw source-line file, with their shot, station and
    offset (bytes 37-40), into LINE_Z."""
    tl = 240 + 4 * volve.NS
    mm = np.memmap(os.path.join(volve.DATA, volve.RAW_FILE), dtype=np.uint8, mode='r', offset=3600)
    n = mm.size // tl
    tr = mm[:n * tl].reshape(n, tl)
    h = np.asarray(tr[:, :240])
    i4 = lambda o: h[:, o - 1:o + 3].copy().view('>i4').ravel()
    i2 = lambda o: h[:, o - 1:o + 1].copy().view('>i2').ravel()
    keep = np.where((i4(197) == rline) & (i2(29) == GEOPHONE))[0]
    print('traces in the file %d, geophones of receiver line %d: %d' % (n, rline, keep.size), flush=True)
    data = volve.ibm2ieee(np.asarray(tr[keep, 240:]).copy().view('>u4')).astype(np.float32)
    os.makedirs(PZ_DIR, exist_ok=True)
    np.savez(LINE_Z, data=data, ffid=i4(9)[keep], gpt=i4(201)[keep], offset=i4(37)[keep], dt=0.004)
    print('wrote %s: %d traces, %d shots' % (LINE_Z, len(keep), len(np.unique(i4(9)[keep]))))


def pairs(hyd, geo):
    """Indices (hydrophone, geophone) of the traces of the same shot and station, in the order of the hydrophones."""
    key = {(a, b): i for i, (a, b) in enumerate(zip(geo['ffid'].tolist(), geo['gpt'].tolist()))}
    return np.array([(i, key[(a, b)]) for i, (a, b) in enumerate(zip(hyd['ffid'].tolist(), hyd['gpt'].tolist()))
                     if (a, b) in key])


def calibrate():
    """Filter F(f) and scalars k per station of the calibration of Z to P (see the docstring) -> CALIBRATION."""
    hyd, geo = np.load(volve.LINE), np.load(LINE_Z)
    dt = float(hyd['dt'])
    pr = pairs(hyd, geo)
    off = np.abs(geo['offset'][pr[:, 1]]).astype(np.float64)
    pn = pr[off < REF_OFFSET]
    o = off[off < REF_OFFSET]
    n0, nt = int(round(volve.DELAY / dt)), int(round(CAL_TMAX / dt))
    P = bandpass(hyd['data'][pn[:, 0], n0:n0 + nt].astype(np.float64).T, BAND[0], BAND[1], dt)
    Z = bandpass(geo['data'][pn[:, 1], n0:n0 + nt].astype(np.float64).T, BAND[0], BAND[1], dt)
    t = np.arange(nt)[:, None] * dt
    g_wd = hyd['g_wdep'][pn[:, 0]].astype(np.float64)
    t_dir = np.sqrt(o ** 2 + (g_wd - volve.SOURCE_DEPTH) ** 2) / volve.WATER_VELOCITY
    w_ref = np.clip((t - t_dir[None] - REF_DELAY) / REF_RAMP, 0, 1)
    w_dir = ((t > t_dir[None] + DIR_WINDOW[0]) & (t < t_dir[None] + DIR_WINDOW[1])
             & (o < DIR_OFFSET)[None]).astype(float)
    nfft = 2 * nt
    f = np.fft.rfftfreq(nfft, dt)
    PR, ZR = np.fft.rfft(P * w_ref, nfft, axis=0), np.fft.rfft(Z * w_ref, nfft, axis=0)
    PD, ZD = np.fft.rfft(P * w_dir, nfft, axis=0), np.fft.rfft(Z * w_dir, nfft, axis=0)
    amp = np.sqrt((np.abs(PR) ** 2).sum(1) / (np.abs(ZR) ** 2).sum(1))
    cross = (PD * np.conj(ZD)).sum(1)
    phi = np.angle(cross)
    coh = np.abs(cross) / np.sqrt((np.abs(PD) ** 2).sum(1) * (np.abs(ZD) ** 2).sum(1))
    F = amp * np.exp(1j * phi)
    FZ = np.fft.irfft(np.fft.rfft(Z, nfft, axis=0) * F[:, None], nfft, axis=0)[:nt]
    st = hyd['gpt'][pn[:, 0]]
    stations = np.unique(st)
    k = np.array([np.sqrt(np.sum((P[:, st == s] * w_ref[:, st == s]) ** 2)
                          / np.sum((FZ[:, st == s] * w_ref[:, st == s]) ** 2)) for s in stations])
    print('traces %d (offsets below %.0f m) | f (Hz), |F|, phase (deg), coherence on the direct wave'
          % (len(pn), REF_OFFSET))
    for fi in (4, 6, 8, 10, 12, 15, 20):
        i = np.argmin(np.abs(f - fi))
        print('  %4.1f %7.3f %7.1f %6.2f' % (f[i], amp[i], np.degrees(phi[i]), coh[i]))
    print('scalar k of %d stations: median %.3f, 10-90%% %.3f-%.3f'
          % (len(stations), np.median(k), np.percentile(k, 10), np.percentile(k, 90)))
    os.makedirs(PZ_DIR, exist_ok=True)
    np.savez(CALIBRATION, f=f, F=F, station=stations, k=k, nfft=nfft, dt=dt)
    print('wrote', CALIBRATION)


def up_going():
    """U = (P - k F Z) / 2 over the whole records, F interpolated (modulus and unwrapped phase) on their frequencies
    and tapered outside BAND, k of the station (median for a station without one) -> LINE_UP."""
    cal = np.load(CALIBRATION)
    hyd, geo = np.load(volve.LINE), np.load(LINE_Z)
    dt = float(hyd['dt'])
    pr = pairs(hyd, geo)
    p_data, z_data, gpt = hyd['data'], geo['data'], hyd['gpt']
    ns = p_data.shape[1]
    nfft = 2 * ns
    f = np.fft.rfftfreq(nfft, dt)
    amp = np.interp(f, cal['f'], np.abs(cal['F']))
    ph = np.interp(f, cal['f'], np.unwrap(np.angle(cal['F'])))
    taper = np.clip((f - BAND[0]) / TAPER, 0, 1) * np.clip((BAND[1] - f) / TAPER, 0, 1)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    F = taper * amp * np.exp(1j * ph)
    k_station = dict(zip(cal['station'].tolist(), cal['k'].tolist()))
    k_median = float(np.median(cal['k']))
    up = np.zeros((len(pr), ns), np.float32)
    for a in range(0, len(pr), CHUNK):
        p = pr[a:a + CHUNK]
        P = np.fft.rfft(p_data[p[:, 0]].astype(np.float64), nfft, axis=1)
        Z = np.fft.rfft(z_data[p[:, 1]].astype(np.float64), nfft, axis=1)
        k = np.array([k_station.get(s, k_median) for s in gpt[p[:, 0]].tolist()])
        up[a:a + CHUNK] = np.fft.irfft(0.5 * (P - k[:, None] * F[None] * Z), nfft, axis=1)[:, :ns]
        print('traces %d/%d' % (min(a + CHUNK, len(pr)), len(pr)), flush=True)
    keep = pr[:, 0]
    out = {name: hyd[name][keep] for name in ('ffid', 'trid', 'gpt', 's_il', 's_xl', 'g_il', 'g_xl', 's_wdep',
                                              'g_wdep')}
    np.savez(LINE_UP, data=up, dt=hyd['dt'], **out)
    print('wrote %s: %d of %d hydrophone traces' % (LINE_UP, len(pr), len(p_data)))


def set_name(offset):
    return 'volve_stride%d%s.npz' % (STRIDE, '_offset%d' % offset if offset else '')


def prepare():
    """The eight sets of U (utils.volve.prepare on LINE_UP) and the hydrophone sets that are missing, whose records
    give the source wavelet in utils.volve_rtm."""
    hyd_dir = os.path.dirname(volve.PREPARED['inverted'])
    for offset in range(STRIDE):
        volve.prepare(STRIDE, offset, line=LINE_UP, out_dir=PREPARED)
        if not os.path.exists(os.path.join(hyd_dir, set_name(offset))):
            volve.prepare(STRIDE, offset)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['all', 'extract', 'calibrate', 'up', 'prepare'],
                   help="'all' skips the steps whose outputs exist")
    a = p.parse_args()
    steps = (('extract', LINE_Z, extract), ('calibrate', CALIBRATION, calibrate), ('up', LINE_UP, up_going),
             ('prepare', os.path.join(PREPARED, set_name(STRIDE - 1)), prepare))
    if not os.path.exists(volve.LINE):
        raise SystemExit('missing %s: run python -m utils.volve extract first' % volve.LINE)
    for name, output, run in steps:
        if a.step == name:
            run()
        elif a.step == 'all':
            if os.path.exists(output):
                print('%s: done (%s)' % (name, output))
            else:
                run()


if __name__ == '__main__':
    main()

"""Starting model of the Volve line, without lateral variation: a velocity profile below the seabed that fits the first
arrivals of the line down to CHECKSHOT_FROM and follows the check-shot of well 15/9-19 SR below, smoothed over 1 km.

    python -m utils.volve_start      # also the last step of python -m utils.volve all (about 1 min)

First arrivals: the hydrophone traces are stacked over the whole line in offset bins of 50 m, and the first breaks of
the stacks are picked at 20% of their first cycle on three branches (BRANCHES), waves that turn in the first hundreds
of metres, waves of a shallow fast layer and deeper waves. The smoothest profile that fits the times of each branch,
T(x) = min_p [tau(p) + p x] over the rays that turn in its zone of depths, is found by the Levenberg-Marquardt method.
The zones are not known beforehand: 128 choices of their limits are fitted, and the profile is the mean of the fits
whose misfit is within 10% of the lowest one. The model of 2008 is not used.

Writes data/volve/models/arrivals.npy (the profile of the first arrivals) and start.npy (the starting model), on the
grid of the inversion, and results/volve/start_summary.json (number of fits and residuals of each branch).
"""
import json
import os
from multiprocessing import Pool

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'      # one thread for each process of the pool

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.signal import butter, sosfilt  # noqa: E402

from utils import volve  # noqa: E402

VW, ZS, DT = volve.WATER_VELOCITY, volve.SOURCE_DEPTH, 0.004
VR = 2300.0                      # m/s, reduction velocity of the stacks
# offsets (m), name, standard error of the picks (s) and time of the search (reduced, s) of each branch; the search of
# the first one follows the direct wave
BRANCHES = ((150, 2900, 'shallow', 0.006, None), (3300, 5000, 'fast layer', 0.010, (.33, .46)),
            (6200, 8800, 'deep', 0.020, (.40, .60)))
SMOOTHNESS = (30.0, 10.0, 3.0, 1.0)   # weights of the curvature; each fit starts from the smoother one
CHECKSHOT_FROM = 1900.0          # m, below it the profile follows the check-shot
SMOOTHING = 1000.0               # m, full width at half maximum of the final smoothing of the slowness
# velocity at nodes every 50 m from the seabed to 3 km below it, linear between them; rays computed every DZ
NODES = np.arange(0, 3001, 50.)
DZ = 5.
FINE = np.arange(0, 3000, DZ) + DZ / 2
TO_FINE = np.stack([np.interp(FINE, NODES, e) for e in np.eye(len(NODES))], 1)


# ----------------------------------------------------------------------------- first arrivals of the line

def stack_offsets():
    """Stacks [bins, samples] of the hydrophone traces over the line in offset bins of 50 m, each trace divided by its
    rms before the direct wave, reduced at VR; centres of the bins (m), reduced times (s) and mean water depth."""
    r = np.load(volve.LINE)
    k = np.where(r['trid'] == volve.HYDROPHONE)[0]
    xs, xr = volve.x_of_xl(r['s_xl'][k]), volve.x_of_xl(r['g_xl'][k])
    off = np.hypot(xs - xr, (r['s_il'][k] - r['g_il'][k]) * 25.)
    sos = butter(2, [2.5, 40], 'bandpass', fs=1 / DT, output='sos')
    x = sosfilt(sos, r['data'][k].astype(np.float32), axis=1).astype(np.float32)
    t = np.arange(x.shape[1]) * DT
    w = t[None] < off[:, None] / VW + .05
    rms = np.sqrt((x ** 2 * w).sum(1) / w.sum(1))
    good = rms > 0
    x[good] /= rms[good, None]
    edges, tr = np.arange(0, 9001, 50.), -.35 + np.arange(400) * DT
    stack = np.zeros((len(edges) - 1, len(tr)))
    for b in range(len(edges) - 1):
        q = np.where(good & (off >= edges[b]) & (off < edges[b + 1]))[0]
        for j in q:
            stack[b] += np.interp(tr + off[j] / VR + volve.DELAY, t, x[j], left=0) / len(q)
    return stack, .5 * (edges[1:] + edges[:-1]), tr, float(r['g_wdep'][k].astype(float).mean())


def first_break(g, tr, lo, hi):
    """Time at which the first cycle of the stack g after lo reaches 20% of its peak (nan without a cycle before hi)."""
    a, b = np.searchsorted(tr, (lo, hi))
    n = 4 * np.sqrt(np.mean(g[max(a - 40, 0):a] ** 2)) + .01 * np.abs(g[a:b]).max()
    hit = np.where(np.abs(g[a:b]) > n)[0]
    if not len(hit):
        return np.nan
    i = a + hit[0]
    m = np.abs(g[i:i + 12]).max()
    while abs(g[i]) < .2 * m:
        i += 1
    while abs(g[i - 1]) > .2 * m:
        i -= 1
    y0, y1 = abs(g[i - 1]), abs(g[i])
    return tr[i - 1] + (.2 * m - y0) / (y1 - y0) * DT


def pick_branches(stack, x, tr, water):
    """First breaks [n, 4] of the three branches: branch, offset (m), time (s), standard error (s)."""
    obs = []
    for b, (x0, x1, _, error, search) in enumerate(BRANCHES):
        for j in np.where((x > x0) & (x < x1))[0]:
            direct = np.hypot(x[j], water - ZS) / VW - x[j] / VR
            p = first_break(stack[j], tr, *(search or (max(-.1, .3 * direct), direct + .05)))
            if np.isfinite(p):
                obs.append((b, x[j], p + x[j] / VR, error))
    obs = np.array(obs)
    for b in range(len(BRANCHES)):                                 # isolated wrong picks
        q = np.where(obs[:, 0] == b)[0]
        res = obs[q, 2] - np.polyval(np.polyfit(obs[q, 1], obs[q, 2], 2), obs[q, 1])
        obs[q[np.abs(res) > 3 * 1.4826 * np.median(np.abs(res)) + .012], 3] = np.inf
    return obs[np.isfinite(obs[:, 3])]


# ----------------------------------------------------------------------------- fit of the velocity profile

def branch_time(v, zlo, zhi, x, water):
    """First arrival at the offsets x among the rays that turn between zlo and zhi below the seabed in the profile v
    (at FINE), with straight legs in the water, and its derivative with respect to v."""
    u = 1 / v
    top = FINE < zlo
    zone = (FINE >= zlo) & (FINE < zhi)
    pmax = min(u[top].min() if top.any() else 1., u[zone].max()) * (1 - 1e-6)
    P = np.linspace(u[zone].min(), pmax, 400)
    tau, turn = np.zeros(len(P)), np.zeros(len(P), int)
    z0 = np.searchsorted(FINE, zlo)
    for i, p in enumerate(P):
        below = np.where(u[z0:] <= p * (1 + 1e-9))[0]
        n = z0 + below[0] if len(below) else len(FINE)
        turn[i] = n
        q = np.sqrt(np.maximum(u[:n] ** 2 - p ** 2, 0))
        tau[i] = 2 * DZ * q.sum() + (2 * water - ZS - water) * np.sqrt(max(1 / VW ** 2 - p ** 2, 0))
    T = tau[None] + P[None] * x[:, None]
    i = T.argmin(1)
    J = np.zeros((len(x), len(FINE)))
    for a, q in enumerate(i):
        n = turn[q]
        J[a, :n] = -2 * DZ * u[:n] ** 3 / np.sqrt(np.maximum(u[:n] ** 2 - P[q] ** 2, (.05 * u[:n]) ** 2))
    return T[np.arange(len(x)), i], J


def forward(nodes, zones, obs, water):
    v = TO_FINE @ nodes
    T, J = np.zeros(len(obs)), np.zeros((len(obs), len(FINE)))
    for b in range(len(BRANCHES)):
        q = obs[:, 0] == b
        T[q], J[q] = branch_time(v, zones[b][0], zones[b][1], obs[q, 1], water)
    return T, J @ TO_FINE


def levenberg_marquardt(zones, smoothness, m, obs, water, iterations=60):
    """Profile (at NODES) that minimizes the squared residuals over their errors plus the weighted curvature."""
    D = np.diff(np.eye(len(NODES)), 2, axis=0) / 50.
    W = 1 / obs[:, 3]
    T, J = forward(m, zones, obs, water)
    cost = lambda T, m: (((obs[:, 2] - T) * W) ** 2).sum() + (smoothness * D @ m @ (smoothness * D @ m))
    c0, mu = cost(T, m), 1e-4
    for _ in range(iterations):
        A = np.vstack([J * W[:, None], smoothness * D, mu * np.eye(len(m))])
        b = np.concatenate([(obs[:, 2] - T) * W, -smoothness * D @ m, np.zeros(len(m))])
        trial = np.clip(m + np.linalg.lstsq(A, b, rcond=None)[0], 1500., 4500.)
        T1, J1 = forward(trial, zones, obs, water)
        c1 = cost(T1, trial)
        if c1 < c0:
            done = c0 - c1 < 1e-4 * c0
            m, T, J, c0, mu = trial, T1, J1, c1, max(mu / 4, 1e-6)
            if done:
                break
        else:
            mu *= 6
            if mu > 1e3:
                break
    return m, T


def fit(args):
    """Fit with the rays of the branches turning at 0-z1, z1-z2 and z3-3000 m below the seabed: misfit, profile and
    times."""
    (z1, z2, z3), obs, water = args
    m = np.linspace(1650., 2700., len(NODES))
    for s in SMOOTHNESS:
        m, T = levenberg_marquardt(((0., z1), (z1, z2), (z3, 3000.)), s, m, obs, water)
    return float(np.sqrt(np.mean(((obs[:, 2] - T) / obs[:, 3]) ** 2))), m, T


def arrival_model(processes=12):
    """Model of the first arrivals on the grid of the inversion -> data/volve/models/arrivals.npy, and the summary."""
    stack, x, tr, water = stack_offsets()
    obs = pick_branches(stack, x, tr, water)
    print('picks of the branches', [int((obs[:, 0] == b).sum()) for b in range(len(BRANCHES))], flush=True)
    zones = [(a, a + b, a + b + c)
             for a in range(200, 901, 100) for b in (150, 300, 450, 600) for c in (0, 200, 400, 600)]
    with Pool(processes) as pool:
        fits = sorted(pool.imap_unordered(fit, [(z, obs, water) for z in zones], chunksize=2), key=lambda f: f[0])
    best = [f for f in fits if f[0] < 1.1 * fits[0][0]]            # the times do not tell these fits apart
    m, T = np.array([f[1] for f in best]).mean(0), np.mean([f[2] for f in best], 0)
    residual = {name: 1e3 * float(np.sqrt(np.mean((obs[:, 2] - T)[obs[:, 0] == b] ** 2)))
                for b, (_, _, name, _, _) in enumerate(BRANCHES)}
    summary = {'fits': len(fits), 'fits averaged': len(best), 'rms residual (ms)': residual}
    out = os.path.join(volve.RESULTS, 'volve')
    os.makedirs(out, exist_ok=True)
    json.dump(summary, open(os.path.join(out, 'start_summary.json'), 'w'), indent=1)
    print(json.dumps(summary), flush=True)
    prep = np.load(volve.PREPARED['inverted'])
    z = np.arange(volve.NZ) * volve.DX
    v = np.stack([np.interp(z - prep['water_depth'][j], NODES, m) for j in range(volve.NX)], 1)
    v[np.arange(volve.NZ)[:, None] < prep['water_rows'][None]] = volve.WATER_VELOCITY
    np.save(os.path.join(volve.MODELS_DIR, 'arrivals.npy'), v.astype(np.float32))


def starting_model():
    """Profile of the first arrivals in the middle of the line down to CHECKSHOT_FROM, interval velocities of the
    check-shot over about 100 m below, slowness smoothed, the same along the line -> data/volve/models/start.npy."""
    prep = np.load(volve.PREPARED['inverted'])
    z = np.arange(volve.NZ) * volve.DX
    zc, tc = prep['cs_depth'], prep['cs_twt']
    levels = sorted({int(np.argmin(abs(zc - q))) for q in np.arange(100., zc.max(), 100.)})
    interval, middle = 2 * np.diff(zc[levels]) / np.diff(tc[levels]), .5 * (zc[levels][1:] + zc[levels][:-1])
    p = np.load(os.path.join(volve.MODELS_DIR, 'arrivals.npy')).astype(float)[:, volve.NX // 2]
    p[:4] = p[4]                                                   # the water stays out of the smoothing
    p = np.where(z < CHECKSHOT_FROM, p, np.interp(z, middle, interval))
    v = 1 / np.repeat(gaussian_filter1d(1 / p, SMOOTHING / 2.3548 / volve.DX, mode='nearest')[:, None], volve.NX, 1)
    v[np.arange(volve.NZ)[:, None] < prep['water_rows'][None]] = volve.WATER_VELOCITY
    np.save(os.path.join(volve.MODELS_DIR, 'start.npy'), v.astype(np.float32))
    print('starting model: %.0f, %.0f, %.0f and %.0f m/s at 0.5, 1, 2 and 3 km'
          % tuple(v[[20, 40, 80, 120], volve.NX // 2]))


if __name__ == '__main__':
    arrival_model()
    starting_model()

"""Full-waveform inversion of the Volve line (utils.volve) with its early arrivals and reflections, and the evaluation
of the models.

For each band (fmin-fmax Hz):
  1. a broadband (2-12 Hz) source wavelet is estimated in the current model by least squares,
     W = sum conj(G) D / sum |G|^2, over the early part (t < |offset| / WAVELET_VELOCITY + WAVELET_WINDOW) of the
     traces closer than WAVELET_OFFSET to the source, for every WAVELET_EVERY-th shot;
  2. observed and modelled records pass through the same windows, band-pass and weights (utils.volve.Windows), so only
     the arrivals before the direct wave in the water and the reflections after the guided waves are fitted;
  3. the model is updated once per shot (Adam restarted at each band). The gradient of each shot is zeroed in the
     water, smoothed by a Gaussian whose full width at half maximum is one wavelength of GRAD_SMOOTH_V at fmax (400,
     286 and 200 m for 3-5, 3-7 and 3-10 Hz), multiplied by the illumination mask (the receiver spread +- ILLUM_SIDE,
     above ILLUM_DEPTH, cosine tapers of ILLUM_TAPER) and clipped; after the Adam step the velocities are bounded to
     [VMIN, VMAX], kept at or above VMIN_SEDIMENT below the seabed and reset to the water velocity in the water.
The blocks of the proposed misfit shrink from 16 to 8 and 4 samples from one band to the next. Each shot is
propagated on the part of the model under its spread plus SURVEY_PAD on both sides.

From a notebook:
    from utils.field import run
    run('proposed')
From the command line (repository root):
    python -m utils.field --method proposed                     # one inversion of the field records
    python -m utils.field --method siamesefit --lr 10 --seed 1
    python -m utils.field --method proposed --data twin_vti     # records simulated in the model of 2008
    python -m utils.field validation heldout                    # evaluations (see --help)

Outputs of a run (in run_dir): config.json, metrics.csv (misfit, normalized residual and correlation with the
inverted shots per epoch), wavelet_band<k>.npy, model_band<k>.npy, model_final.npy and summary.json (time of the
inversion and peak GPU memory).
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

import deepwave
from utils import volve
from utils.misfits import Misfit

ORDER = 8
PML = [0, 20, 20, 20, 0, 0]       # free surface on top, 500 m absorbing layers elsewhere
SURVEY_PAD = 1000.0               # m on each side of the spread of a shot
WAVELET_OFFSET = 1500.0           # m
WAVELET_WINDOW = 0.8              # s after the direct arrival
WAVELET_VELOCITY = 1485.6         # m/s, velocity of the direct arrival in the window of the wavelet estimate
WAVELET_EVERY = 10                # every n-th shot enters the wavelet estimate
VMIN, VMAX = 1400.0, 5500.0       # m/s
VMIN_SEDIMENT = 1500.0            # m/s, lower bound below the seabed
GRAD_SMOOTH_V = 2000.0            # m/s
SMOOTH_WAVELENGTHS = 1.0          # full width at half maximum of the gradient smoothing, in wavelengths
ILLUM_SIDE, ILLUM_DEPTH, ILLUM_TAPER = 1000.0, 3800.0, 500.0   # m
BANDS = ((3.0, 5.0), (3.0, 7.0), (3.0, 10.0))
EPOCHS = 10                       # per band
METHODS = ('l2', 'siamesefit', 'proposed')
# Adam step (m/s) of each misfit: the best mean correlation with the validation shots in 3-10 Hz over STEP_GRID;
# eps 1e-8 for L2 and 1e-22 for the others
STEPS = {'l2': 2.0, 'siamesefit': 5.0, 'proposed': 2.0}
STEP_GRID = {'l2': (1, 2, 5), 'siamesefit': (2, 5, 10), 'proposed': (1, 2, 5)}
SEEDS = {'l2': (0,), 'siamesefit': (0, 1, 2), 'proposed': (0, 1, 2)}     # L2 is deterministic
# records to invert: file of the prepared shots and end of the window of the reflections (None: the whole record)
DATA = {'field': ('inverted', volve.T_END), 'twin_iso': ('twin_iso', None), 'twin_vti': ('twin_vti', None)}
RESULTS = os.path.join(volve.RESULTS, 'volve')


def default_step(method):
    """(step, eps) of the velocity model."""
    return STEPS[method], 1e-8 if method == 'l2' else 1e-22


def run_name(method, lr=None, seed=0):
    return '%s_lr%g' % (method, default_step(method)[0] if lr is None else lr) + ('_seed%d' % seed if seed else '')


def run_dir(method, lr=None, seed=0, data='field'):
    """results/volve/<data>/<method>_lr<step>[_seed<k>]."""
    return os.path.join(RESULTS, data, run_name(method, lr, seed))


# ----------------------------------------------------------------------------- operators

def gaussian_kernel(sigma, g):
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=g.device, dtype=g.dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return r, k / k.sum()


def gaussian_smooth(g, sigma):
    """2D Gaussian smoothing (separable, reflecting edges) of g [nz, nx], sigma in cells."""
    r, k = gaussian_kernel(sigma, g)
    h = torch.nn.functional.pad(g[None, None], (r, r, 0, 0), mode='reflect')
    h = torch.nn.functional.conv2d(h, k.view(1, 1, 1, -1))
    h = torch.nn.functional.pad(h, (0, 0, r, r), mode='reflect')
    return torch.nn.functional.conv2d(h, k.view(1, 1, -1, 1))[0, 0]


def bandpass(x, fmin, fmax, dt, axis=0):
    sos = butter(4, [fmin, fmax], 'bandpass', fs=1.0 / dt, output='sos')
    return np.ascontiguousarray(sosfiltfilt(sos, x, axis=axis))


def propagator(model, dx):
    return deepwave.scalar.Propagator({'vp': model}, dx, PML, ORDER, [None, None, SURVEY_PAD, SURVEY_PAD])


def estimate_wavelet(model, dx, d_band, x_s, x_r, sx, gx, dt, band, shots, device):
    """Least-squares source wavelet in the model (see the docstring of the module)."""
    nt = d_band.shape[0]
    spike = np.zeros(nt)
    spike[int(round(0.2 / dt))] = 1.0
    s0 = bandpass(spike, band[0], band[1], dt)
    s0_t = torch.tensor(s0, dtype=torch.float32, device=device).view(-1, 1, 1)
    t = np.arange(nt) * dt
    nfft = 2 * nt
    num, den = 0.0, 0.0
    with torch.no_grad():
        for i in shots:
            u0 = propagator(model, dx)(s0_t, x_s[i:i + 1], x_r[i:i + 1], dt)[:, 0].cpu().numpy().astype(np.float64)
            off = np.abs(gx[i] - sx[i])
            mask = (off[None, :] < WAVELET_OFFSET) & (t[:, None] < off[None, :] / WAVELET_VELOCITY + WAVELET_WINDOW)
            U = np.fft.rfft(u0 * mask, n=nfft, axis=0)
            D = np.fft.rfft(d_band[:, i] * mask, n=nfft, axis=0)
            num = num + (np.conj(U) * D).sum(1)
            den = den + (np.abs(U) ** 2).sum(1)
    S0 = np.fft.rfft(s0, n=nfft)
    W = S0 * num / (den + 1e-3 * den.max())
    w = np.fft.irfft(W, n=nfft)[:nt]
    w[int(0.9 * nt):] *= np.hanning(2 * (nt - int(0.9 * nt)))[nt - int(0.9 * nt):]   # taper the end
    return w.astype(np.float32)


def broadband_wavelet(model, prep, x_s, x_r, device='cuda'):
    """Least-squares wavelet in volve.WAVELET_BAND (near offsets, direct wave included)."""
    dt = float(prep['dt'])
    band = volve.WAVELET_BAND
    d_bb = bandpass(prep['d_obs'].astype(np.float64), band[0], band[1], dt).astype(np.float32)
    return estimate_wavelet(model, volve.DX, d_bb, x_s, x_r, prep['sx'], prep['gx'], dt, band,
                            range(0, len(prep['sx']), WAVELET_EVERY), device)


def illumination_mask(prep):
    """Weights [nz, nx]: 1 under the receiver spread +- ILLUM_SIDE and above ILLUM_DEPTH, cosine tapers of
    ILLUM_TAPER outside."""
    x = np.arange(volve.NX) * volve.DX
    z = np.arange(volve.NZ) * volve.DX
    x0, x1 = prep['gx'].min() - ILLUM_SIDE, prep['gx'].max() + ILLUM_SIDE
    dx_out = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
    dz_out = np.maximum(z - ILLUM_DEPTH, 0.0)
    taper = lambda d: 0.5 + 0.5 * np.cos(np.pi * np.clip(d / ILLUM_TAPER, 0.0, 1.0))
    return (taper(dz_out)[:, None] * taper(dx_out)[None, :]).astype(np.float32)


def water_mask(prep):
    return np.arange(volve.NZ)[:, None] < prep['water_rows'][None, :]


# ----------------------------------------------------------------------------- inversion

def run(method, start='start', lr=None, eps=None, bands=BANDS, epochs=EPOCHS, data='field', max_shots=None, seed=0,
        out=None, verbose=True):
    """Run one inversion and return its metrics per epoch.

    Args:
        method: 'l2', 'siamesefit' or 'proposed'
        start: starting model, a name of data/volve/models/ ('start' is that of the article) or a path to a .npy on
            the grid of the inversion
        lr, eps: Adam step (m/s) and eps of the velocity model (default: default_step)
        bands, epochs: bands (Hz) and epochs in each of them
        data: 'field', or 'twin_iso' and 'twin_vti', the records simulated in the model of 2008 without and with its
            anisotropy (utils.volve_twins)
        max_shots: use this many shots spread along the line (tests)
        out: output folder (default: run_dir)

    Returns:
        list of dicts: band, fmax, epoch, loss, residual, correlation, time_s
    """
    assert method in METHODS, method
    lr0, eps0 = default_step(method)
    lr = lr0 if lr is None else lr
    eps = eps0 if eps is None else eps
    out = out or run_dir(method, lr, seed, data)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    records, t_end = volve.PREPARED[DATA[data][0]], DATA[data][1]
    prep = np.load(records)
    dt, dx = float(prep['dt']), volve.DX
    shots = np.arange(len(prep['sx']))
    if max_shots:
        shots = np.linspace(0, len(shots) - 1, max_shots).round().astype(int)
    x_s, x_r = volve.geometry(prep, device)
    d_all = torch.tensor(prep['d_obs'], device=device)
    water = torch.tensor(water_mask(prep), device=device)
    model = torch.nn.Parameter(torch.tensor(volve.load_model(start).astype(np.float32), device=device))

    misfit = Misfit(method, device)
    misfit.dt = dt
    weights = volve.window_weights(records, t_end)
    json.dump(dict(method=method, data=data, start=os.path.splitext(os.path.basename(start))[0], lr=lr, eps=eps,
                   bands=bands, epochs=epochs, t_end=t_end, gain_exponent=weights['gain_exponent'],
                   reflection_factor=weights['reflection_factor'], wavelet_band=volve.WAVELET_BAND, vmin=VMIN,
                   vmax=VMAX, vmin_sediment=VMIN_SEDIMENT, grad_smooth_v=GRAD_SMOOTH_V,
                   smooth_wavelengths=SMOOTH_WAVELENGTHS, illumination=[ILLUM_SIDE, ILLUM_DEPTH, ILLUM_TAPER],
                   max_shots=max_shots, seed=seed, shots=len(shots), dt=dt, dx=dx),
              open(os.path.join(out, 'config.json'), 'w'), indent=1)
    illum = torch.tensor(illumination_mask(prep), device=device)
    rows, t_start = [], time.time()
    for k, band in enumerate(bands):
        misfit.set_level(k)  # blocks of 16 / 2**k samples in band k (no effect for the other misfits)
        P = volve.Windows(prep, band, device, t_end, records)
        w = broadband_wavelet(model.detach(), prep, x_s, x_r, device)
        np.save(os.path.join(out, 'wavelet_band%d.npy' % k), w)
        src = torch.tensor(w, device=device).view(-1, 1, 1)
        with torch.no_grad():
            d_obs = torch.cat([P(d_all[:, i:i + 1], i) for i in shots], 1)
        sigma = SMOOTH_WAVELENGTHS * GRAD_SMOOTH_V / band[1] / (2 * math.sqrt(2 * math.log(2))) / dx
        optimizer = torch.optim.Adam([{'params': model, 'lr': lr, 'betas': (0.5, 0.99), 'eps': eps}])
        for epoch in range(1, epochs + 1):
            e_loss, e_res, e_ref, e_corr = 0.0, 0.0, 0.0, 0.0
            for j, i in enumerate(shots):
                optimizer.zero_grad()
                if misfit.net is not None:
                    misfit.net.train()
                    misfit.net.zero_grad()
                d_sim = P(propagator(model, dx)(src, x_s[i:i + 1], x_r[i:i + 1], dt), i)
                d_i = d_obs[:, j:j + 1]
                loss = misfit(d_i, d_sim)
                loss.backward()
                if misfit.net_optimizer is not None:
                    misfit.net_optimizer.step()
                with torch.no_grad():
                    g = model.grad.clone()
                    g[water] = 0.0
                    g = gaussian_smooth(g, sigma)
                    g[water] = 0.0
                    g = g * illum
                    model.grad.copy_(g)
                torch.nn.utils.clip_grad_value_(model, 1e3)
                optimizer.step()
                with torch.no_grad():
                    model.data = torch.clamp(model.data, min=VMIN, max=VMAX)
                    model.data = torch.where(~water & (model.data < VMIN_SEDIMENT),
                                             torch.full_like(model.data, VMIN_SEDIMENT), model.data)
                    model.data[water] = volve.WATER_VELOCITY
                    ds = d_sim.detach()
                    e_loss += loss.item()
                    e_res += torch.sum((ds - d_i) ** 2).item()
                    e_ref += torch.sum(d_i ** 2).item()
                    e_corr += (torch.sum(ds * d_i) / (ds.norm() * d_i.norm() + 1e-30)).item()
            row = {'band': k, 'fmax': band[1], 'epoch': epoch, 'loss': e_loss / len(shots), 'residual': e_res / e_ref,
                   'correlation': e_corr / len(shots), 'time_s': time.time() - t_start}
            rows.append(row)
            if verbose:
                print('band %d (%g-%g Hz) epoch %d: loss %.5g residual %.4f correlation %.4f  %.0f s'
                      % (k, band[0], band[1], epoch, row['loss'], row['residual'], row['correlation'], row['time_s']),
                      flush=True)
        np.save(os.path.join(out, 'model_band%d.npy' % k), model.detach().cpu().numpy())
        with open(os.path.join(out, 'metrics.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    np.save(os.path.join(out, 'model_final.npy'), model.detach().cpu().numpy())
    minutes, peak = (time.time() - t_start) / 60, torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump({'minutes': minutes, 'peak_memory_gib': peak}, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    if verbose:
        print('complete in %.1f min, peak GPU memory %.2f GiB' % (minutes, peak))
    return rows


# ----------------------------------------------------------------------------- evaluation: fit to the other shots

def run_key(path):
    """Key of a model in the evaluations: the name of the run for a model_final.npy, or the name of the model."""
    return os.path.basename(os.path.dirname(os.path.abspath(path))) if path.endswith('.npy') else path


def finished(names):
    """Final models of the runs of the field records that have finished, among the names of runs `names`."""
    paths = [os.path.join(RESULTS, 'field', n, 'model_final.npy') for n in names]
    return [p for p in paths if os.path.exists(p)]


def selected_runs():
    """Names of the runs with the default step of each misfit, every seed."""
    return [run_name(m, seed=k) for m in METHODS for k in SEEDS[m]]


def shot_fit(models, out, data='heldout', bands=BANDS, device='cuda'):
    """Fit of each model ('start', 'reference' or the path of a model_final.npy) to the shots of `data`: 'heldout'
    (halfway between the inverted ones, evaluation only) or 'validation' (two shots from them, selection of the step).
    A broadband wavelet is estimated in the model, the records pass through Windows in each band, and the normalized
    correlation at zero lag is computed for every shot. Writes <out>/<data>_summary.json, {band: {key:
    {'correlation_mean', 'by_shot'}}}, keeping the entries already there."""
    os.makedirs(out, exist_ok=True)
    path_out = os.path.join(out, '%s_summary.json' % data)
    summary = json.load(open(path_out)) if os.path.exists(path_out) else {}
    prep = np.load(volve.PREPARED[data])
    dt = float(prep['dt'])
    x_s, x_r = volve.geometry(prep, device)
    d_all = torch.tensor(prep['d_obs'], device=device)
    operators = [volve.Windows(prep, band, device) for band in bands]
    for spec in models:
        sims = simulate(spec, prep, x_s, x_r, device)
        for band, P in zip(bands, operators):
            cs = []
            with torch.no_grad():
                for i, s in enumerate(sims):
                    ds, do = (P(q, i)[:, 0].double().cpu().numpy() for q in (s, d_all[:, i:i + 1]))
                    cs.append(float((ds * do).sum() / (np.linalg.norm(ds) * np.linalg.norm(do) + 1e-30)))
            tag = '%g-%gHz' % band
            summary.setdefault(tag, {})[run_key(spec)] = {'correlation_mean': float(np.mean(cs)), 'by_shot': cs}
            print('%-9s %-24s correlation %.3f' % (tag, run_key(spec), np.mean(cs)), flush=True)
        json.dump(summary, open(path_out, 'w'), indent=1)
    return summary


def simulate(spec, prep, x_s, x_r, device='cuda', shots=None):
    """Records [nt, 1, nrec] of the shots of prep in a model, with the broadband wavelet estimated in it."""
    m = np.where(water_mask(prep), volve.WATER_VELOCITY, volve.load_model(spec))
    m = torch.tensor(m.astype(np.float32), device=device)
    src = torch.tensor(broadband_wavelet(m, prep, x_s, x_r, device), device=device).view(-1, 1, 1)
    with torch.no_grad():
        return [propagator(m, volve.DX)(src, x_s[i:i + 1], x_r[i:i + 1], float(prep['dt']))
                for i in (range(len(x_s)) if shots is None else shots)]


def validation():
    """Correlation of the start and of the runs of the step grids (seed 0) with the validation shots."""
    grid = [run_name(m, lr) for m in METHODS for lr in STEP_GRID[m]]
    shot_fit(['start'] + finished(grid), os.path.join(RESULTS, 'field'), 'validation')


def heldout():
    """Correlation of the start, of the reference and of the runs with the default steps with the held-out shots."""
    shot_fit(['start', 'reference'] + finished(selected_runs()), os.path.join(RESULTS, 'field'))


def gathers(device='cuda'):
    """Records of Fig. 6: the held-out shot whose correlations of the start and of the three runs of seed 0 are the
    closest to their means, observed and simulated, after Windows in 3-10 Hz -> results/volve/gathers.npz."""
    keys = ['start'] + [run_name(m) for m in METHODS]
    fit = json.load(open(os.path.join(RESULTS, 'field', 'heldout_summary.json')))['3-10Hz']
    c = np.array([fit[k]['by_shot'] for k in keys])
    i = int(((c - c.mean(1, keepdims=True)) ** 2).mean(0).argmin())
    prep = np.load(volve.PREPARED['heldout'])
    x_s, x_r = volve.geometry(prep, device)
    P = volve.Windows(prep, BANDS[-1], device)
    view = lambda d: P(d, i)[:, 0].cpu().numpy()
    sims = {k: view(simulate(k if k == 'start' else finished([k])[0], prep, x_s, x_r, device, [i])[0]) for k in keys}
    np.savez(os.path.join(RESULTS, 'gathers.npz'), shot=i, dt=prep['dt'], sx=prep['sx'], gx=prep['gx'][i],
             valid=prep['valid'][i], observed=view(torch.tensor(prep['d_obs'][:, i:i + 1], device=device)), **sims)
    print('held-out shot %d, source at %.2f km, correlations %s' % (i + 1, prep['sx'][i] / 1e3, c[:, i].round(2)))


# ----------------------------------------------------------------------------- evaluation: checks on the arrivals

def start_check(device='cuda'):
    """Lag of the early arrivals simulated in the start behind those of the validation shots in 3-5 Hz, from the best
    correlation of each trace up to 0.4 s, and share of the traces beyond 1.5 km whose lag exceeds 125 ms, half a
    period at 4 Hz -> results/volve/start_check.json."""
    prep = np.load(volve.PREPARED['validation'])
    dt = float(prep['dt'])
    x_s, x_r = volve.geometry(prep, device)
    off = np.abs(prep['gx'] - prep['sx'][:, None])
    P = volve.Windows(prep, BANDS[0], device, reflections=False)
    n, nl = 2 * prep['d_obs'].shape[0], int(.4 / dt)
    lag, use = np.zeros(off.shape), np.zeros(off.shape, bool)
    for i, s in enumerate(simulate('start', prep, x_s, x_r, device)):
        a = P(s, i)[:, 0].cpu().numpy()
        b = P(torch.tensor(prep['d_obs'][:, i:i + 1], device=device), i)[:, 0].cpu().numpy()
        c = np.fft.irfft(np.fft.rfft(a, n, axis=0) * np.conj(np.fft.rfft(b, n, axis=0)), n, axis=0)
        lag[i] = (np.concatenate([c[-nl:], c[:nl + 1]]).argmax(0) - nl) * dt
        use[i] = (np.abs(a).max(0) > 0) & (np.abs(b).max(0) > 0) & prep['valid'][i]
    out = {}
    for lo, hi in ((1500, 3500), (3500, 5500), (5500, 7500), (7500, 9100), (1500, 9100)):
        q = use & (off >= lo) & (off < hi)
        out['%d-%d m' % (lo, hi)] = {'skipped': float((np.abs(lag[q]) > .125).mean()),
                                     'median_lag_ms': float(1e3 * np.median(lag[q])), 'traces': int(q.sum())}
        print('offsets %d-%d m: %.0f%% of %d traces with a lag above 125 ms' % (
            lo, hi, 100 * out['%d-%d m' % (lo, hi)]['skipped'], q.sum()), flush=True)
    json.dump(out, open(os.path.join(RESULTS, 'start_check.json'), 'w'), indent=1)


def reflection_check(device='cuda'):
    """Delay of the deep reflection of the field records (1.7-3 s, offsets of 0.2 to 1.2 km, 3-5 Hz) behind the one
    simulated in the horizontal and in the vertical velocity of the model of 2008, from the mean correlation of the
    traces of every third inverted shot -> results/volve/reflection_check.json."""
    prep = np.load(volve.PREPARED['inverted'])
    dt, nt = float(prep['dt']), prep['d_obs'].shape[0]
    x_s, x_r = volve.geometry(prep, device)
    shots = np.arange(0, len(x_s), 3)
    off, td = np.abs(prep['gx'] - prep['sx'][:, None])[shots], prep['t_direct'][shots]
    t = (np.arange(nt) * dt)[:, None, None]
    rise = lambda q: .5 - .5 * np.cos(np.pi * np.clip(q, 0, 1))
    pre = rise((t - td - .2) / .15)
    w = rise((t - np.maximum(1.7, td + .35 + .12 * off / 1000)) / .15) * rise((3. - t) / .15)
    w = w * (prep['valid'][shots] & (off >= 200) & (off < 1200))
    unit = lambda q: q / (np.sqrt((q ** 2).sum(0)) + 1e-20)
    n, out = int(.3 / dt), {}
    for name, key in (('reference', 'horizontal'), ('cable_v0', 'vertical')):
        sim = torch.cat(simulate(name, prep, x_s, x_r, device, shots), 1).cpu().numpy()
        a, b = (bandpass(q * pre, *BANDS[0], dt) * w for q in (sim, prep['d_obs'][:, shots]))
        live = (a ** 2).sum(0) > 0
        a, b = unit(a[:, live]), unit(b[:, live])
        c = np.fft.irfft((np.fft.rfft(a, 2 * nt, axis=0) * np.conj(np.fft.rfft(b, 2 * nt, axis=0))).mean(1), 2 * nt)
        c = np.concatenate([c[-n:], c[:n + 1]])
        out[key] = {'delay_ms': float(1e3 * dt * (n - c.argmax())), 'correlation': float(c.max())}
        print('observed reflection %.0f ms after the one of the %s velocity of 2008' % (out[key]['delay_ms'], key),
              flush=True)
    json.dump(out, open(os.path.join(RESULTS, 'reflection_check.json'), 'w'), indent=1)


# ----------------------------------------------------------------------------- evaluation: velocities

X_RANGE = (3500., 10500.)         # m, part of the line of the measures
LAYER_DEPTHS = (2400., 3200.)     # m, where the maximum of the mean profile is searched


def measures(model, reference):
    """Measures of a model [nz, nx] against the reference between 3.5 and 10.5 km along the line (m/s and km): RMS of
    the difference smoothed over 500 m at 0.2-2 and 2.3-3.3 km, maximum of the mean profile at 2.4-3.2 km (the
    high-velocity layer) and its depth, RMS departure from the mean profile at 0.2-2 km, and median depth of the
    largest increase of the velocity below 2.3 km (the top of the layer)."""
    x, z = np.arange(volve.NX) * volve.DX, np.arange(volve.NZ) * volve.DX
    cx = (x >= X_RANGE[0]) & (x <= X_RANGE[1])
    rows = lambda a, b: (z >= a) & (z < b)
    smooth = gaussian_filter(model - reference, 500. / 2.3548 / volve.DX)
    rms = lambda q: float(np.sqrt((q ** 2).mean()))
    profile = model[:, cx].mean(1)
    layer, deep = rows(*LAYER_DEPTHS), np.where(rows(2300., 3500.))[0]
    increase = np.gradient(gaussian_filter(model, (1.5, 6)), axis=0)[deep].argmax(0)
    return {'error_shallow': rms(smooth[rows(200., 2000.)][:, cx]),
            'error_layer': rms(smooth[rows(2300., 3300.)][:, cx]),
            'layer_velocity': float(profile[layer].max()),
            'layer_depth_km': float(z[layer][profile[layer].argmax()] / 1e3),
            'lateral_variation': rms((model - profile[:, None])[rows(200., 2000.)][:, cx]),
            'layer_top_km': float(np.median(z[deep][increase][cx]) / 1e3)}


def amplitude_ratio(row):
    """Norm of the simulated over that of the observed records in an epoch, from its residual and correlation."""
    e, c = float(row['residual']), float(row['correlation'])
    return c + math.sqrt(max(c * c - 1 + e, 0))


def models_measures():
    """measures() of the reference, the start, the runs with the default steps and the two inversions of simulated
    records, and amplitude_ratio in the first and last epochs of the first band -> results/volve/measures.json."""
    reference = volve.load_model('reference').astype(float)
    twins = {d: os.path.join(run_dir('proposed', data=d), 'model_final.npy') for d in ('twin_iso', 'twin_vti')}
    paths = {'reference': 'reference', 'start': 'start', **{run_key(p): p for p in finished(selected_runs())},
             **{d: p for d, p in twins.items() if os.path.exists(p)}}
    out = {}
    for key, path in paths.items():
        out[key] = measures(volve.load_model(path).astype(float), reference)
        if path.endswith('.npy'):
            rows = list(csv.DictReader(open(os.path.join(os.path.dirname(path), 'metrics.csv'))))
            out[key]['amplitude_ratio'] = [amplitude_ratio(rows[k]) for k in (0, EPOCHS - 1)]
        print('%-20s layer %.0f m/s from %.2f km, error %.0f (0.2-2 km) and %.0f m/s (2.3-3.3 km), lateral variation '
              '%.0f m/s' % ((key,) + tuple(out[key][k] for k in ('layer_velocity', 'layer_top_km', 'error_shallow',
                                                                 'error_layer', 'lateral_variation'))))
    json.dump(out, open(os.path.join(RESULTS, 'measures.json'), 'w'), indent=1)


def interval_velocities(model=None, interval=250.0):
    """Depths (m) of the levels of the check-shot of well 15/9-19 SR about `interval` m apart, from the first one below
    the seabed (84 m), and its interval velocities (m/s), or those of a model [nz, nx] at the well between the same
    levels, converted to vertical velocity by dividing it by sqrt(1 + 2 epsilon) of the model of 2008. The vertical
    time of the model is integrated in 1 m steps."""
    zc, tc = volve.read_checkshot()
    keep = zc >= 84.0
    zc, tc = zc[keep], tc[keep]
    levels = [0]
    for k in range(1, len(zc)):
        if zc[k] - zc[levels[-1]] >= interval:
            levels.append(k)
    zl, t = zc[levels], tc[levels]
    if model is not None:
        v = vertical_velocity(model)
        zf = np.arange(zl[0], zl[-1] + 1.0, 1.0)
        slow = 1.0 / np.interp(zf, np.arange(volve.NZ) * volve.DX, v)
        t = np.interp(zl, zf, np.concatenate([[0], np.cumsum(0.5 * (slow[1:] + slow[:-1]))]) * 2)
    return zl, 2 * np.diff(zl) / np.diff(t)


def vertical_velocity(model):
    """Column of a model at the well divided by sqrt(1 + 2 epsilon) of the model of 2008."""
    col = int(round(volve.WELL_X / volve.DX))
    return model[:, col] / np.sqrt(1 + 2 * volve.load_model('cable_epsilon').astype(np.float64)[:, col])


EVALUATIONS = {'validation': validation, 'heldout': heldout, 'gathers': gathers, 'start': start_check,
               'reflections': reflection_check, 'measures': models_measures}


def main():
    lines = '\n'.join('  %-12s %s' % (k, ' '.join(f.__doc__.split())) for k, f in EVALUATIONS.items())
    p = argparse.ArgumentParser(description=__doc__ + '\nEvaluations, after the runs:\n' + lines,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('evaluation', nargs='*', help='evaluations to run, in order: ' + ', '.join(EVALUATIONS))
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--start', default='start', help='name in data/volve/models/ or path to a .npy')
    p.add_argument('--data', default='field', choices=list(DATA))
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--eps', type=float, default=None)
    p.add_argument('--max-shots', type=int, default=None, help='test: use this many shots spread along the line')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    p.add_argument('--skip-existing', action='store_true', help='do nothing if the run folder has model_final.npy')
    a = p.parse_args()
    if set(a.evaluation) - set(EVALUATIONS):
        p.error('unknown evaluation: %s' % ' '.join(a.evaluation))
    if a.evaluation:
        for name in a.evaluation:
            EVALUATIONS[name]()
        return
    if not a.method:
        p.error('--method is required for an inversion')
    out = a.out or run_dir(a.method, a.lr, a.seed, a.data)
    if a.skip_existing and os.path.exists(os.path.join(out, 'model_final.npy')):
        print('done:', out)
        return
    run(a.method, a.start, a.lr, a.eps, data=a.data, max_shots=a.max_shots, seed=a.seed, out=out)


if __name__ == '__main__':
    main()

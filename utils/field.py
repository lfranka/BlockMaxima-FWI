"""Full-waveform inversion of the Volve line (utils.volve) with its early arrivals, and the evaluation of the models.

For each stage (band fmin-fmax Hz):
  1. a broadband (2-12 Hz) source wavelet is estimated in the current model by least squares,
     W = sum conj(G) D / sum |G|^2, over the early part (t < |offset| / WAVELET_VELOCITY + WAVELET_WINDOW) of the
     traces closer than WAVELET_OFFSET to the source, for every WAVELET_EVERY-th shot;
  2. observed and modelled records pass through the same operator utils.volve.EarlyArrivals (mute at the direct wave
     in the water, band-pass of the stage, mute GAP s before the direct wave), so only the diving waves and
     refractions that precede the water wave are fitted;
  3. for the corrected misfit, coloured noise matched to the pre-arrival samples of each observed record
     (utils.misfits.noise_model) is muted like the records and added to the modelled record, and both are low-passed
     from fmax to 1.5 fmax;
  4. the model is updated once per shot (Adam restarted at each stage). The gradient of each shot is zeroed in the
     water, smoothed by a Gaussian whose full width at half maximum is one wavelength of GRAD_SMOOTH_V at fmax (400,
     286 and 200 m for 3-5, 3-7 and 3-10 Hz), multiplied by the illumination mask (the receiver spread +- ILLUM_SIDE,
     above ILLUM_DEPTH, cosine tapers of ILLUM_TAPER) and clipped; after the Adam step the velocities are bounded to
     [VMIN, VMAX], kept at or above VMIN_SEDIMENT below the seabed and reset to the water velocity in the water.
The blocks of the proposed misfit shrink from 16 to 8 and 4 samples from one stage to the next. Each shot is
propagated on the part of the model under its spread plus SURVEY_PAD on both sides.

Protocols (PROTOCOLS): 'main' (3-5, 3-7 and 3-10 Hz with 30, 10 and 10 epochs; Table IV and Fig. 5), 'above4hz'
(4-5, 4-6, 4-8 and 4-10 Hz with 8 epochs each, the data below 4 Hz left out; Table IV), 'epochs10' (10 epochs in
each of the three bands: step grids and supplementary variants) and 'offsets' ('epochs10' with a continuation in
offset in the first band).

From a notebook:
    from utils.field import run
    run('proposed', start='vh2008')
From the command line (repository root):
    python -m utils.field --method proposed --start vh2008                    # one inversion (protocol 'main')
    python -m utils.field --method l2 --start lin3500 --protocol epochs10 --lr 10
    python -m utils.field heldout main                                        # evaluations (see --help)

Outputs of a run (in run_dir): config.json, metrics.csv (misfit, normalized residual and correlation with the
inverted shots per epoch), wavelet_stage<k>.npy, model_stage<k>.npy, model_final.npy and summary.json (time of the
inversion and peak GPU memory).
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

import deepwave
from utils import volve
from utils.misfits import CORRECTED, Misfit, noise_model

ORDER = 8
PML = [0, 20, 20, 20, 0, 0]       # free surface on top, 500 m absorbing layers elsewhere
SURVEY_PAD = 1000.0               # m on each side of the spread of a shot
WAVELET_OFFSET = 1500.0           # m
WAVELET_WINDOW = 0.8              # s after the direct arrival
WAVELET_VELOCITY = 1485.6         # m/s, velocity of the direct arrival in the window of the wavelet estimate
WAVELET_EVERY = 10                # every n-th shot enters the wavelet estimate
VMIN, VMAX = 1400.0, 5500.0       # m/s
VMIN_SEDIMENT = 1500.0            # m/s, lower bound below the seabed
CN_SEGMENT = 64                   # samples of the segments of the noise spectrum of the correction (0.256 s at 4 ms)
GRAD_SMOOTH_V = 2000.0            # m/s
SMOOTH_WAVELENGTHS = 1.0          # full width at half maximum of the gradient smoothing, in wavelengths
ILLUM_SIDE, ILLUM_DEPTH, ILLUM_TAPER = 1000.0, 2500.0, 500.0   # m
GAP = 0.15                        # s before the direct wave in the water
ARRIVAL_BAND = (3.0, 10.0)        # Hz, band of the first-break picks
ARRIVAL_THRESHOLD = 0.1           # first break: the envelope reaches this fraction of its maximum in the window
ARRIVAL_BINS = tuple(range(4500, 8501, 500))   # m, offset bins of the traveltime residuals; at shorter offsets
                                                # the first arrivals of the slow models fall in the mute, at
                                                # longer ones only the shots at the ends of the line contribute
BANDS3 = ((3.0, 5.0), (3.0, 7.0), (3.0, 10.0))
PROTOCOLS = {
    'main': dict(bands=BANDS3, epochs=(30, 10, 10), offset_ramp=None),
    'above4hz': dict(bands=((4.0, 5.0), (4.0, 6.0), (4.0, 8.0), (4.0, 10.0)), epochs=8, offset_ramp=None),
    'epochs10': dict(bands=BANDS3, epochs=10, offset_ramp=None),
    # offsets up to 4 km in epochs 1-3 of the first band, up to 6.5 km in epochs 4-6, all from epoch 7
    'offsets': dict(bands=BANDS3, epochs=10, offset_ramp={0: [(1, 4000.0), (4, 6500.0), (7, None)]}),
}
METHODS = ('l2', 'siamesefit', 'proposed', 'proposed_corrected')
# Adam step (m/s) of each misfit: the best mean correlation with the validation shots in 3-10 Hz of the model
# inverted from lin3500 with protocol 'epochs10', over the grid STEP_GRID (half of the smallest step was added when
# the smallest won); eps 1e-8 for L2 and 1e-22 for the others
STEPS = {'l2': 5.0, 'siamesefit': 2.0, 'proposed': 2.0, 'proposed_corrected': 1.0}
STEP_GRID = {'l2': (0.5, 1, 2, 5, 10, 20), 'siamesefit': (0.2, 0.5, 1, 2, 5, 10, 20), 'proposed': (1, 2, 5, 10, 20),
             'proposed_corrected': (0.5, 1, 2, 5, 10, 20)}
OFFSET_BINS = ((1500, 3500), (3500, 5500), (5500, 7500), (7500, 9100))
RESULTS = os.path.join(volve.RESULTS, 'volve')


def default_step(method):
    """(step, eps) of the velocity model."""
    return STEPS[method], 1e-8 if method == 'l2' else 1e-22


def run_dir(method, start, lr=None, protocol='main', seed=0):
    """results/volve/<protocol>/<start>/<method>_lr<step>[_seed<k>]."""
    lr = default_step(method)[0] if lr is None else lr
    return os.path.join(RESULTS, protocol, start, '%s_lr%g' % (method, lr) + ('_seed%d' % seed if seed else ''))


# ----------------------------------------------------------------------------- operators

def gaussian_kernel(sigma, g):
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=g.device, dtype=g.dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return r, k / k.sum()


def gaussian_smooth(g, sigma):
    """2D Gaussian smoothing (separable, reflecting edges) of g [nz, nx], sigma in cells."""
    rx, kx = gaussian_kernel(sigma, g)
    rz, kz = gaussian_kernel(sigma, g)
    h = torch.nn.functional.pad(g[None, None], (rx, rx, 0, 0), mode='reflect')
    h = torch.nn.functional.conv2d(h, kx.view(1, 1, 1, -1))
    h = torch.nn.functional.pad(h, (0, 0, rz, rz), mode='reflect')
    return torch.nn.functional.conv2d(h, kz.view(1, 1, -1, 1))[0, 0]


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

def run(method, start='vh2008', protocol='main', lr=None, eps=None, bands=None, epochs=None, offset_ramp=None,
        max_shots=None, seed=0, out=None, verbose=True):
    """Run one field inversion and return its metrics per epoch.

    Args:
        method: 'l2', 'siamesefit', 'proposed' or 'proposed_corrected'
        start: starting model, a name of utils.volve.STARTS ('vh2008', 'vp2008', 'scale95', 'scale90', 'scale85',
            'lin3500') or a path to a .npy on the grid of the inversion
        protocol: a name of PROTOCOLS, which sets the bands, the epochs per band and the offset continuation
        lr, eps: Adam step (m/s) and eps of the velocity model (default: default_step)
        bands, epochs, offset_ramp: override the protocol; epochs is an int or one value per band; offset_ramp is
            {band: [(first epoch, largest offset in m or None), ...]}
        max_shots: use this many shots spread along the line (tests)
        out: output folder (default: run_dir)

    Returns:
        list of dicts: stage, fmax, max_offset, epoch, loss, residual, correlation, time_s
    """
    assert method in METHODS, method
    lr0, eps0 = default_step(method)
    lr = lr0 if lr is None else lr
    eps = eps0 if eps is None else eps
    prot = PROTOCOLS[protocol]
    bands = bands or prot['bands']
    epochs = prot['epochs'] if epochs is None else epochs
    offset_ramp = prot['offset_ramp'] if offset_ramp is None else offset_ramp
    out = out or run_dir(method, os.path.splitext(os.path.basename(start))[0], lr, protocol, seed)
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')

    prep = np.load(volve.PREPARED['inverted'])
    dt, dx = float(prep['dt']), volve.DX
    shots = np.arange(len(prep['sx']))
    if max_shots:
        shots = np.linspace(0, len(shots) - 1, max_shots).round().astype(int)
    x_s, x_r = volve.geometry(prep, device)
    d_all = torch.tensor(prep['d_obs'], device=device)
    water = torch.tensor(water_mask(prep), device=device)
    vp0 = volve.starting_model(start).astype(np.float32)
    model = torch.nn.Parameter(torch.tensor(vp0, device=device))

    misfit = Misfit(method, device)
    misfit.dt = dt
    json.dump(dict(method=method, start=start, protocol=protocol, lr=lr, eps=eps, bands=bands, epochs=epochs, gap=GAP,
                   pre_gap=volve.PRE_GAP, mute_taper=volve.MUTE_TAPER, wavelet_band=volve.WAVELET_BAND, vmin=VMIN,
                   vmax=VMAX, vmin_sediment=VMIN_SEDIMENT, grad_smooth_v=GRAD_SMOOTH_V,
                   smooth_wavelengths=SMOOTH_WAVELENGTHS, illumination=[ILLUM_SIDE, ILLUM_DEPTH, ILLUM_TAPER],
                   offset_ramp={str(k): v for k, v in (offset_ramp or {}).items()},
                   cn_segment=CN_SEGMENT if method in CORRECTED else None, max_shots=max_shots, seed=seed,
                   shots=len(shots), dt=dt, dx=dx),
              open(os.path.join(out, 'config.json'), 'w'), indent=1)
    shots_t = torch.as_tensor(shots, device=device)
    off_t = torch.tensor(np.abs(prep['gx'] - prep['sx'][:, None]), dtype=torch.float32, device=device)
    illum = torch.tensor(illumination_mask(prep), device=device)
    rows, t_start = [], time.time()
    for k, band in enumerate(bands):
        misfit.set_level(k)  # blocks of 16 / 2**k samples in band k (no effect for the other misfits)
        P = volve.EarlyArrivals(prep, band, GAP, device)
        w = broadband_wavelet(model.detach(), prep, x_s, x_r, device)
        np.save(os.path.join(out, 'wavelet_stage%d.npy' % k), w)
        src = torch.tensor(w, device=device).view(-1, 1, 1)
        with torch.no_grad():
            d_obs = torch.cat([P(d_all[:, i:i + 1], i) for i in shots], 1)
        noise = None
        if method in CORRECTED:
            misfit.lp_band = (band[1], 1.5 * band[1])
            noise, cn_mask, st = noise_model(d_obs, x_s[shots_t], x_r[shots_t], src, VMAX, dt=dt, segment=CN_SEGMENT)
            noise = noise * P.m_gap[:, shots_t]
            stds = np.array([q['std'] for q in st])
            if verbose:
                print('stage %d noise model: std %.4g (%.4g-%.4g), %.1f%% noise-only samples'
                      % (k, stds.mean(), stds.min(), stds.max(), 100 * cn_mask.float().mean().item()), flush=True)
        ramp = (offset_ramp or {}).get(k)
        sigma = SMOOTH_WAVELENGTHS * GRAD_SMOOTH_V / band[1] / (2 * math.sqrt(2 * math.log(2))) / dx
        optimizer = torch.optim.Adam([{'params': model, 'lr': lr, 'betas': (0.5, 0.99), 'eps': eps}])
        for epoch in range(1, (epochs[k] if isinstance(epochs, (list, tuple)) else epochs) + 1):
            e_loss, e_res, e_ref, e_corr = 0.0, 0.0, 0.0, 0.0
            max_off = None
            for e0, mo in (ramp or []):
                if epoch >= e0:
                    max_off = mo
            for j, i in enumerate(shots):
                optimizer.zero_grad()
                if misfit.net is not None:
                    misfit.net.train()
                    misfit.net.zero_grad()
                d_sim = P(propagator(model, dx)(src, x_s[i:i + 1], x_r[i:i + 1], dt), i)
                d_i = d_obs[:, j:j + 1]
                n_i = noise[:, j:j + 1] if noise is not None else None
                if max_off:
                    keep = (off_t[i] <= max_off).float().view(1, 1, -1)
                    d_sim, d_i = d_sim * keep, d_i * keep
                    n_i = n_i * keep if n_i is not None else None
                loss = misfit(d_i, d_sim, noise=n_i) if n_i is not None else misfit(d_i, d_sim)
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
            row = {'stage': k, 'fmax': band[1], 'max_offset': max_off or 0, 'epoch': epoch, 'loss': e_loss / len(shots),
                   'residual': e_res / e_ref, 'correlation': e_corr / len(shots), 'time_s': time.time() - t_start}
            rows.append(row)
            if verbose:
                print('stage %d (%g-%g Hz) epoch %d: loss %.5g residual %.4f correlation %.4f  %.0f s'
                      % (k, band[0], band[1], epoch, row['loss'], row['residual'], row['correlation'], row['time_s']),
                      flush=True)
        np.save(os.path.join(out, 'model_stage%d.npy' % k), model.detach().cpu().numpy())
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


# ----------------------------------------------------------------------------- evaluation

def run_key(path):
    """Key of a model in the evaluation summaries: <start>/<method>_lr<step>[_seed<k>] for the model_final.npy of a
    run, or the name of a starting model."""
    if path in volve.STARTS:
        return path
    return '/'.join(os.path.normpath(os.path.dirname(path)).split(os.sep)[-2:])


def protocol_runs(protocol):
    """Final models of the finished runs of a protocol with the default step of their misfit (the other steps of the
    grids are evaluated on the validation shots only)."""
    out = []
    for path in sorted(glob.glob(os.path.join(RESULTS, protocol, '*', '*', 'model_final.npy'))):
        method, rest = os.path.basename(os.path.dirname(path)).rsplit('_lr', 1)
        if method in STEPS and float(rest.split('_seed')[0]) == STEPS[method]:
            out.append(path)
    return out


def shot_fit(models, out, data='heldout', bands=BANDS3, device='cuda'):
    """Fit of each model (a name of utils.volve.STARTS or the path of a model_final.npy) to the shots of `data`:
    'heldout' (halfway between the inverted ones, evaluation only) or 'validation' (two shots from them, selection of
    the step). A broadband wavelet is estimated in the model, the records pass through EarlyArrivals of each band, and
    the correlation is averaged over the shots (correlation_mean) and taken over all traces of each offset bin
    (by_offset). Writes <out>/<data>_summary.json, {band: {key: ...}}, keeping the entries already there."""
    os.makedirs(out, exist_ok=True)
    path_out = os.path.join(out, '%s_summary.json' % data)
    summary = json.load(open(path_out)) if os.path.exists(path_out) else {}
    prep = np.load(volve.PREPARED[data])
    dt = float(prep['dt'])
    x_s, x_r = volve.geometry(prep, device)
    off = np.abs(prep['gx'] - prep['sx'][:, None])
    d_all = torch.tensor(prep['d_obs'], device=device)
    for spec in models:
        name = run_key(spec)
        m = torch.tensor(volve.starting_model(spec).astype(np.float64).astype(np.float32), device=device)
        src = torch.tensor(broadband_wavelet(m, prep, x_s, x_r, device), device=device).view(-1, 1, 1)
        with torch.no_grad():
            sims = [propagator(m, volve.DX)(src, x_s[i:i + 1], x_r[i:i + 1], dt) for i in range(len(off))]
        for band in bands:
            P = volve.EarlyArrivals(prep, band, GAP, device)
            cs, num, n1, n2 = [], np.zeros(len(OFFSET_BINS)), np.zeros(len(OFFSET_BINS)), np.zeros(len(OFFSET_BINS))
            with torch.no_grad():
                for i, s_ in enumerate(sims):
                    ds = P(s_, i)[:, 0].double().cpu().numpy()
                    do = P(d_all[:, i:i + 1], i)[:, 0].double().cpu().numpy()
                    cs.append((ds * do).sum() / (np.linalg.norm(ds) * np.linalg.norm(do) + 1e-30))
                    for k, b in enumerate(OFFSET_BINS):
                        s = (off[i] >= b[0]) & (off[i] < b[1])
                        num[k] += (ds[:, s] * do[:, s]).sum()
                        n1[k] += (ds[:, s] ** 2).sum()
                        n2[k] += (do[:, s] ** 2).sum()
            tag = '%g-%gHz' % band
            summary.setdefault(tag, {})[name] = {
                'correlation_mean': float(np.mean(cs)),
                'by_offset': {'%d-%d m' % b: float(num[k] / np.sqrt(n1[k] * n2[k] + 1e-30))
                              for k, b in enumerate(OFFSET_BINS)}}
            print('%-9s %-36s correlation %.3f' % (tag, name, np.mean(cs)), flush=True)
        json.dump(summary, open(path_out, 'w'), indent=1)
    return summary


def twt_error(model, param, depth=2000.0, interval=250.0):
    """Two-way time (s) of a model minus that of the check-shot of well 15/9-19 SR, at the level of the check-shot
    closest to `depth` (2.06 km). The model is converted to vertical velocity by dividing it by sqrt(1 + 2 param),
    param the epsilon or the delta of the 2008 model, in its column at the well; the check-shot is taken at levels
    about `interval` m apart from its first level below the seabed, and the time of the model is integrated over 1 m
    steps between them."""
    zc, tc = volve.read_checkshot()
    keep = zc >= 84.0
    zc, tc = zc[keep], tc[keep]
    levels = [0]
    for k in range(1, len(zc)):
        if zc[k] - zc[levels[-1]] >= interval:
            levels.append(k)
    zl, tl = zc[levels], tc[levels]
    col = int(round(volve.WELL_X / volve.DX))
    v = np.asarray(model, np.float64)[:, col] / np.sqrt(1 + 2 * np.asarray(param, np.float64)[:, col])
    zf = np.arange(zl[0], zl[-1] + 1.0, 1.0)
    slow = 1.0 / np.interp(zf, np.arange(volve.NZ) * volve.DX, v)
    tf = np.concatenate([[0], np.cumsum(0.5 * (slow[1:] + slow[:-1]))]) * 2   # two-way, 1 m steps
    t_lev = np.interp(zl, zf, tf)
    k = 1 + int(np.argmin(np.abs(zl[1:] - depth)))
    return float((t_lev[k] - t_lev[0]) - (tl[k] - tl[0]))


def well(models, out):
    """Two-way time errors (ms) at 2.06 km and at 1.03 km (the first level of the check-shot below 84 m) of each
    model against the check-shot, with the epsilon and with the delta conversion (twt_error). Writes
    <out>/checkshot_summary.json, {key: {'epsilon_ms', 'delta_ms', 'epsilon_1km_ms', 'delta_1km_ms'}}, keeping the
    entries already there."""
    os.makedirs(out, exist_ok=True)
    path_out = os.path.join(out, 'checkshot_summary.json')
    summary = json.load(open(path_out)) if os.path.exists(path_out) else {}
    eps = np.load(os.path.join(volve.MODELS_DIR, 'eps2008.npy'))
    dlt = np.load(os.path.join(volve.MODELS_DIR, 'delta2008.npy'))
    for spec in models:
        m = volve.starting_model(spec).astype(np.float64)
        e = summary[run_key(spec)] = {'epsilon_ms': 1000 * twt_error(m, eps), 'delta_ms': 1000 * twt_error(m, dlt),
                                      'epsilon_1km_ms': 1000 * twt_error(m, eps, 1000.0),
                                      'delta_1km_ms': 1000 * twt_error(m, dlt, 1000.0)}
        print('%-36s two-way time error at 1.03 / 2.06 km: %+.0f / %+.0f ms (epsilon), %+.0f / %+.0f ms (delta)'
              % (run_key(spec), e['epsilon_1km_ms'], e['epsilon_ms'], e['delta_1km_ms'], e['delta_ms']), flush=True)
    json.dump(summary, open(path_out, 'w'), indent=1)
    return summary


def first_breaks(d, prep, P, shot):
    """First-break times (s) of the traces of one shot, d [nt, 1, nrec]: the first sample at which the envelope of
    P d (EarlyArrivals in ARRIVAL_BAND, muted GAP s before the direct wave) reaches ARRIVAL_THRESHOLD of its maximum
    before the mute; -1 on flagged traces. The same picker is applied to observed and simulated records."""
    from scipy.signal import hilbert
    dt = float(prep['dt'])
    x = P(d, shot)[:, 0].double().cpu().numpy()
    nt = x.shape[0]
    env = np.abs(hilbert(x, N=2 * nt, axis=0))[:nt]          # zero padding: no wrap-around of the late arrivals
    i_end = np.floor((prep['t_direct'][shot] - GAP - volve.MUTE_TAPER) / dt).astype(int)
    t = np.full(x.shape[1], -1.0)
    for r in range(x.shape[1]):
        if prep['valid'][shot, r] and i_end[r] > 0:
            e = env[:i_end[r] + 1, r]
            if e.max() > 0:
                t[r] = np.argmax(e >= ARRIVAL_THRESHOLD * e.max()) * dt
    return t


def arrival_stats(res, ok, off):
    """Median and quartiles of the residuals res [shot, receiver] (ms) over the traces ok, in the offset bins
    ARRIVAL_BINS of the offsets off (m); bins with fewer than 10 traces are left out."""
    bins = np.asarray(ARRIVAL_BINS, float)
    k_bin = np.digitize(off, bins) - 1
    stats = {'offset_m': [], 'median_ms': [], 'q25_ms': [], 'q75_ms': [], 'traces': []}
    for b in range(len(bins) - 1):
        sel = ok & (k_bin == b)
        if sel.sum() < 10:
            continue
        q25, q50, q75 = np.percentile(res[sel], [25, 50, 75])
        for key, v in zip(stats, (0.5 * (bins[b] + bins[b + 1]), q50, q25, q75, int(sel.sum()))):
            stats[key].append(float(v) if key != 'traces' else v)
    return stats


def first_arrivals(models, out, data='heldout', device='cuda'):
    """Traveltime residuals of the first arrivals of each model (a name of utils.volve.STARTS or the path of a
    model_final.npy): first break of the simulated record minus that of the observed record (first_breaks), trace by
    trace, positive when the model is slow, and their quartiles in the offset bins ARRIVAL_BINS. The simulated
    records use the broadband wavelet estimated in the model, as in shot_fit. Writes
    <out>/first_arrivals_summary.json, {key: {'offset_m', 'median_ms', 'q25_ms', 'q75_ms', 'traces'}} (one value
    per bin, centre of the bin in offset_m), keeping the entries already there, and the picks of every trace in
    <out>/first_arrivals_picks.npz (t_obs [shot, receiver] and one array per key, in s; not in the results archive,
    as they come from the field data)."""
    os.makedirs(out, exist_ok=True)
    path_out = os.path.join(out, 'first_arrivals_summary.json')
    summary = json.load(open(path_out)) if os.path.exists(path_out) else {}
    prep = np.load(volve.PREPARED[data])
    dt = float(prep['dt'])
    x_s, x_r = volve.geometry(prep, device)
    off = np.abs(prep['gx'] - prep['sx'][:, None])
    d_all = torch.tensor(prep['d_obs'], device=device)
    P = volve.EarlyArrivals(prep, ARRIVAL_BAND, GAP, device)
    with torch.no_grad():
        t_obs = np.array([first_breaks(d_all[:, i:i + 1], prep, P, i) for i in range(len(off))])
    path_picks = os.path.join(out, 'first_arrivals_picks.npz')
    picks = dict(np.load(path_picks)) if os.path.exists(path_picks) else {}
    picks['t_obs'] = t_obs
    for spec in models:
        name = run_key(spec)
        m = torch.tensor(volve.starting_model(spec).astype(np.float64).astype(np.float32), device=device)
        src = torch.tensor(broadband_wavelet(m, prep, x_s, x_r, device), device=device).view(-1, 1, 1)
        with torch.no_grad():
            t_sim = np.array([first_breaks(propagator(m, volve.DX)(src, x_s[i:i + 1], x_r[i:i + 1], dt), prep, P, i)
                              for i in range(len(off))])
        res = 1000 * (t_sim - t_obs)
        ok = (t_obs >= 0) & (t_sim >= 0)
        summary[name] = stats = arrival_stats(res, ok, off)
        print('%-36s median first-arrival residual %s ms' % (name, ' '.join('%+.0f' % v for v in stats['median_ms'])),
              flush=True)
        json.dump(summary, open(path_out, 'w'), indent=1)
        picks[name] = t_sim
        np.savez(path_picks, **picks)
    return summary


EVALUATIONS = """
Evaluations (positional arguments, after the runs):
    python -m utils.field heldout <protocol>      fit to the held-out shots of every finished run of the protocol
    python -m utils.field heldout starts          fit of the starting models to the held-out shots
    python -m utils.field validation              fit to the validation shots of the step grids (lin3500, epochs10)
    python -m utils.field well <protocol>|starts  two-way time errors at well 15/9-19 SR
    python -m utils.field arrivals <protocol>|starts  first-arrival traveltime residuals on the held-out shots
"""


def main():
    p = argparse.ArgumentParser(description=__doc__ + EVALUATIONS, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('evaluation', nargs='*', help='heldout|well|arrivals <protocol>|starts, or validation')
    p.add_argument('--method', choices=list(METHODS))
    p.add_argument('--start', default='vh2008', help='name of utils.volve.STARTS or path to a .npy')
    p.add_argument('--protocol', default='main', choices=list(PROTOCOLS))
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--eps', type=float, default=None)
    p.add_argument('--max-shots', type=int, default=None, help='test: use this many shots spread along the line')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    p.add_argument('--skip-existing', action='store_true', help='do nothing if the run folder has model_final.npy')
    a = p.parse_args()
    if a.evaluation:
        kind, target = a.evaluation[0], (a.evaluation[1:] or [None])[0]
        if kind == 'validation':
            models = [m for m in sorted(glob.glob(os.path.join(RESULTS, 'epochs10', 'lin3500', '*', 'model_final.npy')))
                      if '_seed' not in m]
            shot_fit(models, os.path.join(RESULTS, 'epochs10'), data='validation')
        elif kind in ('heldout', 'well', 'arrivals') and target:
            models = list(volve.STARTS) if target == 'starts' else protocol_runs(target)
            out = os.path.join(RESULTS, target)
            if kind == 'heldout':
                shot_fit(models, out)
            elif kind == 'well':
                well(models, out)
            else:
                first_arrivals(models, out)
        else:
            p.error('unknown evaluation: %s' % ' '.join(a.evaluation))
        return
    if not a.method:
        p.error('--method is required for an inversion')
    lr = default_step(a.method)[0] if a.lr is None else a.lr
    out = a.out or run_dir(a.method, os.path.splitext(os.path.basename(a.start))[0], lr, a.protocol, a.seed)
    if a.skip_existing and os.path.exists(os.path.join(out, 'model_final.npy')):
        print('done:', out)
        return
    run(a.method, a.start, a.protocol, a.lr, a.eps, max_shots=a.max_shots, seed=a.seed, out=out)


if __name__ == '__main__':
    main()

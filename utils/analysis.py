"""Analyses of the article on the Marmousi2 model (linear initial model, filters of seed 0); time_shift, gradients and
siamese also run on the Overthrust model and for other seeds (--model, --seeds), for the supplementary material.

  time_shift  each observed record against itself shifted in time (shots SHIFT_SHOTS), for the operator with fixed
              blocks of 16, 8 and 4 samples (B16, B8, B4), L2 and SiameseFit with its network at the first and last
              epochs of its own inversion (SF@0, SF@300 on the Marmousi2 model)
  gradients   gradients (30 shots) of B16, B8, B4 and L2 along the inversion of the proposed misfit (checkpoints every
              GRAD_EVERY epochs), with the amplitude spectrum of their adjoint sources
  siamese     the same along the inversion of SiameseFit, for SiameseFit (its model and network at each epoch of
              SIAMESE_EPOCHS), B16, B8 and B4
  datadomain  lag of the early arrivals between the traces simulated in the initial and final models and the observed
              traces (escape from cycle skipping seen in the data)
  method      one shot of the initial model through the proposed misfit (figures of the Method section)
  w2awi       check of the W2 and AWI code against independent references, and the two misfits along the straight
              line from the smooth initial model to the true model

The analyses read the runs of utils.fwi (seed 0, default steps): time_shift and siamese need the checkpoints of
SiameseFit, gradients those of the proposed misfit, datadomain the final models of L2, multiscale L2, MPBAE, SiameseFit
and the proposed misfit, w2awi the runs from the smooth initial model (L2, the proposed misfit, W2 and AWI at 5 m/s).
Outputs in results/analysis. From the command line (repository root):
    python -m utils.analysis time_shift gradients siamese datadomain method w2awi [--device cuda]
    python -m utils.analysis time_shift gradients siamese --model over --seeds 0 1 2
Outputs of the Marmousi2 model are named <analysis>_seed<k>.npz, those of the Overthrust <analysis>_over_seed<k>.npz.
On the GPU, the max-pooling gradients are not bit-reproducible; the article used the CPU for the first three.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.signal.windows import tukey

import deepwave
from utils import protocol
from utils.fwi import run_dir
from utils.misfits import AWI_DAMP, W2_EXP, Misfit, awi_loss, to_image, w2_loss
from utils.utils import createdata

MODEL = 'marm'
OUT = os.path.join(protocol.RESULTS, 'analysis')
BLOCKS = {'B16': 'filters32_b16', 'B8': 'filters32_b8', 'B4': 'filters32_b4'}
SHIFT_SHOTS = (0, 15, 29)
MAX_SHIFT, SHIFT_STEP = 0.5, 2     # largest time shift (s) and its step (samples)
GRAD_EVERY = 20
SIAMESE_EPOCHS = (0, 10, 50, 100, 150, 200, 250, 300)


def epochs_of_model():
    return protocol.MODELS[MODEL]['epochs']


def tag(seed):
    """Suffix of the output files: seed<k> on the Marmousi2 model, <model>_seed<k> on the others."""
    return ('' if MODEL == 'marm' else MODEL + '_') + 'seed%d' % seed


def block_misfits(seed, device):
    """B16, B8, B4 (filters of the seed, drawn as in utils.fwi.run) and L2."""
    out = {}
    for label, method in BLOCKS.items():
        torch.manual_seed(seed)
        out[label] = Misfit(method, device)
    out['L2'] = Misfit('l2', device)
    return out


def checkpoint(method, seed, epoch, device):
    return torch.load(os.path.join(run_dir(MODEL, 'linear', method, seed), 'ckpt_epoch%04d.pt' % epoch),
                      map_location=device)


def siamese_misfit(seed, epoch, device):
    """SiameseFit with the network of one epoch of its inversion, and the velocity model of that epoch."""
    ckpt = checkpoint('siamesefit', seed, epoch, device)
    f = Misfit('siamesefit', device)
    f.net.load_state_dict(ckpt['net'])
    f.net.eval()
    return f, ckpt['model'].to(device)


def initial_model(s):
    m = s['model'].detach().clone()
    m[:protocol.MODELS[MODEL]['water_rows']] = protocol.WATER_VELOCITY
    return m


def propagate(m, s, shots):
    prop = deepwave.scalar.Propagator({'vp': m}, protocol.DX, protocol.PML_WIDTH, protocol.ORDER, None)
    return prop(s['source'].repeat(1, len(shots), 1), s['x_s'][list(shots)], s['x_r'][list(shots)], protocol.DT)


def shift(d, n):
    out = torch.zeros_like(d)
    if n > 0:
        out[n:] = d[:-n]
    elif n < 0:
        out[:n] = d[-n:]
    else:
        out = d.clone()
    return out


def time_shift(s, device, seed=0):
    misfits = block_misfits(seed, device)
    for e in (0, epochs_of_model()):
        misfits['SF@%d' % e] = siamese_misfit(seed, e, device)[0]
    labels = list(misfits)
    n_max = int(round(MAX_SHIFT / protocol.DT))
    shifts = np.arange(-n_max, n_max + 1, SHIFT_STEP)
    j_shift = np.zeros((len(labels), len(shifts)))
    with torch.no_grad():
        for i, n in enumerate(shifts):
            for shot in SHIFT_SHOTS:
                obs = s['d_obs'][:, shot:shot + 1]
                sim = shift(obs, int(n))
                for k, label in enumerate(labels):
                    j_shift[k, i] += misfits[label](obs, sim).item()
    np.savez(os.path.join(OUT, 'time_shift_%s.npz' % tag(seed)), labels=np.array(labels),
             shifts=shifts * protocol.DT, j_shift=j_shift, shift_shots=np.array(SHIFT_SHOTS))


def gradients_at(m0, misfits, s, shots):
    """Gradient of each misfit (summed over the shots, water zeroed), mean amplitude spectrum of its adjoint sources
    (over traces and shots) and the misfit values."""
    labels = list(misfits)
    m = m0.detach().clone().requires_grad_(True)
    grads = {k: torch.zeros_like(m) for k in labels}
    spec = np.zeros((len(labels), s['d_obs'].shape[0] // 2 + 1))
    loss_sum = np.zeros(len(labels))
    for shot in shots:
        d_sim = propagate(m, s, (shot,))
        d_obs = s['d_obs'][:, shot:shot + 1]
        for k, label in enumerate(labels):
            f = misfits[label]
            if f.net is not None:
                f.net.zero_grad()
            loss = f(d_obs, d_sim)
            g_m, g_d = torch.autograd.grad(loss, [m, d_sim], retain_graph=True)
            grads[label] += g_m
            loss_sum[k] += loss.item()
            a = g_d.detach()[:, 0, :].cpu().double().numpy()  # [nt, nrec]
            spec[k] += np.abs(np.fft.rfft(a, axis=0)).mean(1)
        del d_sim
    out = {k: v.detach().cpu().numpy() for k, v in grads.items()}
    for v in out.values():
        v[:protocol.MODELS[MODEL]['water_rows']] = 0.0
    return out, spec / len(shots), loss_sum


def trajectory(s, device, siamese, seed=0):
    """Gradients along the inversion of the proposed misfit (siamese=False) or of SiameseFit (siamese=True)."""
    shots = list(range(protocol.NUM_SHOTS))
    blocks = block_misfits(seed, device)
    if siamese:
        epochs, name = tuple(e for e in SIAMESE_EPOCHS if e <= epochs_of_model()), 'siamese'
        blocks.pop('L2')
    else:
        epochs, name = tuple(range(0, epochs_of_model() + 1, GRAD_EVERY)), 'gradients'
    res = {'grads': [], 'spec': [], 'loss': [], 'models': []}
    labels = None
    for e in epochs:
        if siamese:
            sf, m = siamese_misfit(seed, e, device)
            misfits = dict(SF=sf, **blocks)
        else:
            m = initial_model(s) if e == 0 else checkpoint('proposed', seed, e, device)['model'].to(device)
            misfits = blocks
        labels = list(misfits)
        g, spec, loss = gradients_at(m, misfits, s, shots)
        res['grads'].append(np.stack([g[k] for k in labels]).astype(np.float32))
        res['spec'].append(spec)
        res['loss'].append(loss)
        res['models'].append(m.cpu().numpy().astype(np.float32))
        print('%s, epoch %d' % (name, e), flush=True)
    np.savez(os.path.join(OUT, '%s_%s.npz' % (name, tag(seed))), labels=np.array(labels), epochs=np.array(epochs),
             grads=np.stack(res['grads']), spec=np.stack(res['spec']), loss=np.stack(res['loss']),
             models=np.stack(res['models']), model_true=s['model_true'].cpu().numpy(),
             freqs=np.fft.rfftfreq(s['d_obs'].shape[0], protocol.DT), shots=np.array(shots))


# ----------------------------------------------------------------------------- data domain

PRE, POST, GAP, MAX_LAG = 0.1, 0.4, 0.1, 0.5   # s
HALF_PERIOD = 0.5 / protocol.PEAK_FREQ
PICK = 0.02           # first break: first sample above this fraction of the trace maximum (noise-free data)
OVERLAY_SHOT = 7
DD_RUNS = (('l2', 'l2', False), ('mpbaep', 'mpbaep', False), ('siamesefit', 'siamesefit', False),
           ('proposed', 'proposed', False), ('l2_ms', 'l2', True))


def simulate(m, s, device):
    out = []
    with torch.no_grad():
        prop = deepwave.scalar.Propagator({'vp': m.to(device)}, protocol.DX, protocol.PML_WIDTH, protocol.ORDER, None)
        for it in range(protocol.NUM_SHOTS):
            d = prop(s['source'].to(device), s['x_s'][it:it + 1].to(device), s['x_r'][it:it + 1].to(device),
                     protocol.DT)
            out.append(d[:, 0].cpu().numpy())
    return np.stack(out, 1)   # nt x shots x receivers


def lags(obs, sim, a, b, dt):
    """Lag (s) and correlation of the simulated traces against the observed windows [a, b] (samples)."""
    ml = int(round(MAX_LAG / dt))
    nt = obs.shape[0]
    lag, corr = np.zeros(obs.shape[1]), np.zeros(obs.shape[1])
    for r in range(obs.shape[1]):
        w = tukey(b[r] - a[r], 0.3)
        o = obs[a[r]:b[r], r] * w
        best, bl = -2.0, 0
        for k in range(-ml, ml + 1):
            if a[r] + k < 0 or b[r] + k > nt:
                continue
            seg = sim[a[r] + k:b[r] + k, r] * w
            c = np.dot(o, seg) / (np.linalg.norm(o) * np.linalg.norm(seg) + 1e-30)
            if c > best:
                best, bl = c, k
        lag[r], corr[r] = bl * dt, best
    return lag, corr


def datadomain(device):
    """On each observed trace the first break is picked where the absolute amplitude first exceeds PICK of its
    maximum; only traces whose window [first break - PRE, first break + POST] ends at least GAP before the direct wave
    in the water are used, so the window holds the diving and refracted waves alone. The windowed observed trace is
    cross-correlated with the simulated trace at lags up to MAX_LAG; a trace is cycle-skipped when |lag| exceeds half
    the period at the peak frequency of the source."""
    s = protocol.setup(MODEL, 'linear', torch.device('cpu'))
    dt = protocol.DT
    obs = s['d_obs'].cpu().numpy().astype(np.float64)
    nt, ns, nr = obs.shape
    sx = s['x_s'][:, 0, 1].cpu().numpy()
    rx = s['x_r'][:, :, 1].cpu().numpy()
    amp = np.abs(obs)
    models = {'initial': initial_model(s).cpu()}
    for name, method, ms in DD_RUNS:
        run = run_dir(MODEL, 'linear', method, 0, multiscale=ms)
        models[name] = torch.from_numpy(np.load(os.path.join(run, 'model_final.npy')).astype(np.float32))
    shot_i, rec_i, off, a, b = [], [], [], [], []
    for i in range(ns):
        o = np.abs(rx[i] - sx[i])
        for r in range(nr):
            e = amp[:, i, r]
            k = int(np.argmax(e > PICK * e.max()))
            t_fb = k * dt
            if t_fb + POST <= min(o[r] / protocol.WATER_VELOCITY - GAP, (nt - 1) * dt) and t_fb - PRE > 0:
                shot_i.append(i), rec_i.append(r), off.append(o[r])
                a.append(int(round((t_fb - PRE) / dt))), b.append(int(round((t_fb + POST) / dt)))
    shot_i, rec_i, off, a, b = (np.array(v) for v in (shot_i, rec_i, off, a, b))
    res = {'shot': shot_i, 'receiver': rec_i, 'offset': off, 'win_start': a * dt, 'win_end': b * dt,
           'dt': dt, 'half_period': HALF_PERIOD, 'overlay_shot': OVERLAY_SHOT, 'sx': sx, 'rx': rx,
           'obs_overlay': obs[:, OVERLAY_SHOT].astype(np.float32)}
    obs_sel = obs[:, shot_i, rec_i]
    for name, m in models.items():
        sim = simulate(m, s, device).astype(np.float64)
        lag, corr = lags(obs_sel, sim[:, shot_i, rec_i], a, b, dt)
        res['lag_' + name], res['corr_' + name] = lag, corr
        res['sim_overlay_' + name] = sim[:, OVERLAY_SHOT].astype(np.float32)
        print('%-10s cycle-skipped traces (|lag| > %.0f ms): %.2f' % (name, 1e3 * HALF_PERIOD,
                                                                      np.mean(np.abs(lag) > HALF_PERIOD)), flush=True)
    np.savez(os.path.join(OUT, 'datadomain.npz'), models=np.array(list(models)), **res)


# ----------------------------------------------------------------------------- Method section

METHOD_SHOT = 15


def method_shot(device, seed=0):
    """Observed and simulated records of the middle shot in the linear initial model, filters of the proposed misfit
    (seed 0), misfit with blocks of 16 samples, adjoint source and gradient."""
    torch.manual_seed(seed)  # as utils.fwi.run: seed, data, then the misfit
    s = protocol.setup(MODEL, 'linear', device)
    i = slice(METHOD_SHOT, METHOD_SHOT + 1)
    m = initial_model(s).requires_grad_(True)
    d_obs = s['d_obs'][:, i]
    misfit = Misfit('proposed', device)
    prop = deepwave.scalar.Propagator({'vp': m}, protocol.DX, protocol.PML_WIDTH, protocol.ORDER, None)
    d_sim = prop(s['source'], s['x_s'][i], s['x_r'][i], protocol.DT)
    d_sim.retain_grad()
    loss = misfit(d_obs, d_sim)
    loss.backward()
    grad = m.grad.cpu().numpy()
    grad[:protocol.MODELS[MODEL]['water_rows']] = 0.0  # the water is kept fixed
    conv = misfit.encoder[0]
    np.savez(os.path.join(OUT, 'method_shot.npz'), d_obs=d_obs.cpu().numpy(), d_sim=d_sim.detach().cpu().numpy(),
             x_r=s['x_r'][i].cpu().numpy(), model=m.detach().cpu().numpy(), adjoint=d_sim.grad.cpu().numpy(),
             grad=grad, J=loss.item(), weight=conv.weight.detach().cpu().numpy(), bias=conv.bias.detach().cpu().numpy())


# ----------------------------------------------------------------------------- check of W2 and AWI

DT, NT = 0.003, 2000
W2AWI_RUNS = (('l2', None), ('proposed', None), ('w2', 5.0), ('w2', 10.0), ('awi', 5.0), ('awi', 10.0),
              ('envelope', 2.5))


def ricker(t, t0, f=5.0):
    a = (np.pi * f * (t - t0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def img(traces):
    """[R, T] numpy -> [1, 1, T, R] torch float64."""
    return torch.tensor(np.asarray(traces).T[None, None], dtype=torch.float64)


def w2_reference(s, o, n_u=200001):
    """Numpy W2^2 of one trace pair from the quantile functions, W2^2 = int_0^1 (F^-1(u) - G^-1(u))^2 du, with the
    exponential transform and time axis of misfits.w2_loss (independent of its code)."""
    a = max(np.abs(s).max(), np.abs(o).max()) + 1e-30
    p, q = np.exp(W2_EXP * s / a), np.exp(W2_EXP * o / a)
    p, q = p / p.sum(), q / q.sum()
    t = np.linspace(0.0, 1.0, len(s))
    u = (np.arange(n_u) + 0.5) / n_u
    dtn = t[1] - t[0]   # the mass p_k sits on [t_k - dt/2, t_k + dt/2] (piecewise uniform)
    edges = np.concatenate([[t[0] - dtn / 2], t + dtn / 2])
    fp = np.concatenate([[0.0], np.cumsum(p)])
    fq = np.concatenate([[0.0], np.cumsum(q)])
    return float(np.mean((np.interp(u, fp, edges) - np.interp(u, fq, edges)) ** 2))


def awi_reference(s, o, damp_abs):
    """Time-domain damped least-squares Wiener filter over lags -n+1..n-1 and J = 0.5 sum (lag/n)^2 w^2 / sum w^2."""
    n = len(s)
    lag = np.arange(-n + 1, n)
    C = np.zeros((3 * n - 2, len(lag)))
    for j, k in enumerate(lag):
        C[np.arange(n) + k + n - 1, j] = s
    target = np.zeros(3 * n - 2)
    target[n - 1:2 * n - 1] = o
    w = np.linalg.solve(C.T @ C + damp_abs * np.eye(len(lag)), C.T @ target)
    return 0.5 * np.sum((lag / n) ** 2 * w ** 2) / np.sum(w ** 2)


def w2awi_code():
    """W2 against the quantile reference (shifted Ricker and random traces), AWI against its analytic value for a
    shifted Ricker and against a time-domain Wiener filter, and the gradients of both with gradcheck."""
    out = {}
    t = np.arange(NT) * DT
    o = ricker(t, 1.5)
    rows = []
    for sh in np.round(np.arange(-0.4, 0.41, 0.05), 3):
        s = ricker(t, 1.5 + sh)
        rows.append({'shift_s': float(sh), 'w2_code': w2_loss(img([s]), img([o])).item(), 'w2_ref': w2_reference(s, o),
                     'awi_code': awi_loss(img([s]), img([o])).item(), 'awi_analytic': 0.5 * (sh / (NT * DT)) ** 2})
    out['ricker'] = rows
    rng = np.random.default_rng(0)
    rel = []
    for _ in range(20):
        k = np.hanning(31)
        s = np.convolve(rng.standard_normal(NT), k, 'same')
        o2 = np.convolve(rng.standard_normal(NT), k, 'same')
        rel.append(abs(w2_loss(img([s]), img([o2])).item() - w2_reference(s, o2)) / w2_reference(s, o2))
    out['w2_random_max_rel_diff'] = float(max(rel))
    # the code damps with AWI_DAMP x mean power of the spectrum on 2 nt frequencies
    n = 120
    tt = np.arange(n) * 0.01
    res = []
    for sh in (0.0, 0.05, 0.1, 0.2):
        s, o3 = ricker(tt, 0.5 + sh, 4.0), ricker(tt, 0.5, 4.0)
        damp = AWI_DAMP * np.mean(np.abs(np.fft.rfft(s, 2 * n)) ** 2)
        res.append({'shift_s': sh, 'awi_code': awi_loss(img([s]), img([o3])).item(),
                    'awi_time_domain': awi_reference(s, o3, damp)})
    out['awi_time_domain'] = res
    torch.manual_seed(0)
    x = torch.randn(1, 1, 48, 2, dtype=torch.float64)
    y = torch.randn(1, 1, 48, 2, dtype=torch.float64)
    out['gradcheck_w2'] = bool(torch.autograd.gradcheck(lambda z: w2_loss(z, y), (x.clone().requires_grad_(True),),
                                                        eps=1e-7, atol=1e-5, raise_exception=False))
    out['gradcheck_awi'] = bool(torch.autograd.gradcheck(lambda z: awi_loss(z, y), (x.clone().requires_grad_(True),),
                                                         eps=1e-7, atol=1e-5, raise_exception=False))
    return out


def w2awi_data(device):
    """W2 and AWI (mean over the 30 shots) of the models on the straight line from the smooth initial model to the
    true model of the Marmousi2 model and of the final models of the runs from the smooth model, with the rms error of
    each model."""
    S = protocol.setup(MODEL, 'smooth', device)
    d_obs, src, x_s, x_r = S['d_obs'], S['source'], S['x_s'], S['x_r']
    m0 = S['model_init'].to(device).float()
    mt = S['model_true'].to(device).float()

    def misfits(model):
        with torch.no_grad():
            d = createdata(model, protocol.DX, src.repeat(1, protocol.NUM_SHOTS, 1), x_s, x_r, protocol.DT,
                           protocol.PML_WIDTH, protocol.ORDER, None, device).to(device)
            w2 = np.mean([w2_loss(to_image(d[:, i:i + 1]), to_image(d_obs[:, i:i + 1])).item()
                          for i in range(protocol.NUM_SHOTS)])
            awi = np.mean([awi_loss(to_image(d[:, i:i + 1]), to_image(d_obs[:, i:i + 1])).item()
                           for i in range(protocol.NUM_SHOTS)])
        return {'w2': float(w2), 'awi': float(awi),
                'model_rms_error': float(torch.sqrt(torch.mean((model - mt) ** 2)).item())}

    out = {'line': {}, 'runs': {}}
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        out['line']['%.2f' % a] = misfits(m0 + a * (mt - m0))
    for method, lr in W2AWI_RUNS:
        run = run_dir(MODEL, 'smooth', method, 0, lr=lr)
        m = torch.tensor(np.load(os.path.join(run, 'model_final.npy')), device=device).float()
        out['runs'][os.path.basename(os.path.dirname(run))] = misfits(m)
    return out


def w2awi(device):
    res = {'code': w2awi_code(), 'data': w2awi_data(device)}
    json.dump(res, open(os.path.join(OUT, 'check_w2_awi.json'), 'w'), indent=1)
    c = res['code']
    print('W2 random traces, largest relative difference to the reference: %.2e' % c['w2_random_max_rel_diff'])
    print('gradcheck W2 %s, AWI %s' % (c['gradcheck_w2'], c['gradcheck_awi']))


ANALYSES = ('time_shift', 'gradients', 'siamese', 'datadomain', 'method', 'w2awi')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('analyses', nargs='+', choices=ANALYSES + ('all',))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=None, help='CPU threads')
    p.add_argument('--model', default='marm', choices=list(protocol.MODELS),
                   help='model of time_shift, gradients and siamese (the other analyses use the Marmousi2 model)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0], help='seeds of time_shift, gradients and siamese')
    a = p.parse_args()
    global MODEL
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    os.makedirs(OUT, exist_ok=True)
    for name in (ANALYSES if 'all' in a.analyses else a.analyses):
        t0 = time.time()
        MODEL = a.model if name in ('time_shift', 'gradients', 'siamese') else 'marm'
        if name in ('time_shift', 'gradients', 'siamese'):
            s = protocol.setup(MODEL, 'linear', device)
            for seed in a.seeds:
                if name == 'time_shift':
                    time_shift(s, device, seed)
                else:
                    trajectory(s, device, name == 'siamese', seed)
        elif name == 'datadomain':
            datadomain(device)
        elif name == 'method':
            method_shot(device)
        else:
            w2awi(device)
        print('%s complete in %.1f min' % (name, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()

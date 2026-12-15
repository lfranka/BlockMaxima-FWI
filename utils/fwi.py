"""Full-waveform inversion of the synthetic tests with any misfit of the article.

In each epoch the shots are visited once in a fixed order; for each shot the SiameseFit network (if any) is updated,
the velocity gradient is clipped to [-1e3, 1e3], the velocity model is updated with Adam, the velocities are bounded
to [1400, 7000] m/s and the water layer of the Marmousi2 model is reset to 1500 m/s. The step is halved every 100
epochs, and the blocks of the proposed misfit shrink from 16 to 8 and 4 samples at the same epochs.

From a notebook:
    from utils.fwi import run
    metrics = run('marm', 'linear', 'proposed', seed=0)
From the command line (repository root):
    python -m utils.fwi --model marm --init linear --method proposed --seed 0

Outputs (in out): config.json, metrics.csv (SNR and SSIM of the model at every epoch), model_final.npy, checkpoints
of the velocity model (and of the SiameseFit network) every 10 epochs, and summary.json (time of the inversion and peak
GPU memory; the article reports them for runs alone on the GPU).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch import optim

import deepwave
from utils import protocol
from utils.misfits import CORRECTED, METHODS, Misfit, lowpass_time, noise_model
from utils.utils import ComputeSSIM

# Adam step (m/s) and eps of the velocity model from the linear initial model (Table S3 of the supplementary
# material): the misfits built on block maxima use those of SiameseFit, except the block maxima compared by other
# distances; the envelope, W2 and AWI misfits use the step of their calibration with the highest final SNR, and
# multiscale L2 the best of 10, 20 and 40 m/s with the full band. From the smooth initial model every misfit uses a
# step of 10 m/s with its eps (noise test of the supplementary material).
STEPS = {
    'over': {'l2': 10, 'l2_multiscale': 40, 'huber': 10, 'envelope': 2.5, 'w2': 5, 'awi': 10, 'mpbae': 20,
             'mpbaep': 40, 'mpbaep_prog': 40, 'siamesefit': 40, 'proposed_l2': 10, 'proposed_w2': 10, 'proposed_awi': 10},
    'marm': {'l2': 10, 'l2_multiscale': 10, 'huber': 10, 'envelope': 2.5, 'w2': 5, 'awi': 5, 'mpbae': 40,
             'mpbaep': 50, 'mpbaep_prog': 50, 'siamesefit': 50, 'proposed_l2': 50, 'proposed_w2': 10, 'proposed_awi': 10},
}
EPS = {'l2': 1e-8, 'huber': 1e-8, 'envelope': 1e-8, 'awi': 1e-8, 'mpbae': 1e-8}  # 1e-22 for every other misfit
SMOOTH_STEP = 10.0
DECAY_EVERY, DECAY_FACTOR = 100, 0.5
CKPT_EVERY = 10
# frequency continuation of multiscale L2 (Bunks et al., 1995): low-pass corners (Hz) of the first two stages, the
# last stage using the full band; the corners rise with the lowest frequency left in the data
MULTISCALE = {None: (2.0, 4.0), 3.0: (4.0, 6.0), 5.0: (6.0, 8.0)}


def step_of(model, init, method, multiscale=False):
    """Default (step, eps) of the velocity model."""
    eps = EPS.get(method, 1e-22)
    if init == 'smooth':
        return SMOOTH_STEP, eps
    key = 'l2_multiscale' if multiscale and method == 'l2' else method
    if key in STEPS[model]:
        return STEPS[model][key], eps
    return STEPS[model]['siamesefit'], eps  # SiameseFit, the proposed misfit and its ablations


def test_name(noise_snr=None, noise_band=None, lowcut=None):
    """Name of the test of a run: noise<snr>, bandnoise<snr>, lowcut<f> or None for noise-free data."""
    if noise_snr is not None:
        return '%snoise%g' % ('band' if noise_band else '', noise_snr)
    return 'lowcut%g' % lowcut if lowcut else None


def run_dir(model, init, method, seed, test=None, multiscale=False, lr=None):
    """Default output folder of a run: results/<model>_<init>[_<test>]/<method>[_lr<step>]/seed<seed>, the step in
    the name only when it differs from the default of step_of (step grids)."""
    case = '%s_%s' % (model, init) + ('_%s' % test if test else '')
    name = method + '_multiscale' if multiscale else method
    if lr is not None and lr != step_of(model, init, method, multiscale)[0]:
        name += '_lr%g' % lr
    return os.path.join(protocol.RESULTS, case, name, 'seed%d' % seed)


def model_metrics(m, model_true):
    """SNR (dB), SSIM and relative error of the velocity model, computed in float64."""
    rec = m.detach().cpu().numpy().astype(np.float64)
    true = model_true.detach().cpu().numpy().astype(np.float64)
    err = np.sum((rec - true) ** 2)
    snr = 10 * np.log10(np.sum(true ** 2) / err)
    ssim = float(ComputeSSIM(rec, true))
    return snr, ssim, np.sqrt(err / np.sum(true ** 2))


def save_checkpoint(out, epoch, m, misfit):
    """Velocity model and, for SiameseFit, the network weights of one epoch."""
    state = {'epoch': epoch, 'model': m.detach().cpu()}
    if misfit.net is not None:
        state['net'] = {k: v.cpu() for k, v in misfit.net.state_dict().items()}
    torch.save(state, os.path.join(out, 'ckpt_epoch%04d.pt' % epoch))


def run(model, init, method, seed=0, lr=None, eps=None, epochs=None, noise_snr=None, noise_band=None, lowcut=None,
        multiscale=False, decay_every=DECAY_EVERY, out=None, verbose=True):
    """Run one inversion and return its metrics per epoch.

    Args:
        model: 'over' or 'marm'; init: 'linear' or 'smooth'
        method: a misfit of utils.misfits.METHODS
        seed: random seed (filters of the proposed misfit, initialization of SiameseFit)
        lr, eps: Adam step (m/s) and eps of the velocity model (default: step_of)
        epochs: default 200 (Overthrust) or 300 (Marmousi2)
        noise_snr, noise_band: Gaussian noise added to the observed data, SNR in dB per shot, white or limited to
            noise_band = (fmin, fmax) Hz; the realization is the same in every run
        lowcut: high-pass corner (Hz) of the source, which removes the low frequencies of every gather
        multiscale: frequency continuation (L2 only in the article), three stages of equal length with the corners
            of MULTISCALE
        decay_every: epochs between halvings of the step (and shrinkings of the blocks)
        out: output folder (default: run_dir)

    Returns:
        dict of numpy arrays: epoch, loss, data_l2, snr, ssim, rel_error, lr, time_s
    """
    assert method in METHODS, method
    lr0, eps0 = step_of(model, init, method, multiscale)
    lr = lr0 if lr is None else lr
    eps = eps0 if eps is None else eps
    epochs = protocol.MODELS[model]['epochs'] if epochs is None else epochs
    corners = MULTISCALE[lowcut] if multiscale else None

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False  # the workspace of the autotuner leaves no room for SiameseFit in 16 GB
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    out = out or run_dir(model, init, method, seed, test_name(noise_snr, noise_band, lowcut), multiscale, lr)
    os.makedirs(out, exist_ok=True)

    # data, geometry and trainable velocity model, with the known water layer
    s = protocol.setup(model, init, device, noise_snr, lowcut, 0, noise_band)
    m, model_true, d_obs = s['model'], s['model_true'], s['d_obs']
    water_rows = s['water_rows']
    m.data[:water_rows] = protocol.WATER_VELOCITY

    # misfit (built after the data, as in the inversions of the article) and optimizer of the velocity model
    misfit = Misfit(method, device, model)
    noise = None
    if method in CORRECTED:  # noise of each observed gather, measured before the earliest possible arrival
        noise, mask, stats = noise_model(d_obs, s['x_s'], s['x_r'], s['source'], protocol.VMAX)
        stds = np.array([st['std'] for st in stats])
        if verbose:
            print('noise model: std %.4g (min %.4g, max %.4g) over %d shots, %.1f%% of the samples noise-only'
                  % (stds.mean(), stds.min(), stds.max(), len(stds), 100 * mask.float().mean().item()), flush=True)
    optimizer = optim.Adam([{'params': m, 'lr': lr, 'betas': (0.5, 0.99), 'eps': eps, 'weight_decay': 0}])
    scheduler = optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda epoch: DECAY_FACTOR)

    config = dict(model=model, init=init, method=method, seed=seed, lr=lr, eps=eps, epochs=epochs,
                  noise_snr=noise_snr, noise_band=noise_band, lowcut=lowcut, multiscale=corners,
                  decay_every=decay_every, decay_factor=DECAY_FACTOR, vmin=protocol.VMIN, vmax=protocol.VMAX,
                  water_rows=water_rows,
                  net_parameters=0 if misfit.net is None else sum(p.numel() for p in misfit.net.parameters()))
    json.dump(config, open(os.path.join(out, 'config.json'), 'w'), indent=1)

    header = 'epoch,loss,data_l2,snr,ssim,rel_error,lr,time_s'
    rows = []
    save_checkpoint(out, 0, m, misfit)
    t_start = time.time()
    n_decays = 0
    band = None
    for epoch in range(1, epochs + 1):
        epoch_loss, epoch_l2 = 0.0, 0.0
        misfit.set_level(n_decays)
        if corners:  # stage of the frequency continuation
            k = min((epoch - 1) * 3 // epochs, 2)
            new = (corners[k], 1.5 * corners[k]) if k < 2 else None
            if verbose and (epoch == 1 or new != band):
                print('multiscale stage %d: %s' % (k, 'low-pass %g-%g Hz' % new if new else 'full band'), flush=True)
            band = new

        # one shot per batch: every epoch updates the model once per shot
        for it in range(protocol.NUM_SHOTS):
            optimizer.zero_grad()
            if misfit.net is not None:
                misfit.net.train()
                misfit.net.zero_grad()

            prop = deepwave.scalar.Propagator({'vp': m}, protocol.DX, protocol.PML_WIDTH, protocol.ORDER, None)
            d_sim = prop(s['source'], s['x_s'][it:it + 1], s['x_r'][it:it + 1], protocol.DT)
            d_shot = d_obs[:, it:it + 1]
            if band is not None:
                loss = misfit(lowpass_time(d_shot, band), lowpass_time(d_sim, band))
            elif noise is not None:
                loss = misfit(d_shot, d_sim, noise=noise[:, it:it + 1])
            else:
                loss = misfit(d_shot, d_sim)
            epoch_loss += loss.item()
            epoch_l2 += torch.sum((d_sim.detach() - d_shot) ** 2).item()
            loss.backward()

            # update the network, then the velocity model
            if misfit.net_optimizer is not None:
                misfit.net_optimizer.step()
            torch.nn.utils.clip_grad_value_(m, 1e3)
            optimizer.step()
            m.data = torch.clamp(m.data, min=protocol.VMIN, max=protocol.VMAX)
            m.data[:water_rows] = protocol.WATER_VELOCITY

        # schedule of the step (rule of the official notebooks of SiameseFit)
        if decay_every > 0 and epoch > 1 and (epoch - 1) % decay_every == 0:
            scheduler.step()
            n_decays += 1

        snr, ssim, rel_error = model_metrics(m, model_true)
        rows.append([epoch, epoch_loss / protocol.NUM_SHOTS, epoch_l2 / protocol.NUM_SHOTS, snr, ssim, rel_error,
                     optimizer.param_groups[0]['lr'], time.time() - t_start])
        if verbose:
            print('Epoch: %d Loss: %.8e data_l2: %.6e SNR: %.4f SSIM: %.4f lr: %g'
                  % (epoch, rows[-1][1], rows[-1][2], snr, ssim, rows[-1][6]), flush=True)
        if epoch % CKPT_EVERY == 0 or epoch == epochs:
            save_checkpoint(out, epoch, m, misfit)
            np.savetxt(os.path.join(out, 'metrics.csv'), np.array(rows), delimiter=',', header=header, comments='')

    np.save(os.path.join(out, 'model_final.npy'), m.detach().cpu().numpy())
    minutes = (time.time() - t_start) / 60
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    json.dump({'minutes': minutes, 'peak_memory_gib': peak}, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    if verbose:
        print('Running complete in %.1f min, peak GPU memory %.2f GiB' % (minutes, peak))
    return dict(zip(header.split(','), np.array(rows).T))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='marm', choices=list(protocol.MODELS))
    p.add_argument('--init', default='linear', choices=list(protocol.INITS))
    p.add_argument('--method', required=True, choices=list(METHODS))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=None, help='Adam step of the velocity model (default: step_of)')
    p.add_argument('--eps', type=float, default=None, help='Adam eps of the velocity model (default: step_of)')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--noise-snr', type=float, default=None, help='SNR (dB) per shot of the noise added to the data')
    p.add_argument('--noise-band', type=float, nargs=2, default=None, metavar=('FMIN', 'FMAX'),
                   help='band of the noise (Hz) instead of white noise')
    p.add_argument('--lowcut', type=float, default=None, help='remove frequencies below this value (Hz)')
    p.add_argument('--multiscale', action='store_true', help='frequency continuation (multiscale L2)')
    p.add_argument('--decay-every', type=int, default=DECAY_EVERY)
    p.add_argument('--out', default=None)
    p.add_argument('--skip-existing', action='store_true', help='do nothing if the run folder has model_final.npy')
    a = p.parse_args()
    lr = step_of(a.model, a.init, a.method, a.multiscale)[0] if a.lr is None else a.lr
    out = a.out or run_dir(a.model, a.init, a.method, a.seed, test_name(a.noise_snr, a.noise_band, a.lowcut),
                           a.multiscale, lr)
    if a.skip_existing and os.path.exists(os.path.join(out, 'model_final.npy')):
        print('done:', out)
        return
    run(a.model, a.init, a.method, a.seed, a.lr, a.eps, a.epochs, a.noise_snr, a.noise_band, a.lowcut, a.multiscale,
        a.decay_every, a.out)


if __name__ == '__main__':
    main()

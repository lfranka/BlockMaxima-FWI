"""Plots of single inversions: velocity models and convergence curves."""
import os

import matplotlib.pyplot as plt
import numpy as np

from utils import protocol
from utils.utils import loadtruemodel

NAMES = {'l2': 'L2', 'l2_multiscale': 'Multiscale L2', 'huber': 'Huber', 'envelope': 'Envelope', 'w2': 'W$_2$',
         'awi': 'AWI', 'siamesefit': 'SiameseFit', 'siamesefit_untrained': 'SiameseFit, untrained', 'mpbae': 'MPBAE', 'mpbaep': 'MPBAEP',
         'mpbaep_prog': 'MPBAEP, q halved',
         'proposed': 'Proposed', 'proposed_corrected': 'Proposed, corrected',
         'averages_b16': 'Averages, 16 x 16', 'maxima_b16': 'Maxima, 16 x 16', 'maxima_prog': 'Maxima, 16 to 4',
         'filters32_b16': '32 filters, 16 x 16', 'filters32_b8': '32 filters, 8 x 8', 'filters32_b4': '32 filters, 4 x 4',
         'filters128_b16': '128 filters, 16 x 16', 'proposed_l2': 'Block maxima, L2', 'proposed_w2': 'Block maxima, W$_2$',
         'proposed_awi': 'Block maxima, AWI'}
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 15, 'lines.linewidth': 1.5})


def true_and_initial(model, init):
    """True and initial velocity models (m/s) as numpy arrays, with the water layer of the inversions."""
    cfg = protocol.MODELS[model]
    data = os.path.join(protocol.ROOT, 'data')
    true = loadtruemodel(os.path.join(data, cfg['true']), 2, np.array(cfg['shape'])).numpy()
    initial = protocol.initial_model(model, init).numpy().copy()
    initial[:cfg['water_rows']] = protocol.WATER_VELOCITY
    return true, initial


def plot_models(model, init, inverted, title):
    """True, initial and inverted velocity models with the same colour scale (km/s)."""
    true, initial = true_and_initial(model, init)
    nz, ny = true.shape
    extent = [0, ny * protocol.DX / 1000, nz * protocol.DX / 1000, 0]
    vmin, vmax = true.min() / 1000, true.max() / 1000
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for k, (ax, v, name) in enumerate(zip(axes, (true, initial, inverted),
                                          ('True model', 'Initial model (%s)' % init, title))):
        im = ax.imshow(v / 1000, cmap='turbo', vmin=vmin, vmax=vmax, extent=extent, aspect='auto')
        ax.set_title(name)
        ax.set_ylabel('Depth (km)')
        ax.text(-0.09, 1.02, '(%s)' % 'abc'[k], transform=ax.transAxes, fontweight='bold')
    axes[-1].set_xlabel('Distance (km)')
    fig.colorbar(im, ax=axes, label='Velocity (km/s)', shrink=0.8)
    return fig


def plot_curves(metrics, title):
    """SNR and SSIM of the velocity model along the inversion."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(metrics['epoch'], metrics['snr'])
    axes[0].set_ylabel('SNR (dB)')
    axes[1].plot(metrics['epoch'], metrics['ssim'])
    axes[1].set_ylabel('SSIM')
    for k, ax in enumerate(axes):
        ax.set_xlabel('Epoch')
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.text(-0.15, 1.02, '(%s)' % 'ab'[k], transform=ax.transAxes, fontweight='bold')
    fig.tight_layout()
    return fig


def plot_field_models(models, vmin=1450, vmax=4500, x_range=(3000, 11000), z_max=3000):
    """Velocity models of the Volve line (dict title -> [nz, nx] in m/s) with the position of well 15/9-19 SR."""
    from utils import volve
    ix0, ix1, iz1 = int(x_range[0] / volve.DX), int(x_range[1] / volve.DX), int(z_max / volve.DX)
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 2.8 * len(models)), sharex=True, squeeze=False)
    for k, (ax, (title, m)) in enumerate(zip(axes[:, 0], models.items())):
        im = ax.imshow(m[:iz1, ix0:ix1] / 1000, cmap='turbo', vmin=vmin / 1000, vmax=vmax / 1000, aspect='auto',
                       extent=[x_range[0] / 1000, x_range[1] / 1000, z_max / 1000, 0])
        ax.axvline(volve.WELL_X / 1000, color='w', lw=1, ls='--')
        ax.set_title(title)
        ax.set_ylabel('Depth (km)')
        ax.text(-0.07, 1.02, '(%s)' % 'abcdefghij'[k], transform=ax.transAxes, fontweight='bold')
    axes[-1, 0].set_xlabel('Distance (km)')
    fig.colorbar(im, ax=axes[:, 0], label='Velocity (km/s)', shrink=0.8)
    return fig

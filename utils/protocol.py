"""Acquisition and modelling protocol of the synthetic tests.

Models are selected with the keys 'over' (Overthrust) and 'marm' (Marmousi2), and initial models with 'linear'
(velocity increasing linearly with depth, the initial model of the cycle-skipping test) and 'smooth' (smoothed true
model distributed with the reference implementations, from which L2 does not cycle skip on the Marmousi2 model).
"""
import os
import sys

import numpy as np
import torch
import torch.fft  # must be imported explicitly in PyTorch 1.7

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# folder of the results (environment variable BMFWI_RESULTS, default results/ at the root of the repository)
RESULTS = os.path.abspath(os.environ.get('BMFWI_RESULTS') or os.path.join(ROOT, 'results'))

from utils.utils import createSR, createdata, loadinitmodel, loadtruemodel, ricker, seismic_filter  # noqa: E402

# fixed modelling parameters (same values as the official notebooks of SiameseFWI and SiameseFit)
DX = 30.0                       # grid spacing (m)
DT = 0.003                      # time sampling (s)
TOTAL_T = 6.0                   # recording time (s)
NT = int(TOTAL_T / DT)          # number of time samples
NUM_SHOTS = 30
ORDER = 8                       # finite-difference order in space
PML_WIDTH = [0, 10, 10, 10, 0, 0]  # free surface on top, absorbing elsewhere
PEAK_FREQ = 5.0                 # Ricker source (Hz)

# velocity models: shape (nz, ny), files of the true and initial models, number of epochs, water_rows (top rows
# kept at WATER_VELOCITY during the inversion) and window of MPBAE (q + 1 for q successive 2 x 2 max-poolings,
# q = 10 for the Overthrust and 18 for the Marmousi model, as published)
MODELS = {
    'over': {'name': 'Overthrust', 'shape': (94, 400), 'true': 'over_94_400.bin',
             'smooth': 'over_initmodel.mat', 'linear': 'over_initmodel_FLAT.mat',
             'epochs': 200, 'water_rows': 0, 'mpbae_window': 11},
    'marm': {'name': 'Marmousi2', 'shape': (117, 567), 'true': 'mar_big_117_567.bin',
             'smooth': 'mar_big_initmodel.mat', 'linear': 'Marm_initmodel_FLAT.mat',
             'epochs': 300, 'water_rows': 16, 'mpbae_window': 19},
}
INITS = ('linear', 'smooth')
WATER_VELOCITY = 1500.0  # m/s
VMIN, VMAX = 1400.0, 7000.0  # velocity bounds applied after every update (m/s)
LOWCUT_CORNERS = 6       # order of the Butterworth high-pass filter of the source


def make_source(device, lowcut=None):
    """Ricker wavelet [nt, 1, 1] with the peak at 1/PEAK_FREQ seconds.

    With lowcut (Hz), the wavelet is high-pass filtered (causal Butterworth, as in utils), so that observed and
    simulated data both lack the frequencies below lowcut.
    """
    wavelet = ricker(PEAK_FREQ, NT, DT, 1.0 / PEAK_FREQ)
    if lowcut:
        wavelet = seismic_filter(wavelet, 'highpass', lowcut, None, 1.0 / DT, LOWCUT_CORNERS)
    return torch.from_numpy(np.float32(wavelet)).reshape(-1, 1, 1).to(device)


def add_noise(d, snr_db, seed=0, band=None):
    """Add Gaussian noise to each shot of d [nt, shots, nrec] with the given SNR (dB).

    The noise power of each shot is its mean power divided by 10^(snr/10). The realization depends only on seed, so
    every misfit and run sees the same noisy data. The noise is white, or, with band = (fmin, fmax) in Hz, limited to
    that band (white noise filtered in time, then rescaled to unit variance per shot), so that a low-pass filter
    cannot remove it.
    """
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(d.shape, generator=gen, dtype=torch.float32).to(d.device)
    if band is not None:
        nt = d.shape[0]
        f = torch.arange(nt // 2 + 1, dtype=torch.float32, device=d.device) / (nt * DT)
        mask = ((f >= band[0]) & (f <= band[1])).float().view(-1, 1, 1)
        noise = torch.fft.irfft(torch.fft.rfft(noise, dim=0) * mask, n=nt, dim=0)
        noise = noise / noise.pow(2).mean(dim=(0, 2), keepdim=True).sqrt()
    power = d.pow(2).mean(dim=(0, 2), keepdim=True)
    return d + noise * torch.sqrt(power / 10 ** (snr_db / 10))


def initial_model(model, init):
    """Initial velocity model (CPU tensor, without the water layer of the inversions)."""
    return loadinitmodel(os.path.join(ROOT, 'data', MODELS[model][init]), 'cpu')[1]


def setup(model, init, device, noise_snr=None, lowcut=None, noise_seed=0, noise_band=None):
    """Build everything an inversion needs.

    Args:
        model: 'over' or 'marm'
        init: 'linear' or 'smooth'
        noise_snr: if given, Gaussian noise with this SNR (dB) per shot is added to the observed data
        lowcut: if given, frequencies below it (Hz) are removed from the source, hence from all data
        noise_seed: seed of the noise realization
        noise_band: (fmin, fmax) in Hz for band-limited noise instead of white noise

    Returns:
        dict with the true model, trainable model, source, geometry and observed data
    """
    cfg = MODELS[model]
    nz, ny = cfg['shape']
    data_dir = os.path.join(ROOT, 'data')

    model_true = loadtruemodel(os.path.join(data_dir, cfg['true']), 2, np.array([nz, ny])).to(device)
    model_init = initial_model(model, init)
    m = torch.nn.Parameter(model_init.clone().to(device))

    # sources and receivers evenly spread on the surface, one receiver per grid point
    source_spacing = np.floor(DX * ny / (NUM_SHOTS + 1))
    receiver_spacing = np.floor(DX * ny / (ny + 1))
    x_s, x_r = createSR(NUM_SHOTS, 1, ny, 2, source_spacing, receiver_spacing, 0, 0)
    x_s, x_r = x_s.to(device), x_r.to(device)

    # observed data modelled in the true model
    source = make_source(device, lowcut)
    d_obs = createdata(model_true, DX, source.repeat(1, NUM_SHOTS, 1), x_s, x_r, DT,
                       PML_WIDTH, ORDER, None, device).to(device)
    if noise_snr is not None:
        d_obs = add_noise(d_obs, noise_snr, noise_seed, noise_band)

    return {'model_true': model_true, 'model': m, 'model_init': model_init, 'source': source,
            'x_s': x_s, 'x_r': x_r, 'd_obs': d_obs, 'shape': (nz, ny), 'water_rows': cfg['water_rows']}

"""Misfit functions of the article: the proposed training-free misfit, its ablations and the misfits it is compared
with.

Every misfit receives one observed and one simulated shot gather, both [nt, 1, num_receivers], and returns a scalar
loss. The names are

  classical:   'l2' (mean squared residual), 'huber', 'envelope', 'w2' (quadratic Wasserstein distance), 'awi'
               (adaptive waveform inversion); multiscale L2 is 'l2' with the frequency continuation of utils.fwi
  networks:    'siamesefit' (SiameseFit, network trained during the inversion), 'siamesefit_untrained' (the same
               network kept at its random initialization), 'mpbae' (max-pooling-based approximate envelope) and
               'mpbaep' (MPBAE with shot patching)
  proposed:    'proposed' (32 fixed random 3 x 3 filters, LeakyReLU, block maxima of 16 x 16, 8 x 8 and 4 x 4
               samples, distance of SiameseFit) and 'proposed_corrected' (with the coloured-noise correction)
  ablations:   'averages_b16', 'maxima_b16', 'maxima_prog' (no filters); 'filters32_b16', 'filters32_b8',
               'filters32_b4' (fixed blocks); 'filters128_b16' (all 128 filters of the branch); 'mpbaep_prog'
               (MPBAEP whose number of max-poolings is halved each time the step is halved)
  distances:   'proposed_l2', 'proposed_w2', 'proposed_awi' (the block maxima of the proposed misfit compared by
               another distance)

The 32 filters are the first 32 of the last skip branch of the SiameseFit network, built with the random
initialization of SiameseFit for the seed of the run; they are never trained.
"""
import numpy as np
import torch
import torch.fft  # must be imported explicitly in PyTorch 1.7
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from Models import Module22xP_official
from utils.protocol import DT, MODELS

# SiameseFit network: width and Adam settings and gain of the Glorot initialization (official notebooks)
SIAMESEFIT = {'width': 16, 'lr': 1e-6, 'betas': (0.5, 0.9), 'eps': 1e-8, 'gain': 1.0}
POOL = 16         # largest block (samples along time and receivers)
MIN_WINDOW = 4    # smallest block of the coarse-to-fine schedule
N_FILTERS = 32    # filters of the proposed misfit
HUBER_K = 1.345   # threshold of the Huber misfit, in robust standard deviations of the residual of each shot
LP_BAND = (12.0, 18.0)  # low-pass of the correction: pass below LP_BAND[0], cosine taper to zero at LP_BAND[1] (Hz)
NOISE_SEED = 12345      # realization of the noise added to the simulated gathers by the correction
CN_SEGMENT = 128        # samples of the segments of the noise spectrum (0.384 s at 3 ms)
CN_ONSET = 1e-4         # onset of the source: first sample of |wavelet| above this fraction of its peak
W2_EXP = 5.0     # exponential positivity transform of Yang et al. (2018): exp(W2_EXP * f / max|f| of the trace pair)
AWI_DAMP = 1e-2  # damping of the Wiener filter of AWI, relative to the mean power of the simulated gather
AWI_FLOOR = 1e-6  # traces whose filter energy is below this fraction of the largest one get J close to zero

CLASSICAL = ('l2', 'huber', 'envelope', 'w2', 'awi')
NETWORKS = ('siamesefit', 'siamesefit_untrained', 'mpbae', 'mpbaep')
MPBAEP_PATCH = 64  # samples (time) x receivers of the patches of MPBAEP (Mu et al., 2026)
PROPOSED = ('proposed', 'proposed_corrected')
# operator, filters and blocks of each misfit built on block maxima: blocks 'prog' shrink from 16 to 8 and 4
# samples each time the step is halved (set_level)
OPERATORS = {
    'proposed': ('filters', 32, 'prog'), 'proposed_corrected': ('filters', 32, 'prog'),
    'averages_b16': ('averages', 0, 16), 'maxima_b16': ('maxima', 0, 16), 'maxima_prog': ('maxima', 0, 'prog'),
    'filters32_b16': ('filters', 32, 16), 'filters32_b8': ('filters', 32, 8), 'filters32_b4': ('filters', 32, 4),
    'filters128_b16': ('filters', 128, 16),
    'proposed_l2': ('filters', 32, 'prog'), 'proposed_w2': ('filters', 32, 'prog'),
    'proposed_awi': ('filters', 32, 'prog'),
}
ABLATIONS = ('averages_b16', 'maxima_b16', 'maxima_prog', 'filters32_b16', 'filters32_b8', 'filters32_b4',
             'filters128_b16', 'mpbaep_prog')
DISTANCES = ('proposed_l2', 'proposed_w2', 'proposed_awi')
METHODS = CLASSICAL + NETWORKS + PROPOSED + ABLATIONS + DISTANCES
CORRECTED = ('proposed_corrected',)


def to_image(d):
    """[nt, 1, nrec] -> [1, 1, nt, nrec], the layout expected by the 2D CNNs."""
    return d.permute(1, 0, 2).unsqueeze(1)


def euclidean(a, b):
    """Mean over time of the L2 norm along the receiver axis (distance of SiameseFit)."""
    return F.pairwise_distance(a, b, keepdim=True).mean()


def normalized_latent_loss(encoder, d_obs, d_sim):
    """Distance of SiameseFit: gathers normalized by their norm, encoded, compared with the Euclidean distance and
    normalized by the norm of the simulated representation."""
    real, fake = to_image(d_obs), to_image(d_sim)
    o1 = encoder(real / torch.norm(real, p=2))
    o2 = encoder(fake / torch.norm(fake, p=2))
    return euclidean(o1, o2) / torch.norm(o2, p=2)


def global_latent_loss(encoder, d_obs, d_sim):
    """MPBAE loss: gathers normalized by their norm, encoded and compared with the L2 norm of the difference."""
    real, fake = to_image(d_obs), to_image(d_sim)
    return torch.norm(encoder(fake / torch.norm(fake, p=2)) - encoder(real / torch.norm(real, p=2)), p=2)


def patched_latent_loss(encoder, d_obs, d_sim, patch=MPBAEP_PATCH):
    """MPBAEP loss: the difference of the MPBAE representations split into non-overlapping patch x patch tiles (time
    samples x receivers, the last tiles of each dimension smaller), and the L2 norms of the tiles summed, so that the
    adjoint source is normalized tile by tile."""
    real, fake = to_image(d_obs), to_image(d_sim)
    diff = encoder(fake / torch.norm(fake, p=2)) - encoder(real / torch.norm(real, p=2))
    h, w = diff.shape[-2:]
    diff = F.pad(diff, (0, -w % patch, 0, -h % patch))  # zeros: the padded part adds nothing
    tiles = diff.reshape(diff.shape[-2] // patch, patch, diff.shape[-1] // patch, patch)
    return torch.sqrt((tiles ** 2).sum((1, 3)) + 1e-30).sum()  # 1e-30: finite gradient on tiles without residual


# ----------------------------------------------------------------------------- filters and noise correction

def frequencies(nt, dt=DT):
    """Frequencies (Hz) of the real FFT of nt samples."""
    return torch.arange(nt // 2 + 1, dtype=torch.float32) / (nt * dt)


def lowpass_time(d, band=LP_BAND, dt=DT):
    """Zero-phase low-pass of a gather [nt, 1, nrec] along time: pass below band[0] Hz, cosine taper to zero at
    band[1] Hz."""
    nt = d.shape[0]
    f = frequencies(nt, dt).to(d.device)
    mask = torch.clamp((band[1] - f) / (band[1] - band[0]), 0.0, 1.0)
    mask = 0.5 * (1 - torch.cos(torch.tensor(3.141592653589793, device=d.device) * mask))
    return torch.fft.irfft(torch.fft.rfft(d, dim=0) * mask.view(-1, 1, 1), n=nt, dim=0)


def pre_arrival_mask(x_s, x_r, source, vmax, nt, dt=DT):
    """Samples [nt, shots, nrec] recorded before any wave can arrive in a model bounded by vmax:
    t < |x_r - x_s| / vmax + onset of the source (the horizontal offset is a lower bound of every path length)."""
    w = source.detach().abs().flatten()
    onset = (w > CN_ONSET * w.max()).float().argmax().item() * dt
    offset = (x_r[:, :, 1] - x_s[:, :1, 1]).abs()
    t = torch.arange(nt, device=offset.device, dtype=torch.float32).view(-1, 1, 1) * dt
    return t < (offset / vmax + onset).unsqueeze(0)


def noise_spectrum(d, mask, segment=CN_SEGMENT):
    """Standard deviation and power spectrum (rfft grid of `segment` samples) of the noise of one gather d [nt, nrec],
    from its noise-only samples mask [nt, nrec] (a prefix in time of each trace): Welch estimate with Hann-tapered,
    half-overlapping segments of the traces whose noise-only part is at least one segment long."""
    std = torch.sqrt((d[mask] ** 2).mean())
    n_noise = mask.sum(0)
    segs = [d[a:a + segment, r] for r in torch.nonzero(n_noise >= segment).flatten().tolist()
            for a in range(0, int(n_noise[r]) - segment + 1, segment // 2)]
    if not segs:
        raise ValueError('no trace has %d noise-only samples: shorten the segment' % segment)
    segs = torch.stack(segs, 1) * torch.hann_window(segment, periodic=False, device=d.device).view(-1, 1)
    psd = (torch.fft.rfft(segs, dim=0).abs() ** 2).mean(1)
    return std, psd, len(segs)


def coloured_noise(shape, std, psd, generator):
    """Gaussian noise [nt, nrec], stationary in time, with the power spectrum psd (rfft grid of an even segment) and
    the standard deviation std; zero if either is zero."""
    nt, nrec = shape
    z = torch.randn(nt, nrec, generator=generator).to(psd.device)
    if std.item() == 0 or psd.sum().item() == 0:
        return torch.zeros_like(z)
    f_seg = np.linspace(0.0, 1.0, psd.numel())           # fraction of the Nyquist frequency
    f = np.arange(nt // 2 + 1) * 2.0 / nt
    amp = torch.from_numpy(np.interp(f, f_seg, psd.sqrt().cpu().numpy())).float().to(psd.device)
    n = torch.fft.irfft(torch.fft.rfft(z, dim=0) * amp.view(-1, 1), n=nt, dim=0)
    return n * (std / n.std())


def noise_model(d_obs, x_s, x_r, source, vmax, seed=NOISE_SEED, dt=DT, segment=CN_SEGMENT):
    """Coloured-noise realizations [nt, shots, nrec] matched to the noise of each observed gather (correction of the
    proposed misfit), the noise-only mask and, per shot, the estimated standard deviation, power spectrum and number
    of segments. Computed once before the inversion, with a fixed realization per shot."""
    nt, shots, nrec = d_obs.shape
    mask = pre_arrival_mask(x_s, x_r, source, vmax, nt, dt)
    gen = torch.Generator().manual_seed(seed)
    noise, stats = torch.zeros_like(d_obs), []
    with torch.no_grad():
        for i in range(shots):
            std, psd, n_seg = noise_spectrum(d_obs[:, i], mask[:, i], segment)
            noise[:, i] = coloured_noise((nt, nrec), std, psd, gen)
            stats.append({'std': std.item(), 'psd': psd.cpu().numpy(), 'segments': n_seg})
    return noise, mask, stats


# ----------------------------------------------------------------------------- classical misfits

def hilbert_time(d):
    """Hilbert transform of a gather [nt, ...] along time (-i sign(f) in the frequency domain)."""
    nt = d.shape[0]
    x = torch.view_as_real(torch.fft.rfft(d, dim=0))
    keep = torch.ones(x.shape[0], device=d.device)
    keep[0] = 0.0
    if nt % 2 == 0:
        keep[-1] = 0.0
    y = torch.stack([x[..., 1], -x[..., 0]], -1) * keep.view(-1, *([1] * (x.dim() - 1)))
    return torch.fft.irfft(torch.view_as_complex(y.contiguous()), n=nt, dim=0)


def squared_envelope(d):
    return d ** 2 + hilbert_time(d) ** 2


def huber_loss(r):
    """Mean Huber norm of the residual r, threshold HUBER_K x 1.4826 x median absolute deviation of r."""
    a = r.abs()
    with torch.no_grad():
        scale = 1.4826 * (r - r.median()).abs().median()
        delta = torch.clamp(HUBER_K * scale, min=1e-6 * a.max().item() + 1e-30)
    return torch.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta)).mean()


def time_traces(x):
    """[1, C, T, R] -> [C * R, T], one row per trace along time."""
    return x[0].permute(0, 2, 1).reshape(-1, x.shape[2])


def w2_loss(sim, obs):
    """Mean over the traces of the squared quadratic Wasserstein distance along time (Yang et al., 2018): each trace
    is made positive by the exponential transform exp(b f / a), with a the largest absolute value of the trace pair,
    and normalized to unit mass; W2^2 = sum_t (t - G^-1(F(t)))^2 p(t), with F and G the cumulative distributions of
    the simulated (p) and observed traces and the time axis scaled to [0, 1]."""
    s, o = time_traces(sim), time_traces(obs)
    a = torch.max(o.abs().max(1, keepdim=True)[0], s.detach().abs().max(1, keepdim=True)[0]) + 1e-30
    p, q = torch.exp(W2_EXP * s / a), torch.exp(W2_EXP * o / a)
    p, q = p / p.sum(1, keepdim=True), q / q.sum(1, keepdim=True)
    cdf_p, cdf_q = torch.cumsum(p, 1), torch.cumsum(q, 1)
    nt = p.shape[1]
    t = torch.linspace(0.0, 1.0, nt, device=p.device, dtype=p.dtype)
    idx = torch.searchsorted(cdf_q.detach().contiguous(), cdf_p.detach().contiguous()).clamp(1, nt - 1)
    q0, q1 = cdf_q.gather(1, idx - 1), cdf_q.gather(1, idx)
    frac = ((cdf_p - q0) / (q1 - q0 + 1e-30)).clamp(0.0, 1.0)
    t_matched = t[idx - 1] + frac / (nt - 1)  # G^-1(F(t)), linear interpolation of the observed quantiles
    return torch.sum((t - t_matched) ** 2 * p, 1).mean()


def awi_loss(sim, obs):
    """Mean over the traces of the AWI misfit (Warner and Guasch, 2016): the damped Wiener filter w that turns the
    simulated trace into the observed one, computed in the frequency domain with zero padding to twice the length,
    and J = 0.5 * sum (lag / T)^2 w^2 / sum w^2, which is zero when w is a scaled spike at zero lag. Computed in
    float64, with the damping set by the mean power of the whole simulated gather and a floor of AWI_FLOOR times the
    largest sum w^2 of the gather in the denominator (traces without arrivals would otherwise give an infinite
    filter)."""
    s, o = time_traces(sim).double(), time_traces(obs).double()
    nt = s.shape[1]
    n = 2 * nt
    S, O = torch.fft.rfft(s, n=n, dim=1), torch.fft.rfft(o, n=n, dim=1)
    power = S.real ** 2 + S.imag ** 2
    W = S.conj() * O / (power + AWI_DAMP * power.mean() + 1e-300)
    w = torch.roll(torch.fft.irfft(W, n=n, dim=1), nt, dims=1)  # zero lag at index nt
    lag = (torch.arange(n, device=s.device, dtype=s.dtype) - nt) / nt
    energy = torch.sum(w ** 2, 1)
    j = 0.5 * torch.sum(lag ** 2 * w ** 2, 1) / (energy + AWI_FLOOR * energy.max().detach() + 1e-300)
    return j.mean().to(sim.dtype)


COMPARISONS = {'w2': w2_loss, 'awi': awi_loss}
MAXIMA_DISTANCES = {'proposed_l2': F.mse_loss, 'proposed_w2': w2_loss, 'proposed_awi': awi_loss}


# ----------------------------------------------------------------------------- misfit

def siamesefit_network():
    """SiameseFit network with the random initialization of SiameseFit."""
    module = Module22xP_official
    return module.SiameseNetwork(SIAMESEFIT['width']).apply(lambda m: module.weights_init(m, SIAMESEFIT['gain']))


class Misfit:
    """Misfit function (a name of METHODS).

    The proposed misfit and its variants take their filters from the last skip branch of a SiameseFit network built
    with the random stream of the run, so the network is created after the data, as in the inversions of the article.
    MPBAE (Mu et al., 2026) uses q successive 2 x 2 max-poolings with stride 1, identical to a single (q + 1) x (q + 1)
    max-pooling with stride 1; q is 10 for the Overthrust and 18 for the Marmousi2 model. MPBAEP adds the shot
    patching of the same article, with patches of 64 x 64 samples. In 'mpbaep_prog' q is halved (rounded down) each
    time the step is halved, as the blocks of the proposed misfit.
    """

    def __init__(self, name, device, model='marm'):
        if name not in METHODS:
            raise ValueError('unknown misfit: %s' % name)
        self.name = name
        self.net, self.net_optimizer, self.encoder = None, None, None
        self.dt, self.lp_band = DT, LP_BAND  # sampling and low-pass band (field data: set after construction)
        self.window = None

        if name in ('siamesefit', 'siamesefit_untrained'):
            self.net = siamesefit_network().to(device)
            if name == 'siamesefit':
                self.net_optimizer = optim.Adam(self.net.parameters(), lr=SIAMESEFIT['lr'], betas=SIAMESEFIT['betas'],
                                                eps=SIAMESEFIT['eps'])
            else:
                self.net.requires_grad_(False)
        elif name in ('mpbae', 'mpbaep', 'mpbaep_prog'):
            self.window = MODELS[model]['mpbae_window']    # q + 1
            self.encoder = nn.MaxPool2d(self.window, stride=1)
        elif name in OPERATORS:
            kind, n_filters, blocks = OPERATORS[name]
            self.window = POOL if blocks == 'prog' else blocks
            pool = nn.MaxPool2d(self.window, stride=self.window)
            if kind == 'filters':
                # the whole SiameseFit network is built (same random stream as SiameseFit) and only the first
                # n_filters filters of its last skip branch are kept
                net = siamesefit_network()
                conv = nn.Conv2d(1, n_filters, kernel_size=3, stride=1, padding=1)
                with torch.no_grad():
                    conv.weight.copy_(net.cnnXX4.weight[:n_filters])
                    conv.bias.copy_(net.cnnXX4.bias[:n_filters])
                self.encoder = nn.Sequential(conv, nn.LeakyReLU(0.5), pool).requires_grad_(False).to(device)
            elif kind == 'averages':
                self.encoder = nn.AvgPool2d(self.window, stride=self.window)
            else:
                self.encoder = pool
        self.progressive = (name in OPERATORS and OPERATORS[name][2] == 'prog') or name == 'mpbaep_prog'
        self.window0 = self.window

    def set_level(self, level):
        """Coarse-to-fine blocks: POOL / 2**level samples (level = number of halvings of the step so far, or the
        frequency band of the field inversion), never below MIN_WINDOW. No effect for the other misfits."""
        if not self.progressive:
            return
        if self.name == 'mpbaep_prog':  # q successive 2 x 2 max-poolings = one (q + 1) x (q + 1) with stride 1
            window = max((self.window0 - 1) >> level, 1) + 1
            if window != self.window:
                self.window = window
                self.encoder = nn.MaxPool2d(window, stride=1)
                print('max-pooling %d x %d, stride 1' % (window, window), flush=True)
            return
        window = max(POOL >> level, MIN_WINDOW)
        if window != self.window:
            self.window = window
            new = nn.MaxPool2d(window, stride=window)
            if isinstance(self.encoder, nn.Sequential):  # keep the filters, replace only the block maxima
                self.encoder[2] = new
            else:
                self.encoder = new
            print('blocks %d x %d' % (window, window), flush=True)

    def __call__(self, d_obs, d_sim, noise=None):
        """Loss between one observed and one simulated shot gather; noise: the coloured-noise realization of the shot
        (corrected misfits only, from noise_model)."""
        name = self.name
        if name == 'l2':
            return F.mse_loss(d_sim, d_obs)
        if name == 'envelope':
            return F.mse_loss(squared_envelope(d_sim), squared_envelope(d_obs))
        if name == 'huber':
            return huber_loss(d_sim - d_obs)
        if name in COMPARISONS:
            return COMPARISONS[name](to_image(d_sim), to_image(d_obs))
        if name in ('siamesefit', 'siamesefit_untrained'):
            return normalized_latent_loss(self.net, d_obs, d_sim)
        if name == 'mpbae':
            return global_latent_loss(self.encoder, d_obs, d_sim)
        if name in ('mpbaep', 'mpbaep_prog'):
            return patched_latent_loss(self.encoder, d_obs, d_sim)
        if name in CORRECTED:
            if noise is None:
                raise ValueError('%s needs the coloured-noise realization of the shot (noise_model)' % name)
            d_sim = d_sim + noise
            d_obs, d_sim = lowpass_time(d_obs, self.lp_band, self.dt), lowpass_time(d_sim, self.lp_band, self.dt)
            return normalized_latent_loss(self.encoder, d_obs, d_sim)
        if name in MAXIMA_DISTANCES:
            real, fake = to_image(d_obs), to_image(d_sim)
            o1 = self.encoder(real / torch.norm(real, p=2))
            o2 = self.encoder(fake / torch.norm(fake, p=2))
            return MAXIMA_DISTANCES[name](o2, o1)
        return normalized_latent_loss(self.encoder, d_obs, d_sim)

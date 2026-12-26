"""Records of the inverted shots simulated in the model of 2008, without and with its anisotropy, in place of the field
records (utils.field --data twin_iso or twin_vti): they show what an isotropic inversion recovers of a known model.

    python -m utils.volve_twins      # data/volve/prepared/twin_iso.npz and twin_vti.npz (4 min on the GPU)

twin_iso is simulated in the horizontal velocity of the model, twin_vti in its vertical velocity v0, epsilon and delta,
both with the pseudo-acoustic equations of a medium with a vertical symmetry axis (Duveneck et al. 2008) in
second-order form, p the horizontal and q the vertical stress,
    p_tt = v0^2 [(1 + 2 epsilon) p_xx + sqrt(1 + 2 delta) q_zz]
    q_tt = v0^2 [sqrt(1 + 2 delta) p_xx + q_zz]
on the grid of the inversions, eighth order in space, with a free surface at the top and damping on the sides and at
the bottom. The source is the wavelet that fits the field records at the near offsets, as in the inversions, and the
records keep the geometry and the flagged traces of the field records.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from utils import volve
from utils.field import WAVELET_EVERY, WAVELET_OFFSET, WAVELET_VELOCITY, WAVELET_WINDOW, bandpass

PAD = 80                 # cells of damping on the sides and at the bottom
SUB = 3                  # time steps per sample (4 ms / 3)
C8 = np.array([-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560])


def model_shots(v0, eps, delta, prep, source, batch=20, device='cuda'):
    """Records [nt, shots, nrec] of every shot of prep; source [nt] at the sampling of the records."""
    dt, dx = float(prep['dt']), volve.DX
    nt = len(source)
    h = dt / SUB
    S = np.fft.rfft(source, n=2 * nt)
    fine = np.fft.irfft(np.concatenate([S, np.zeros(nt * SUB - nt)]), n=2 * nt * SUB)[:nt * SUB] * SUB
    ext = lambda a: np.pad(a, ((0, PAD), (PAD, PAD)), mode='edge')
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)[None, None]
    v2 = t(ext(v0) ** 2 * h ** 2 / dx ** 2)
    a, b = t(ext(1 + 2 * eps)), t(np.sqrt(ext(1 + 2 * delta)))
    nz, nx = v2.shape[-2:]
    dist = np.maximum(np.maximum(PAD - np.arange(nx), np.arange(nx) - (nx - 1 - PAD)), 0)[None, :]
    dist = np.maximum(dist, np.maximum(np.arange(nz) - (nz - 1 - PAD), 0)[:, None])
    damp = t(np.exp(-(0.003 * dist) ** 2))
    kx = torch.tensor(C8, dtype=torch.float32, device=device).view(1, 1, 1, 9)
    kz = kx.view(1, 1, 9, 1)
    x_s, x_r = volve.geometry(prep, 'cpu')
    nodes = lambda x: (x / dx).round().long()
    out = np.zeros((nt,) + prep['gx'].shape, np.float32)
    src = torch.tensor(fine, dtype=torch.float32, device=device)
    with torch.no_grad():
        for i0 in range(0, len(x_s), batch):
            s, r = nodes(x_s[i0:i0 + batch]), nodes(x_r[i0:i0 + batch])
            n = len(s)
            k = torch.arange(n)
            p, q, pm, qm = (torch.zeros(n, 1, nz, nx, device=device) for _ in range(4))
            rec = torch.zeros(nt, n, r.shape[1], device=device)
            for it in range(nt * SUB):
                if it % SUB == 0:
                    rec[it // SUB] = q[k[:, None], 0, r[:, :, 0], r[:, :, 1] + PAD]
                pxx = F.conv2d(p, kx, padding=(0, 4))
                qzz = F.conv2d(q, kz, padding=(4, 0))
                pn = (2 * p - pm * damp + v2 * (a * pxx + b * qzz)) * damp
                qn = (2 * q - qm * damp + v2 * (b * pxx + qzz)) * damp
                pn[k, 0, s[:, 0, 0], s[:, 0, 1] + PAD] += src[it]
                qn[k, 0, s[:, 0, 0], s[:, 0, 1] + PAD] += src[it]
                p, pm, q, qm = pn, p, qn, q
            out[:, i0:i0 + n] = rec.cpu().numpy()
    assert np.isfinite(out).all()
    return out


def fit_wavelet(u, d, prep):
    """Filter W of the records u of a band-limited impulse to the records d on the near offsets, as in
    utils.field.estimate_wavelet; returns W * u [nt, shots, nrec]."""
    nt, dt = u.shape[0], float(prep['dt'])
    t, nfft = np.arange(nt) * dt, 2 * nt
    num, den = 0.0, 0.0
    for i in range(0, u.shape[1], WAVELET_EVERY):
        off = np.abs(prep['gx'][i] - prep['sx'][i])
        m = (off[None] < WAVELET_OFFSET) & (t[:, None] < off[None] / WAVELET_VELOCITY + WAVELET_WINDOW)
        U, D = np.fft.rfft(u[:, i] * m, n=nfft, axis=0), np.fft.rfft(d[:, i] * m, n=nfft, axis=0)
        num, den = num + (np.conj(U) * D).sum(1), den + (np.abs(U) ** 2).sum(1)
    W = num / (den + 1e-3 * den.max())
    return np.fft.irfft(np.fft.rfft(u, n=nfft, axis=0) * W[:, None, None], n=nfft, axis=0)[:nt].astype(np.float32)


def main():
    if all(os.path.exists(volve.PREPARED[k]) for k in ('twin_iso', 'twin_vti')):
        return
    prep = dict(np.load(volve.PREPARED['inverted']))
    nt, dt = prep['d_obs'].shape[0], float(prep['dt'])
    impulse = np.zeros(nt)
    impulse[int(round(0.2 / dt))] = 1.0
    impulse = bandpass(impulse, *volve.WAVELET_BAND, dt)
    field = bandpass(prep['d_obs'].astype(np.float64), *volve.WAVELET_BAND, dt)
    early = (np.arange(nt)[:, None, None] * dt < prep['t_direct'][None] - 0.15) & prep['valid'][None]
    v0, vh, eps, delta = (volve.load_model('cable_' + k).astype(np.float64) for k in ('v0', 'vh', 'epsilon', 'delta'))
    for name, medium in {'twin_iso': (vh, 0 * eps, 0 * eps), 'twin_vti': (v0, eps, delta)}.items():
        d = fit_wavelet(model_shots(*medium, prep, impulse), field, prep)
        scale = np.sqrt(np.mean(d[early].astype(np.float64) ** 2))      # rms 1 in the early arrivals, as the field data
        np.savez(volve.PREPARED[name], **{**prep, 'd_obs': (d / scale).astype(np.float32)})
        print('wrote', volve.PREPARED[name], flush=True)


if __name__ == '__main__':
    main()

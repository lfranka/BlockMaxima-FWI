"""Illumination of the reverse-time migrations of utils.volve_rtm, for the compensated images of Fig. 8 and of the
common-image gathers.

    python -m utils.volve_rtm_illum --rtm results/volve/rtm/gathers --out results/volve/rtm/illum --sets <sets>
    python -m utils.volve_rtm_illum --rtm results/volve/rtm/gathers --out results/volve/rtm/illum --sets <sets> \
        --side receiver

For every model of --rtm (its model.npy on the image grid and its wavelet.npy, so the source wavefield is the one of
the migration), the source wavefield of each shot of --sets is recorded on every second node of the image grid (25 m
in x and z) over the same part of the model as in the migration (the spread of the shot plus SURVEY_PAD on both
sides), and the illumination is the sum over shots and time of its square, interpolated bilinearly to the image grid.
With --side receiver, the illumination of the receiver side instead: the sum over the 240 receivers of the cable (the
same for every shot) of the energy of the wavefield of a point source at the receiver, on the whole model. The
product of the two approximates the diagonal of the Hessian (Plessix and Mulder, 2004), and the compensated image is
laplacian(image) / (product + EPS * max(product in the imaged zone)) (compensate).
Outputs in --out/<name>: illum.npy and illum25.npy (source side, image and 25 m grids), illum_rec.npy and
illum_rec25.npy (receiver side). They are derived from the Volve data and stay out of the archive of the results.
"""
import argparse
import os
import time

import deepwave
import numpy as np
import torch

from utils import volve
from utils.field import ORDER, PML, SURVEY_PAD
from utils.volve_rtm import load_records

STEP = 2    # record every STEP-th node of the image grid
EPS = 0.01  # stabilization, fraction of the largest illumination in the imaged zone
ZONE = ((0.3, 3.5), (3.0, 11.0))   # km, (z, x) of the imaged zone (Fig. 8)


def compensate(img, illum, dx=12.5, eps=EPS):
    """img [..., nz, nx] / (illum + eps * max of illum in ZONE)."""
    nz, nx = illum.shape
    z, x = np.arange(nz) * dx / 1e3, np.arange(nx) * dx / 1e3
    sel = ((z >= ZONE[0][0]) & (z <= ZONE[0][1]))[:, None] & ((x >= ZONE[1][0]) & (x <= ZONE[1][1]))[None]
    return img / (illum + eps * illum[sel].max())


def illumination(model, dx, wavelet, x_s, sx, gx, dt, device):
    nz, nx = model.shape
    zr = np.arange(0, nz, STEP)
    xr_all = np.arange(0, nx, STEP)
    illum = np.zeros((len(zr), len(xr_all)))
    src = torch.tensor(wavelet, device=device).view(-1, 1, 1)
    prop = deepwave.scalar.Propagator({'vp': model}, dx, PML, ORDER, [None, None, 0.0, 0.0])
    x_max = (nx - 1) * dx
    for i in range(len(sx)):
        lo = max(0.0, min(sx[i], gx[i].min()) - SURVEY_PAD)
        hi = min(x_max, max(sx[i], gx[i].max()) + SURVEY_PAD)
        cols = np.nonzero((xr_all * dx >= lo - 1e-3) & (xr_all * dx <= hi + 1e-3))[0]
        zz, xx = np.meshgrid(zr * dx, xr_all[cols] * dx, indexing='ij')
        x_r = torch.tensor(np.stack([zz.ravel(), xx.ravel()], -1)[None], dtype=torch.float32, device=device)
        with torch.no_grad():
            u = prop(src, x_s[i:i + 1], x_r, dt)[:, 0]                  # [nt, nrec]
            e = (u.double() ** 2).sum(0).cpu().numpy().reshape(len(zr), len(cols))
        illum[:, cols] += e
        del u
    full = torch.nn.functional.interpolate(torch.tensor(illum)[None, None], size=(nz, nx), mode='bilinear',
                                           align_corners=True)[0, 0].numpy()
    return full, illum


def receiver_illumination(model, dx, wavelet, x_r, dt, device):
    """Sum over the receivers of the cable (fixed for all shots) of the energy of the wavefield of a point source at
    the receiver with the same wavelet, on the whole model (every shot is recorded by the whole cable)."""
    nz, nx = model.shape
    zr, xr = np.arange(0, nz, STEP), np.arange(0, nx, STEP)
    zz, xx = np.meshgrid(zr * dx, xr * dx, indexing='ij')
    grid = torch.tensor(np.stack([zz.ravel(), xx.ravel()], -1)[None], dtype=torch.float32, device=device)
    src = torch.tensor(wavelet, device=device).view(-1, 1, 1)
    prop = deepwave.scalar.Propagator({'vp': model}, dx, PML, ORDER, [None, None, None, None])
    illum = np.zeros((len(zr), len(xr)))
    for i in range(len(x_r)):
        with torch.no_grad():
            u = prop(src, x_r[i].view(1, 1, 2), grid, dt)[:, 0]
            illum += (u.double() ** 2).sum(0).cpu().numpy().reshape(len(zr), len(xr))
        del u
    full = torch.nn.functional.interpolate(torch.tensor(illum)[None, None], size=(nz, nx), mode='bilinear',
                                           align_corners=True)[0, 0].numpy()
    return full, illum


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rtm', required=True, help='folder of a utils.volve_rtm run (model.npy and wavelet.npy)')
    p.add_argument('--names', nargs='*', default=None)
    p.add_argument('--sets', default='inverted,heldout,validation')
    p.add_argument('--band', default='4-20')
    p.add_argument('--tmax', type=float, default=5.0)
    p.add_argument('--dx', type=float, default=12.5)
    p.add_argument('--max-shots', type=int, default=None)
    p.add_argument('--side', choices=('source', 'receiver'), default='source')
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    band = tuple(float(v) for v in args.band.split('-'))
    _, sx, gx, _, _, dt = load_records(args.sets.split(','), band, args.tmax)
    if args.max_shots:
        keep = np.linspace(0, len(sx) - 1, args.max_shots).round().astype(int)
        sx, gx = sx[keep], gx[keep]
    prep = dict(np.load(volve.PREPARED['inverted']))
    prep.update(sx=sx, gx=gx)
    x_s, x_r = volve.geometry(prep, device)
    x_cable = torch.unique(x_r.reshape(-1, 2), dim=0)
    tag = '' if args.side == 'source' else '_rec'
    names = args.names or sorted(n for n in os.listdir(args.rtm) if os.path.isdir(os.path.join(args.rtm, n)))
    t0 = time.time()
    for name in names:
        o = os.path.join(args.out, name)
        if args.skip_existing and os.path.exists(os.path.join(o, 'illum%s.npy' % tag)):
            print('done:', o)
            continue
        model = torch.tensor(np.load(os.path.join(args.rtm, name, 'model.npy')), device=device)
        wavelet = np.load(os.path.join(args.rtm, name, 'wavelet.npy'))
        if args.side == 'source':
            full, coarse = illumination(model, args.dx, wavelet, x_s, sx, gx, dt, device)
        else:
            full, coarse = receiver_illumination(model, args.dx, wavelet, x_cable, dt, device)
        os.makedirs(o, exist_ok=True)
        np.save(os.path.join(o, 'illum%s.npy' % tag), full.astype(np.float32))
        np.save(os.path.join(o, 'illum%s25.npy' % tag), coarse.astype(np.float32))
        print('%-22s done  %.1f min, peak GPU memory %.2f GiB' % (name, (time.time() - t0) / 60,
                                                                  torch.cuda.max_memory_allocated() / 2 ** 30),
              flush=True)


if __name__ == '__main__':
    main()

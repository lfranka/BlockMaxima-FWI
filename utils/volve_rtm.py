"""Reverse-time migration of the Volve line in the starting and inverted models: the images of the offset classes
and their stack (Fig. 6 of the article and the common-image gathers of Fig. S7 of the supplementary material).

    python -m utils.volve_rtm --out results/volve/rtm/stack --models vh2008=start:vh2008 \
        proposed_vh2008=run:proposed:vh2008 proposed_vh2008_s1=run:proposed:vh2008:1
    python -m utils.volve_rtm --out results/volve/rtm/gathers --classes 0-500,500-1000,...,4500-5000 --models ...

For every model, with the same steps:
  1. the model (25 m grid) is interpolated bilinearly to a grid of --dx (12.5 m), so that the 8th-order stencil has
     about 6 cells per wavelength in the water at 20 Hz;
  2. the records of the shots of --sets (inverted, held-out and validation shots: one shot every 400 m in each set,
     the three sets interleaved) are brought to the scale of the inverted set, band-passed to --band and cut to
     --tmax seconds; flagged traces are zeroed;
  3. the source wavelet is estimated in that model by least squares in --band (utils.field.estimate_wavelet: near
     offsets, direct wave included);
  4. every record is muted before the direct wave in the water plus MUTE_DELAY, with a cosine taper of MUTE_TAPER,
     which removes the direct wave and the diving waves and refractions that precede it and keeps the reflections;
  5. for each offset class of --classes, the image is the gradient, with respect to the velocity, of
     -sum(d_sim * d_mute * mask_class) over all shots, i.e. the cross-correlation of the source wavefield with the
     back-propagated muted records of that class (the adjoint of the Born operator); one forward modelling per shot,
     one backward per class. The stack is the sum of the classes; the Laplacian removes the low wavenumbers of the
     backscattering at sharp contrasts.
Models: start:<name> (utils.volve.starting_model) or run:<method>:<start>[:<seed>] (model_final.npy of the run of
protocol 'main', utils.field.run_dir) or a path to a model on the 25 m grid.
Outputs in --out/<name>: classes.npy [n_classes, nz, nx] (raw images of the offset classes), stack.npy, stack_lap.npy,
classes_lap.npy, model.npy (on the image grid), wavelet.npy; config.json in --out.
The images are derived from the Volve data, which are not distributed: they stay out of the repository and of the
archive of the results.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from utils import field, volve
from utils.field import bandpass, estimate_wavelet, propagator

MUTE_DELAY = 0.10   # s after the direct wave in the water
MUTE_TAPER = 0.10   # s
DX_IMAGE = 12.5     # m, grid of the images
CLASSES = ((0, 1500), (1500, 3500), (3500, 5500), (5500, 7500), (7500, 9100))   # m, absolute offset


def load_model(spec):
    """start:<name>, run:<method>:<start>[:<seed>] or a path to a model on the 25 m grid."""
    if spec.startswith('start:'):
        return volve.starting_model(spec[6:]).astype(np.float32)
    if spec.startswith('run:'):
        parts = spec[4:].split(':')
        seed = int(parts[2]) if len(parts) > 2 else 0
        spec = os.path.join(field.run_dir(parts[0], parts[1], seed=seed), 'model_final.npy')
    return np.load(spec).astype(np.float32)


def laplacian(img):
    lap = np.zeros_like(img)
    lap[..., 1:-1, 1:-1] = (img[..., 2:, 1:-1] + img[..., :-2, 1:-1] + img[..., 1:-1, 2:] + img[..., 1:-1, :-2]
                            - 4 * img[..., 1:-1, 1:-1])
    return lap


def load_records(sets, band, tmax):
    """Records [nt, shots, 240] of the sets (scale of the inverted set), band-passed and cut, with sx, gx, t_direct
    and valid, the shots sorted along the line."""
    ref_scale = float(np.load(volve.PREPARED['inverted'])['scale'])
    d, sx, gx, td, valid = [], [], [], [], []
    for s in sets:
        p = np.load(volve.PREPARED[s])
        dt = float(p['dt'])
        nt = int(round(tmax / dt))
        x = p['d_obs'].astype(np.float64) * (ref_scale / float(p['scale']))
        d.append(bandpass(x, band[0], band[1], dt)[:nt] * p['valid'][None])
        sx.append(p['sx'])
        gx.append(p['gx'])
        td.append(p['t_direct'])
        valid.append(p['valid'])
    d, sx, gx, td, valid = (np.concatenate(d, 1), np.concatenate(sx), np.concatenate(gx), np.concatenate(td),
                            np.concatenate(valid))
    o = np.argsort(sx)
    return d[:, o].astype(np.float32), sx[o], gx[o], td[o], valid[o], dt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', required=True,
                   help='name=start:<start> | name=run:<method>:<start>[:<seed>] | name=path.npy')
    p.add_argument('--sets', default='inverted,heldout,validation')
    p.add_argument('--band', default='4-20')
    p.add_argument('--dx', type=float, default=DX_IMAGE)
    p.add_argument('--tmax', type=float, default=5.0)
    p.add_argument('--classes', default=None,
                   help='offset classes in m, e.g. 0-500,500-1000 (default: CLASSES)')
    p.add_argument('--wavelet-every', type=int, default=10)
    p.add_argument('--max-shots', type=int, default=None, help='test: use this many shots spread along the line')
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False

    band = tuple(float(v) for v in args.band.split('-'))
    d_band, sx, gx, t_direct, valid, dt = load_records(args.sets.split(','), band, args.tmax)
    if args.max_shots:
        keep = np.linspace(0, len(sx) - 1, args.max_shots).round().astype(int)
        d_band, sx, gx, t_direct, valid = d_band[:, keep], sx[keep], gx[keep], t_direct[keep], valid[keep]
    nt, n_shots, nrec = d_band.shape
    t = np.arange(nt) * dt
    ramp = np.clip((t[:, None, None] - (t_direct + MUTE_DELAY)[None]) / MUTE_TAPER, 0.0, 1.0)
    mute = (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32)               # [t, shot, rec]
    d_mute = torch.tensor(d_band * mute, device=device)
    classes = CLASSES if args.classes is None else tuple(tuple(float(v) for v in c.split('-'))
                                                         for c in args.classes.split(','))
    off = np.abs(gx - sx[:, None])
    cls_mask = torch.tensor(np.stack([(off >= a) & (off < b) for a, b in classes]).astype(np.float32),
                            device=device)                                      # [class, shot, rec]

    prep = dict(np.load(volve.PREPARED['inverted']))
    prep.update(sx=sx, gx=gx)
    x_s, x_r = volve.geometry(prep, device)
    json.dump(dict(vars(args), shots=n_shots, nt=nt, dt=dt, mute_delay=MUTE_DELAY, mute_taper=MUTE_TAPER,
                   classes=classes), open(os.path.join(args.out, 'config.json'), 'w'), indent=1)

    t_start = time.time()
    for spec in args.models:
        name, path = spec.split('=', 1)
        o = os.path.join(args.out, name)
        if args.skip_existing and os.path.exists(os.path.join(o, 'stack.npy')):
            print('done:', o)
            continue
        m25 = load_model(path)
        nz, nx = m25.shape
        r = int(round(volve.DX / args.dx))
        m = torch.nn.functional.interpolate(torch.tensor(m25)[None, None], size=((nz - 1) * r + 1, (nx - 1) * r + 1),
                                            mode='bilinear', align_corners=True)[0, 0].to(device)
        w = estimate_wavelet(m, args.dx, d_band, x_s, x_r, sx, gx, dt, band, range(0, n_shots, args.wavelet_every),
                             device)
        if not np.isfinite(w).all():
            raise RuntimeError('wavelet of %s is not finite: no estimating shot has offsets below the limit' % name)
        src = torch.tensor(w, device=device).view(-1, 1, 1)
        model = torch.nn.Parameter(m.clone())
        images = torch.zeros((len(classes),) + tuple(m.shape), device=device)
        for i in range(n_shots):
            d_sim = propagator(model, args.dx)(src, x_s[i:i + 1], x_r[i:i + 1], dt)
            for k in range(len(classes)):
                if cls_mask[k, i].sum() == 0:
                    continue
                loss = -torch.sum(d_sim * (d_mute[:, i:i + 1] * cls_mask[k, i]))
                g, = torch.autograd.grad(loss, model, retain_graph=k < len(classes) - 1)
                images[k] += g.detach()
            del d_sim
            if i % 20 == 0:
                print('%-16s shot %3d/%d  %.0f s' % (name, i, n_shots, time.time() - t_start), flush=True)
        cls = images.cpu().numpy().astype(np.float64)
        stack = cls.sum(0)
        os.makedirs(o, exist_ok=True)
        np.save(os.path.join(o, 'classes.npy'), cls.astype(np.float32))
        np.save(os.path.join(o, 'classes_lap.npy'), laplacian(cls).astype(np.float32))
        np.save(os.path.join(o, 'stack.npy'), stack.astype(np.float32))
        np.save(os.path.join(o, 'stack_lap.npy'), laplacian(stack).astype(np.float32))
        np.save(os.path.join(o, 'model.npy'), m.cpu().numpy())
        np.save(os.path.join(o, 'wavelet.npy'), w)
        print('%-16s done  %.1f min, peak GPU memory %.2f GiB' % (name, (time.time() - t_start) / 60,
                                                                    torch.cuda.max_memory_allocated() / 2 ** 30),
              flush=True)
    print('complete in %.1f min' % ((time.time() - t_start) / 60))


if __name__ == '__main__':
    main()

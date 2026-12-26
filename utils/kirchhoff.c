/* Two-dimensional prestack Kirchhoff depth migration in an isotropic model, compiled by utils/kirchhoff.py:
     gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC kirchhoff.c -o libkirchhoff.so -lm */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

/* First-arrival traveltime from (zs, xs) in the slowness s[nz][nx] (square cells of h m): factored eikonal equation
   T = T0 tau, T0 = s0 r, solved by fast sweeping with first-order upwind differences. */
static void eikonal_one(int nz, int nx, double h, const float *s, double zs, double xs, float *Tout, int niter) {
    size_t n = (size_t)nz * nx;
    double *tau = malloc(n * sizeof(double)), *T0 = malloc(n * sizeof(double));
    double *gx = malloc(n * sizeof(double)), *gz = malloc(n * sizeof(double));
    int iz0 = (int)floor(zs / h), ix0 = (int)floor(xs / h);
    if (iz0 > nz - 2) iz0 = nz - 2;
    if (ix0 > nx - 2) ix0 = nx - 2;
    double fz = zs / h - iz0, fx = xs / h - ix0;
#define S(i, j) s[(size_t)(i) * nx + (j)]
    double s0 = (1 - fz) * ((1 - fx) * S(iz0, ix0) + fx * S(iz0, ix0 + 1)) +
                fz * ((1 - fx) * S(iz0 + 1, ix0) + fx * S(iz0 + 1, ix0 + 1));
    for (int i = 0; i < nz; i++) for (int j = 0; j < nx; j++) {
        size_t k = (size_t)i * nx + j;
        double dz = i * h - zs, dx = j * h - xs, r = sqrt(dz * dz + dx * dx);
        T0[k] = s0 * r;
        gx[k] = r > 0 ? s0 * dx / r : 0;
        gz[k] = r > 0 ? s0 * dz / r : 0;
        tau[k] = 1e9;
    }
    for (int i = iz0 - 1; i <= iz0 + 2; i++) for (int j = ix0 - 1; j <= ix0 + 2; j++)
        if (i >= 0 && i < nz && j >= 0 && j < nx) tau[(size_t)i * nx + j] = 0.5 * (s0 + S(i, j)) / s0;
    for (int it = 0; it < 4 * niter; it++) {
        int zu = (it & 1) == 0, xu = (it & 2) == 0;
        for (int a = 0; a < nz; a++) {
            int i = zu ? a : nz - 1 - a;
            for (int b = 0; b < nx; b++) {
                int j = xu ? b : nx - 1 - b;
                size_t k = (size_t)i * nx + j;
                if (i >= iz0 - 1 && i <= iz0 + 2 && j >= ix0 - 1 && j <= ix0 + 2) continue;
                double sl = s[k], cur = tau[k] * T0[k], best = cur;
                /* upwind neighbour in each direction */
                double tz = 1e18, tx = 1e18;
                int dzs = 0, dxs = 0;
                size_t kz = 0, kx = 0;
                if (i > 0 && tau[k - nx] < 1e8) { tz = tau[k - nx] * T0[k - nx]; dzs = 1; kz = k - nx; }
                if (i < nz - 1 && tau[k + nx] < 1e8 && tau[k + nx] * T0[k + nx] < tz) {
                    tz = tau[k + nx] * T0[k + nx]; dzs = -1; kz = k + nx;
                }
                if (j > 0 && tau[k - 1] < 1e8) { tx = tau[k - 1] * T0[k - 1]; dxs = 1; kx = k - 1; }
                if (j < nx - 1 && tau[k + 1] < 1e8 && tau[k + 1] * T0[k + 1] < tx) {
                    tx = tau[k + 1] * T0[k + 1]; dxs = -1; kx = k + 1;
                }
                if (!dzs && !dxs) continue;
                if (dzs && tz + h * sl < best) best = tz + h * sl;
                if (dxs && tx + h * sl < best) best = tx + h * sl;
                if (dzs && dxs) {
                    /* T_x = gx tau + T0 dxs (tau - tau_nb) / h = A tau - B, same in z */
                    double A = gx[k] + dxs * T0[k] / h, B = dxs * T0[k] / h * tau[kx];
                    double C = gz[k] + dzs * T0[k] / h, D = dzs * T0[k] / h * tau[kz];
                    double qa = A * A + C * C, qb = -2 * (A * B + C * D), qc = B * B + D * D - sl * sl;
                    double disc = qb * qb - 4 * qa * qc;
                    if (disc >= 0) {
                        double t = (-qb + sqrt(disc)) / (2 * qa), Tn = t * T0[k];
                        int upwind = Tn >= tz && Tn >= tx && dxs * (A * t - B) >= -1e-12 && dzs * (C * t - D) >= -1e-12;
                        if (upwind && Tn < best) best = Tn;
                    }
                }
                if (best < cur) tau[k] = best / T0[k];
            }
        }
    }
    for (size_t k = 0; k < n; k++) Tout[k] = (float)(tau[k] * T0[k]);
    free(tau); free(T0); free(gx); free(gz);
}

/* Tables [ns][nxi][nzi] at the image points (z = iz dz, x = x0 + ix dx) by bilinear interpolation: the traveltime T and
   the angle phi of its gradient to the vertical. */
void tables(int nz, int nx, double h, const float *s, int ns, const double *zs, const double *xs, int nxi, int nzi,
            double x0, double dx, double dz, float *T, float *phi, int niter, int nthreads) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int q = 0; q < ns; q++) {
        float *t = malloc((size_t)nz * nx * sizeof(float));
        eikonal_one(nz, nx, h, s, zs[q], xs[q], t, niter);
        for (int ix = 0; ix < nxi; ix++) for (int iz = 0; iz < nzi; iz++) {
            double gx = (x0 + ix * dx) / h, gz = iz * dz / h;
            int j = (int)gx, i = (int)gz;
            if (j > nx - 2) j = nx - 2;
            if (i > nz - 2) i = nz - 2;
            double fx = gx - j, fz = gz - i;
            size_t k = (size_t)i * nx + j;
            double t00 = t[k], t01 = t[k + 1], t10 = t[k + nx], t11 = t[k + nx + 1];
            size_t o = ((size_t)q * nxi + ix) * nzi + iz;
            T[o] = (float)((1 - fz) * ((1 - fx) * t00 + fx * t01) + fz * ((1 - fx) * t10 + fx * t11));
            double dTx = (1 - fz) * (t01 - t00) + fz * (t11 - t10), dTz = (1 - fx) * (t10 - t00) + fx * (t11 - t01);
            phi[o] = (float)atan2(dTx, dTz);
        }
        free(t);
    }
}

/* Migration to common-offset image gathers. data [nbank][ntr][nt], low-passed at fbank (ascending); every trace has the
   index of its source and receiver table. image, fold and angle [noff][nxi][nzi]: weighted sum, sum of the weights of
   the traces whose dip is below 8 degrees, and their mean half-opening angle (degrees). */
void migrate(int nbank, long ntr, int nt, double dt, const float *data, const double *fbank, const int *isrc,
             const int *irec, const double *xsrc, const double *xrec, int nsrc, int nrec, const float *Ts,
             const float *Fs, const float *Tr, const float *Fr, int nxi, int nzi, double x0, double dx, double dz,
             int noff, double doff, double spacing, double dip0, double dip1, double amax, double vsurf, float *image,
             float *fold, float *angle, int nthreads) {
    const double D = M_PI / 180;
#pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
    for (int ix = 0; ix < nxi; ix++) {
        double x = x0 + ix * dx;
        float *Ps = malloc((size_t)nsrc * nzi * sizeof(float)), *Pr = malloc((size_t)nrec * nzi * sizeof(float));
        for (int w = 0; w < 2; w++) {               /* dT / dx at the surface, from the neighbouring tables */
            int n = w ? nrec : nsrc;
            const double *xx = w ? xrec : xsrc;
            const float *T = w ? Tr : Ts;
            float *P = w ? Pr : Ps;
            for (int q = 0; q < n; q++) {
                int a = q > 0 ? q - 1 : q, b = q < n - 1 ? q + 1 : q;
                double d = xx[b] - xx[a];
                const float *ta = T + ((size_t)a * nxi + ix) * nzi, *tb = T + ((size_t)b * nxi + ix) * nzi;
                for (int iz = 0; iz < nzi; iz++)
                    P[(size_t)q * nzi + iz] = fabs(d) > 1 ? (float)((tb[iz] - ta[iz]) / d) : 0;
            }
        }
        for (long k = 0; k < ntr; k++) {
            double xs = xsrc[isrc[k]], xr = xrec[irec[k]], off = fabs(xs - xr), mid = 0.5 * (xs + xr);
            int io = (int)(off / doff);
            if (io >= noff) continue;
            if (fabs(x - mid) > nzi * dz * tan(dip1 * D) + 0.5 * off) continue;
            size_t is = ((size_t)isrc[k] * nxi + ix) * nzi, ir = ((size_t)irec[k] * nxi + ix) * nzi;
            size_t o = ((size_t)io * nxi + ix) * nzi;
            const float *ts = Ts + is, *tr = Tr + ir, *fs = Fs + is, *fr = Fr + ir;
            const float *ps = Ps + (size_t)isrc[k] * nzi, *pr = Pr + (size_t)irec[k] * nzi;
            float *im = image + o, *fo = fold + o, *an = angle + o;
            for (int iz = 0; iz < nzi; iz++) {
                double dip = fabs(0.5 * (fs[iz] + fr[iz])) / D, th = fabs(0.5 * (fs[iz] - fr[iz])) / D;
                if (dip > dip1 || th > amax) continue;
                double t = (ts[iz] + tr[iz]) / dt;
                int it = (int)t;
                if (it < 1 || it > nt - 3) continue;
                /* taper of the dips, obliquity at the surface, 2.5-D spreading */
                double w = dip > dip0 ? 0.5 + 0.5 * cos(M_PI * (dip - dip0) / (dip1 - dip0)) : 1.0;
                double cs = 1 - ps[iz] * ps[iz] * vsurf * vsurf, cr = 1 - pr[iz] * pr[iz] * vsurf * vsurf;
                w *= sqrt((cs > 0.01 ? cs : 0.01) * (cr > 0.01 ? cr : 0.01));
                w *= sqrt((ts[iz] + tr[iz]) / (ts[iz] * tr[iz] + 1e-3));
                /* anti-aliasing: the copy of the data below the highest frequency sampled by the traces */
                double fm = 0.5 / (spacing * fabs(ps[iz] + pr[iz]) + 1e-9);
                int b = nbank - 1;
                while (b > 0 && fbank[b] > fm) b--;
                const float *d = data + ((size_t)b * ntr + k) * nt + it - 1;
                double f = t - it;                  /* cubic Lagrange */
                double v = d[0] * (-f * (f - 1) * (f - 2) / 6) + d[1] * ((f + 1) * (f - 1) * (f - 2) / 2) +
                           d[2] * (-(f + 1) * f * (f - 2) / 2) + d[3] * ((f + 1) * f * (f - 1) / 6);
                im[iz] += (float)(w * v);
                if (dip < 8) { fo[iz] += (float)w; an[iz] += (float)(w * th); }
            }
        }
        free(Ps); free(Pr);
    }
    size_t n = (size_t)noff * nxi * nzi;
#pragma omp parallel for num_threads(nthreads)
    for (size_t k = 0; k < n; k++) if (fold[k] > 0) angle[k] /= fold[k];
}

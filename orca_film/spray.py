"""Splash water for the leap: about a million droplets thrown as jets and
fingers, followed analytically (gravity + air drag) and drawn in numpy as an
optical depth, so thin veils glow against the sun and dense water goes grey."""
import os
import numpy as np
from scipy.ndimage import gaussian_filter
from common import *

G = 5.0                              # gravity of the slow-motion leap (m/s2)
WIND = np.array([.55, .10, .0])
PATH = os.path.join(OUT, "spray.npz")


def jets(rng, n_jets, per, origin, velocity, t0, spread=.10, along=.45, mist=.35):
    """Fingers of water. origin/velocity/t0: arrays (n_jets, ...). Within a jet
    the speeds differ, so it stretches, tears and leaves mist behind."""
    cnt = np.maximum((per * rng.gamma(1.1, 1 / 1.1, n_jets)).astype(int), 4)
    j = np.repeat(np.arange(n_jets), cnt); n = len(j)
    sp = np.linalg.norm(velocity, axis=1)[j]
    q = 1 - along * rng.power(1.6, n)[:, None]
    V = velocity[j] * q + rng.normal(0, 1, (n, 3)) * (spread * sp * rng.gamma(1.2, .5, n))[:, None]
    P = origin[j] + rng.normal(0, .035, (n, 3))
    t = t0[j] + rng.exponential(.045, n)
    m = rng.uniform(size=n) < mist
    # radius of a droplet, or of a puff of mist
    r = np.where(m, .012 + .040 * rng.power(.8, n), .0016 + .0075 * rng.power(.22, n))
    k = np.where(m, rng.uniform(1.3, 3.2, n), .10 + .0009 / r)
    w = np.where(m, .030 * rng.gamma(1.5, .7, n), rng.lognormal(0, .55, n))
    return P, V, t, r, k, w


def save(groups):
    a = [np.concatenate(x).astype(np.float32) for x in zip(*groups)]
    tmp = f"{PATH}.{os.getpid()}.npz"
    np.savez(tmp, *a); os.replace(tmp, PATH)


_d = None


def draw(img, z, meta, t, shutter=.32 / FPS):
    """Composite the droplets of time t over the picture."""
    global _d
    if _d is None:
        f = np.load(PATH); _d = [f[k] for k in f.files]
    P0, V0, t0, r, k, w = _d
    h, wd, _ = img.shape
    M = np.array(meta["m"]); o = M[:3, 3]; R = M[:3, :3]
    fpx = meta["lens"] / 36 * wd
    sun = np.array(meta["sun"])
    lay = [np.zeros(h * wd) for _ in range(5)]                   # optical depth, by apparent size
    SIG = [.45, 1.0, 2.2, 4.6, 9.5]
    live = (t0 < t) & (t - t0 < 4)
    P0, V0, t0, r, k, w = (x[live] for x in (P0, V0, t0, r, k, w))
    mist = k > 1.2

    def where(s):
        """Position on the picture at time offset s."""
        a = np.maximum(t + s - t0, 0)[:, None]
        kk = k[:, None]; e = (1 - np.exp(-kk * a)) / kk
        P = P0 + V0 * e + WIND * (a - e) - np.array([0, 0, G]) * (a - e) / kk
        c = (P - o) @ R
        d = np.maximum(-c[:, 2], .1)
        return P, d, wd / 2 + fpx * c[:, 0] / d, h / 2 - fpx * c[:, 1] / d, a[:, 0]
    _, d0, x0, y0, _ = where(-shutter / 2); _, d1, x1, y1, a = where(shutter / 2)
    seen = (np.minimum(d0, d1) > .5) & (np.maximum(x0, x1) > 0) & (np.minimum(x0, x1) < wd) & (np.maximum(y0, y1) > 0) & (np.minimum(y0, y1) < h)
    P0, V0, t0, r, k, w, mist, d0, d1, x0, x1, y0, y1, a = (q[seen] for q in (P0, V0, t0, r, k, w, mist, d0, d1, x0, x1, y0, y1, a))
    mz = (P0[:, 2] + V0[:, 2] * (1 - np.exp(-k * a)) / k - G * (a - (1 - np.exp(-k * a)) / k) / k) > -.05
    size = r * (1 + .6 * a * mist) * fpx / d1
    area = np.minimum(np.pi * (r * fpx / d1) ** 2 * w, 40) * smooth(.5, 1.6, d1) * smooth(0, .04, a) * mz
    # streaks: as many samples as the motion needs, never a dotted line
    ns = np.clip(np.ceil(np.hypot(x1 - x0, y1 - y0) / np.maximum(size * .8, .9)).astype(int), 1, 60)
    i = np.repeat(np.arange(len(ns)), ns)
    u = (np.arange(len(i)) - np.repeat(np.cumsum(ns) - ns, ns) + .5) / ns[i]
    xi, yi, di = x0[i] + (x1 - x0)[i] * u, y0[i] + (y1 - y0)[i] * u, d1[i]
    ok = (xi > 1) & (xi < wd - 2) & (yi > 1) & (yi < h - 2)
    i, xi, yi, di = i[ok], xi[ok], yi[ok], di[ok]
    ok = di < z[np.round(yi - .5).astype(int), np.round(xi - .5).astype(int)] + .05
    i, xi, yi = i[ok], xi[ok], yi[ok]
    i0, j0 = np.floor(yi - .5).astype(int).clip(0, h - 2), np.floor(xi - .5).astype(int).clip(0, wd - 2)
    fx, fy = xi - .5 - j0, yi - .5 - i0
    ta, L = area[i] / ns[i], np.digitize(size, [.9, 2.0, 4.2, 9.0])[i]
    for l in range(5):
        q = L == l
        if q.any():
            for dy, dx, ww in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
                lay[l] += np.bincount((i0[q] + dy) * wd + j0[q] + dx, (ta * ww)[q], h * wd)
    drops = gaussian_filter(lay[0].reshape(h, wd), SIG[0]) + gaussian_filter(lay[1].reshape(h, wd), SIG[1])
    veil = sum(gaussian_filter(l.reshape(h, wd), s) for l, s in zip(lay[2:], SIG[2:]))
    tau = drops * 1.0 + veil
    # single scattering: bright towards the sun, dimmed by the water in front of it
    X, Y = np.meshgrid((np.arange(wd) + .5 - wd / 2) / fpx, (h / 2 - np.arange(h) - .5) / fpx)
    v = np.stack([X, Y, -np.ones_like(X)], -1); v /= np.linalg.norm(v, axis=-1, keepdims=True)
    mu = np.clip(v @ (R.T @ sun), 0, 1)
    ph = .30 + .9 * mu ** 8 + 3.2 * mu ** 60
    thick = gaussian_filter(tau, 5)
    # the animal stands between the sun and the water in front of it
    Pw = o[2] + (v @ R.T)[..., 2] * z / np.maximum(-v[..., 2], .1)
    body = gaussian_filter(((z < 25) & (Pw > .45)).astype(float), 2.0 * wd / 1440)
    s_ = body.copy(); fall = np.exp(-1 / (26 * wd / 1440))            # and its shadow falls towards us on the splash
    for q in range(1, h):
        s_[q] = np.maximum(s_[q], s_[q - 1] * fall)
    body = gaussian_filter(np.maximum(body, .85 * s_), (3 * wd / 1440, 1.5 * wd / 1440)) * (1 - .8 * float(smooth(2.75, 3.1, t)))
    ph = ph * (1 - .88 * body)
    relief = np.clip(tau / (gaussian_filter(tau, 9 * wd / 1440) + .05), .35, 1.6) ** .6      # lumps and hollows of dense water
    lit = np.array([1.0, .66, .36]) * 1.25 * (ph * (.12 + .88 * np.exp(-.7 * thick)) * relief)[..., None]
    sky = np.array([.36, .33, .40]) * ((1.0 - .35 * (1 - np.exp(-.5 * thick))) * (1 - .45 * body) * relief)[..., None]
    al = (1 - np.exp(-tau))[..., None]
    out = img * (1 - al) + (lit + sky) * al
    return out + np.array([1, .72, .42]) * (.10 * ph * np.minimum(drops, 2))[..., None]

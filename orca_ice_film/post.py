"""Finishing pass in numpy: volumetric god rays (ray-marched through the caustic
field using the depth pass), bloom, eyelids, lens, colour grade and grain."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
import OpenEXR
import ice
from PIL import Image
from common import *


def load(p, crisp=0.0):
    """crisp 0..1: how much of the undenoised picture to mix back in; keeps single hairs sharp, reads as film grain."""
    ch = {k: v for part in OpenEXR.File(p, separate_channels=True).parts for k, v in part.channels.items()}
    g = lambda e: np.asarray(next(v.pixels for k, v in ch.items() if k.endswith(e)), np.float32)
    c = np.nan_to_num(np.stack([g("Combined.R"), g("Combined.G"), g("Combined.B")], -1))
    if crisp and any("Noisy" in k for k in ch):
        n = np.nan_to_num(np.stack([g("Noisy Image." + k) for k in "RGB"], -1))
        c = c + crisp * (np.minimum(n, c * 4 + .2) - c)                    # without its fireflies
    return c, g("Depth.Z")


_c = None


def god_rays(img, z, meta, frame):
    """March every view ray through the water and add sun light scattered
    towards the eye. The light field is the same caustic loop used in 3D."""
    global _c
    if _c is None:
        import ocean
        c = ocean.caustics()
        _c = np.stack([gaussian_filter(np.asarray(x, np.float32), 5, mode="wrap") for x in c[::2]])
        _c = np.clip(_c / _c.mean(), 0, 4) ** 1.9
        _c /= _c.mean()
    cfg = meta["rays"]
    h, w = z.shape
    q = 4
    zz = np.minimum(z, 1e4)
    zs = zz[: h // q * q, : w // q * q].reshape(h // q, q, w // q, q).mean((1, 3))
    hh, ww = zs.shape
    M = np.array(meta["m"])
    sx = 18.0 / meta["lens"]
    X, Y = np.meshgrid((np.arange(ww) + .5) / ww * 2 - 1, 1 - (np.arange(hh) + .5) / hh * 2)
    d = np.stack([X * sx, Y * sx * h / w, -np.ones_like(X)], -1)
    ln = np.linalg.norm(d, axis=-1)
    d = (d / ln[..., None]) @ M[:3, :3].T
    o = M[:3, 3]
    far = np.minimum(zs * ln, 42.0)
    up = d[..., 2] > 1e-3
    far = np.where(up, np.minimum(far, (-.1 - o[2]) / np.where(up, d[..., 2], 1)), far)
    sun = np.array(meta["sun"])
    mu = d @ sun
    phase = .22 + 1.5 * np.clip(mu, 0, 1) ** 6 + 2.6 * np.clip(mu, 0, 1) ** 40
    S = 44
    acc = np.zeros_like(far)
    rng = np.random.default_rng(1)                       # static dither hides banding
    j = gaussian_filter(rng.uniform(0, 1, far.shape), 0)
    fi = (frame / 2) % len(_c)
    c0, c1, ft_ = _c[int(fi)], _c[(int(fi) + 1) % len(_c)], fi % 1
    n = c0.shape[0]
    k = cfg["k"]
    for i in range(S):
        s = far * ((i + j) / S) ** 1.4
        ds = far * (((i + 1) / S) ** 1.4 - (i / S) ** 1.4)
        P = o + d * s[..., None]
        depth = np.maximum(-P[..., 2], 0)
        hx = P[..., 0] + sun[0] / sun[2] * depth
        hy = P[..., 1] + sun[1] / sun[2] * depth
        L = 0
        for scale, wt in ((15.0, .6), (31.0, .4)):
            ix, iy = (hx / scale * n).astype(int) % n, (hy / scale * n).astype(int) % n
            L = L + wt * (c0[ix, iy] * (1 - ft_) + c1[ix, iy] * ft_)
        L = L * ice.light(hx, hy) * 1.5                 # under the ice the sun comes in only where the sea is open
        # shafts keep only what rises above the mean, then fade with depth
        acc += np.maximum(L - .45, 0) * np.exp(-k * s - .045 * depth) * ds
    acc = gaussian_filter(acc * phase * k, .9)
    acc = zoom(acc, (h / hh, w / ww), order=1)[:h, :w]
    col = np.array(cfg.get("color", (.62, .95, 1.0)))
    return img + (acc * cfg["gain"])[..., None] * col


def bloom(img, thr=1.0, amt=.22):
    q = 4
    h, w, _ = img.shape
    s = img[: h // q * q, : w // q * q].reshape(h // q, q, w // q, q, 3).mean((1, 3))
    hi = np.maximum(s - thr, 0); hi = np.minimum(hi, 14)
    b = sum(gaussian_filter(hi, (r, r * a, 0)) * g for r, a, g in ((2, 1, .5), (7, 1, .35), (22, 1.5, .30), (60, 2.2, .16)))
    return img + zoom(b, (h / b.shape[0], w / b.shape[1], 1), order=1)[:h, :w] * amt * 2.2


def filmic(x):
    """ACES-like tone curve."""
    x = np.maximum(x, 0)
    return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)


#                exposure, saturation, lift tint,          gain tint
GRADE = dict(eye=(1.08, .98, (0, .003, .010), (.99, .97, 1.05)),
             swim=(1.03, .98, (0, .004, .009), (1.0, 1.0, 1.0)),
             breach=(.86, 1.04, (.000, .001, .004), (1.02, 1.0, .98)),
             plunge=(1.02, 1.0, (0, .004, .010), (1.02, 1.0, .98)))


def aeration(img, f, X, Y):
    """The white cloud of micro-bubbles dragged down by the body, thinning out."""
    r = np.random.default_rng(4)
    n = 512
    fx = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n; fx[0, 0] = 1
    a = np.fft.ifft2(np.fft.fft2(r.normal(size=(3, n, n))) * fx ** -1.55 * (fx > 1.5)).real
    a /= a.std((1, 2), keepdims=True)
    dens = 0
    for i, (s, sp, w) in enumerate(((120, .030, .55), (70, .045, .40), (38, .070, .30))):    # near clouds pass faster
        z_ = 1 / (1 + sp * f)
        q = map_coordinates(a[i], [(Y * z_ * s + 40 * i + f * (1.2 + .8 * i)) % n, (X * z_ * s * 2.35 + 90 * i) % n], order=1, mode="grid-wrap")
        dens = dens + w * np.logaddexp(0, 2.2 * (q + .35))
    k = 1.5 * np.exp(-f / 6.0)
    m = 1 - np.exp(-dens * k)                                        # optical depth, so edges stay wispy
    relief = np.clip(dens / (dens.mean() * 2), .3, 1.3)
    lit = np.array([.30, .47, .52]) * ((1.0 - .40 * Y) * (.55 + .45 * relief))[..., None]
    m = m[..., None]
    return img * (1 - m) + lit * m


def lid_opening(shot, f, n):
    """1 = eye fully open, 0 = shut. These blinks are the film's transitions."""
    if shot == "swim":
        return smooth(3, 22, f) * (1 - .55 * np.exp(-((f - 27) / 2.2) ** 2))
    if shot == "plunge":
        return (1 - .5 * np.exp(-((f - 24) / 2.5) ** 2)) * (1 - smooth(77, 95, f))
    return 1.0


def finish(img, z, meta, shot, f, seed=0):
    n = shot_len(shot)
    h, w, _ = img.shape
    if shot == "swim":                                              # the evening sun warms the light as he nears it
        meta["rays"]["color"] = lerp(np.array([.62, .95, 1.0]), np.array([1.0, .93, .76]), float(smooth(230, 385, f)))
    if meta.get("rays"):
        img = god_rays(img, z, meta, f)
    if shot == "breach":
        import spray
        img = spray.draw(img, z, meta, f / FPS)
    y, x = np.mgrid[0:h, 0:w]
    X, Y = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
    # water sheeting off the eye right after we break the surface
    if shot == "breach" and f < 34:
        k = np.exp(-f / 6.0)
        r = np.random.default_rng(2)
        a = gaussian_filter(r.normal(size=(420, 240)), (9, 2.4))          # tall tile of rivulets
        a /= a.std()
        rows = np.linspace(0, 150, h) + 268 - f * 7.5                     # slides downwards
        a = map_coordinates(a, [np.repeat(rows[:, None], w, 1), np.repeat(np.linspace(2, 237, w)[None], h, 0)], order=1)
        gy, gx = np.gradient(gaussian_filter(a, 20 * w / 1920))
        s = k * 420 * (w / 1920) ** 2
        img = np.stack([map_coordinates(img[..., c], [y + gy * s * .6, x + gx * s], order=1, mode="nearest") for c in range(3)], -1)
    if shot == "plunge" and f < 40:
        img = aeration(img, f, X, Y)
    img = bloom(img, amt=.13 if shot == "breach" else .22)
    e, sat, lift, gain = meta.get("grade") or GRADE.get(shot, (1.0, 1.0, (0, 0, 0), (1.0, 1.0, 1.0)))     # a shot can bring its own
    if shot == "swim":                                              # the pupil closes down as the surface comes near
        e = e * (1 - .34 * float(smooth(262, 340, f)))
    # energy flashes at the two surface crossings
    fl = 0.0
    if shot == "swim":
        fl = 5.0 * float(smooth(n - 7, n, f)) ** 2
    if shot == "breach":
        fl = 2.2 * np.exp(-f / 2.2) + 3.5 * float(smooth(n - 5, n, f)) ** 2
    if shot == "plunge":
        fl = 1.5 * np.exp(-f / 3.0)
    if fl:
        tone = np.array([.85, 1, 1.05]) if shot != "breach" or f > 40 else np.array([1, .93, .85])
        img = img + fl * tone * (.35 + .65 * np.exp(-(X ** 2 + Y ** 2)))[..., None] * .5
    img = img * e * np.array(gain)
    # vignette
    img = img * (1 - .42 * smooth(.45, 1.55, np.sqrt(X ** 2 + (Y * .85) ** 2)))[..., None]
    img = filmic(img * .82)
    l = img @ [.2126, .7152, .0722]
    if shot == "breach":                                         # wet black stays black, not maroon
        sat = sat * (.35 + .65 * smooth(.02, .30, l))[..., None]
    img = l[..., None] + (img - l[..., None]) * sat
    img = np.clip(img + np.array(lift), 0, 1) ** (1 / 2.2)
    # gentle S-curve
    k = dict(eye=.25, breach=.45).get(shot, .55)
    img = img * (1 - k) + k * (img * img * (3 - 2 * img))
    # chromatic softness at the rim of vision
    if shot not in ("eye",):
        rr = .0016
        for c, s in ((0, 1 + rr), (2, 1 - rr)):
            img[..., c] = map_coordinates(img[..., c], [(y - h / 2) / s + h / 2, (x - w / 2) / s + w / 2], order=1, mode="nearest")
    # eyelids
    o = float(lid_opening(shot, f, n))
    if o < .999:
        ap_ = o * 1.75
        arch = np.sqrt(np.clip(1 - (X * .80) ** 2, .02, 1))
        up, lo = -ap_ * arch * 1.05, ap_ * arch * .95
        soft = .10 + .14 * o
        m = smooth(up - soft, up + soft, Y) * (1 - smooth(lo - soft, lo + soft, Y)) * smooth(0, .06, o)
        edge = img * np.array([.62, .50, .50])
        img = edge * (m * (1 - m))[..., None] * 1.0 + img * (m * m)[..., None]
    if shot == "eye":
        img = img * float(smooth(0, 14, f)) * (1 - float(smooth(n - 5, n - 1, f)))
    g = np.random.default_rng(1000 + seed).normal(0, 1, (h, w))
    img = img + (gaussian_filter(g, .6) * .011)[..., None] * (1 - .5 * l[..., None])
    return np.clip(img, 0, 1)


def run(shot, frames=None, raw="raw", out="graded"):
    d = os.path.join(OUT, raw, shot)
    os.makedirs(os.path.join(OUT, out), exist_ok=True)
    for f in frames if frames is not None else range(shot_len(shot)):
        p = os.path.join(d, f"{f:04d}.exr")
        if not os.path.exists(p):
            if lid_opening(shot, f, shot_len(shot)) < 1e-6:        # eye shut: nothing to render
                Image.new("RGB", (int(W * .75), int(H * .75) // 2 * 2)).save(os.path.join(OUT, out, f"{shot_start(shot) + f:04d}.png"))
            continue
        meta = json.load(open(p[:-4] + ".json"))
        img, z = load(p, meta.get("crisp") or 0)
        im = finish(img, z, meta, shot, f, shot_start(shot) + f)
        Image.fromarray((im * 255 + .5).astype(np.uint8)).save(os.path.join(OUT, out, f"{shot_start(shot) + f:04d}.png"), compress_level=2)


if __name__ == "__main__":
    # usage: python post.py all|shot,shot [raw_dir out_dir] [part/parts]
    names = [x for x, _ in SHOTS] if sys.argv[1] == "all" else sys.argv[1].split(",")
    raw, out = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("raw", "graded")
    part, parts = map(int, sys.argv[4].split("/")) if len(sys.argv) > 4 else (0, 1)
    jobs = [(x, f) for x in names for f in range(shot_len(x)) if os.path.exists(os.path.join(OUT, raw, x, f"{f:04d}.exr")) or lid_opening(x, f, shot_len(x)) < 1e-6]
    for x, f in jobs[part::parts]:
        run(x, [f], raw, out)

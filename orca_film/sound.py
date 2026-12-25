"""The whole soundtrack, synthesised from oscillators and noise with numpy and
written through Blender's own audio engine (aud). No samples, no AI.
usage: python sound.py            -> build/soundtrack.wav (28 s, 48 kHz stereo)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: F401  (makes Blender's `aud` module importable)
import aud
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from common import *

SR = 48000
DUR = 28.0
N = int(SR * DUR)
rng = np.random.default_rng(42)
T0 = {s: shot_start(s) / FPS for s, _ in SHOTS}
SWIM = .55                                                 # tail beats per second


def tt(d):
    return np.arange(int(d * SR)) / SR


def filt(x, kind, fc, order=2):
    return sosfilt(butter(order, fc, kind, fs=SR, output="sos"), x)


def noise(d, color=0.0):
    """Noise with a 1/f^color amplitude spectrum."""
    n = int(d * SR)
    f = np.fft.rfftfreq(n, 1 / SR); f[0] = f[1]
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * np.maximum(f, 15) ** -color, n)
    return x / np.abs(x).max()


def sweep_filter(x, f0, f1, bw=.6):
    """Time-varying band-pass: crossfade of a bank of fixed filters."""
    k = 9
    fs = np.geomspace(min(f0, f1), max(f0, f1), k)
    pos = np.linspace(0, k - 1, len(x)) if f1 > f0 else np.linspace(k - 1, 0, len(x))
    y = np.zeros_like(x)
    for i, f in enumerate(fs):
        w = np.clip(1 - np.abs(pos - i), 0, 1)
        y += w * filt(x, "bandpass", [f * (1 - bw / 2), min(f * (1 + bw / 2), SR * .45)], 1)
    return y


def env(n, a, r, curve=2.0):
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(a, 1e-4)) * np.minimum(1, np.maximum(0, (n / SR - t)) / max(r, 1e-4)) ** curve
    return e


def reverb(x, secs, lp=6000, pre=.02, wet=.4):
    n = int(secs * SR)
    ir = rng.normal(size=(n, 2)) * np.exp(-6.9 * np.arange(n) / n)[:, None]
    ir = np.stack([filt(ir[:, c], "lowpass", lp, 1) for c in (0, 1)], 1)
    ir /= np.sqrt((ir ** 2).sum(0))
    y = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in (0, 1)], 1)
    p = int(pre * SR)
    out = np.zeros((len(x) + n + p, 2))
    out[: len(x)] += x * (1 - wet * .4)
    out[p: p + len(y)] += y * wet
    return out


class Mix:
    def __init__(self):
        self.b = np.zeros((N, 2))

    def add(self, x, at, gain=1.0, pan=0.0):
        """pan: -1..1, scalar or array the length of x."""
        if x.ndim == 1:
            a = (np.asarray(pan) + 1) * np.pi / 4
            x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2
        i = int(at * SR)
        if i < 0:
            x, i = x[-i:], 0
        m = min(len(x), N - i)
        if m > 0:
            self.b[i:i + m] += x[:m] * gain


def seg(t, pts):
    """Piecewise-linear automation over film time."""
    return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])


# ------------------------------------------------------------------ voices
def orca_call(points, d, harm=14, pulse=0.0, bright=1.0, vib=5.5):
    """Killer-whale pulsed call: a buzzy harmonic stack gliding along a pitch
    contour, together with an independent whistled upper voice."""
    t = tt(d)
    k = t / d
    f = np.exp(np.interp(k, [p[0] for p in points], np.log([p[1] for p in points])))
    f = np.convolve(np.pad(f, 600, mode="edge"), np.hanning(1201) / np.hanning(1201).sum(), "valid")[: len(t)]
    f = f * (1 + .012 * np.sin(2 * np.pi * vib * t) * smooth(.2, .6, k))
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.zeros_like(t)
    for h in range(1, harm + 1):
        fr = f * h
        form = np.exp(-((np.log(fr) - np.log(1700 * bright)) / .75) ** 2) + .55 * np.exp(-((np.log(fr) - np.log(5200 * bright)) / .35) ** 2)
        x += np.sin(ph * h + h * .7) * form * (fr < 16000)
    if pulse:
        x *= .6 + .4 * np.sin(2 * np.pi * pulse * t)
    x += .35 * np.sin(ph * 4.03 + 1.5 * np.sin(2 * np.pi * 3 * t)) * smooth(.15, .4, k) * (1 - smooth(.7, .95, k))
    x += .06 * noise(d) * np.abs(x)
    return x / np.abs(x).max() * env(len(t), .035, .16)


def clicks(d, r0, r1, lo=2500, hi=15000):
    """Echolocation train whose rate runs from r0 to r1 clicks per second."""
    n = int(d * SR)
    x = np.zeros(n)
    t = 0.0
    while t < d - .01:
        k = t / d
        i = int(t * SR)
        m = int(.0035 * SR)
        c = rng.normal(size=m) * np.exp(-np.arange(m) / (.00045 * SR))
        c += np.sin(2 * np.pi * 5200 * np.arange(m) / SR) * np.exp(-np.arange(m) / (.0006 * SR))
        j = min(m, n - i)
        x[i:i + j] += c[:j] * (.55 + .45 * k)
        t += 1 / (r0 * (r1 / r0) ** k)
    x = filt(x, "bandpass", [lo, hi])
    return x / np.abs(x).max()


def whoosh(d, f0, f1, peak=.5):
    x = sweep_filter(noise(d, .3), f0, f1, .9)
    k = np.linspace(0, 1, len(x))
    e = np.where(k < peak, smooth(0, peak, k), 1 - smooth(peak, 1, k))
    x = x * e
    return x / np.abs(x).max()


def bubbles(d, rate, fmin=280, fmax=2400):
    """Each bubble is a decaying sine that rises in pitch (Minnaert resonance)."""
    n = int(d * SR)
    out = np.zeros((n, 2))
    for _ in range(int(rate * d)):
        at = rng.uniform(0, d) ** 1.35 / d ** .35
        f = np.exp(rng.uniform(np.log(fmin), np.log(fmax)))
        L = int(min(.16, 26 / f) * SR)
        t = np.arange(L) / SR
        s = np.sin(2 * np.pi * f * t * (1 + 1.6 * t * rng.uniform(.5, 2.5))) * np.exp(-t * f * .19) * np.minimum(1, t / .002)
        i = int(at * SR); m = min(L, n - i)
        p = rng.uniform(0, 1); a = rng.uniform(.1, 1) ** 2 * (500 / f) ** .3
        if m > 0:
            out[i:i + m, 0] += s[:m] * a * np.sqrt(1 - p); out[i:i + m, 1] += s[:m] * a * np.sqrt(p)
    return out / np.abs(out).max()


def splash(d, body=1.0):
    t = tt(d)
    hiss = filt(noise(d), "highpass", 1400) * np.exp(-t * 2.4) * np.minimum(1, t / .015)
    mid = filt(noise(d, .4), "bandpass", [220, 2600]) * np.exp(-t * 3.4) * np.minimum(1, t / .008) * 2.4
    boom = np.sin(2 * np.pi * (34 * t + 26 * (1 - np.exp(-t * 9)) / 9 * 3)) * np.exp(-t * 4.2) * body
    drops = np.zeros_like(t)
    for _ in range(420):
        at = rng.uniform(.12, 1) ** 1.2 * d * .92
        f = rng.uniform(1500, 6500); L = int(.012 * SR); i = int(at * SR)
        s = np.sin(2 * np.pi * f * np.arange(L) / SR) * np.exp(-np.arange(L) / (.003 * SR))
        m = min(L, len(t) - i)
        drops[i:i + m] += s[:m] * rng.uniform(.05, .3) * np.exp(-at * 1.1)
    x = .9 * hiss + mid + 1.1 * boom + .5 * drops
    return x / np.abs(x).max()


def pad(freqs, d, a, r, bright=900, seed=0):
    """Warm detuned ensemble: strings-meets-choir."""
    r_ = np.random.default_rng(seed)
    t = tt(d)
    L, R = np.zeros_like(t), np.zeros_like(t)
    for f in freqs:
        for v in range(6):
            det = 1 + r_.normal(0, .0028)
            vib = 1 + .0022 * np.sin(2 * np.pi * r_.uniform(4.2, 5.6) * t + r_.uniform(0, 6))
            ph = 2 * np.pi * np.cumsum(f * det * vib) / SR + r_.uniform(0, 6)
            s = sum(np.sin(ph * h) / h ** 1.15 / (1 + (f * h / bright) ** 2) for h in range(1, 9))
            p = r_.uniform(0, 1)
            L += s * np.sqrt(1 - p); R += s * np.sqrt(p)
    x = np.stack([L, R], 1) * (env(len(t), a, r, 1.5) ** 1.0)[:, None]
    return x / np.abs(x).max()


def heartbeat():
    t = tt(.9)
    def th(at, f, g):
        u = np.clip(t - at, 0, None)
        return g * np.sin(2 * np.pi * (f * u + 18 * (1 - np.exp(-u * 30)) / 30)) * np.exp(-u * 15) * (t >= at) * np.minimum(1, u / .004)
    return th(0, 44, 1.0) + th(.27, 52, .62)


NOTE = lambda n: 440 * 2 ** ((n - 69) / 12)


# ------------------------------------------------------------------ the score
def compose():
    t = np.arange(N) / SR
    dry, sea, music, air = Mix(), Mix(), Mix(), Mix()
    rise, br, pl = T0["rise"], T0["breach"], T0["plunge"]
    under = seg(t, [(0, 1), (br - .06, 1), (br + .05, 0), (pl - .10, 0), (pl + .05, 1), (28, 1)])
    # --- ocean bed
    bed = np.stack([filt(noise(DUR, .9), "lowpass", 420) for _ in range(2)], 1)
    bed /= np.abs(bed).max()
    lap = np.stack([filt(noise(DUR, .5), "bandpass", [300, 1500]) for _ in range(2)], 1); lap /= np.abs(lap).max()
    sw = .55 + .45 * np.sin(2 * np.pi * .17 * t + 1) * np.sin(2 * np.pi * .071 * t)
    deep = seg(t, [(0, .5), (4.3, .7), (10, .75), (14, .45), (19, .55), (rise + 1.8, .9), (br, .9), (28, .8)])
    sea.b += bed * (deep * (.7 + .3 * sw) * under)[:, None] * .20
    sea.b += lap * (seg(t, [(0, .16), (4.4, .20), (10, .22), (14, .08), (18.5, .10), (br - .1, .55), (pl, .4), (28, .12)]) * sw * under)[:, None] * .55
    # snapping-shrimp crackle in the kelp
    cr = np.zeros(N)
    for _ in range(330):
        i = int(rng.uniform(T0["kelp"] - .4, T0["ice"] + .6) * SR); L = 90
        cr[i:i + L] += rng.normal(size=L) * np.exp(-np.arange(L) / 14) * rng.uniform(.1, 1) ** 2
    dry.add(filt(cr, "highpass", 2200), 0, .13, np.sin(t * 2.3) * .6)
    # --- heart: slow, then accelerating into the leap
    beats = [.35, 1.5, 2.6, 3.55, 14.9, 16.3, 17.6, 18.65, 19.35, 19.9, 20.3]
    for b in beats:
        g = .9 if b < 4 else .45 if b < 18.5 else .75
        dry.add(heartbeat(), b, g * .62)
    # --- eye opening: soft wet creak, then the dive into the pupil
    dry.add(whoosh(1.3, 160, 620), .30, .16)
    dry.add(filt(bubbles(.5, 30, 500, 1600)[:, 0], "lowpass", 1500), 2.5, .07)
    dry.add(whoosh(2.0, 90, 900, .86), T0["pod"] - 1.75, .42)
    sub = tt(2.6)
    dry.add(np.sin(2 * np.pi * (62 * sub - 6.5 * sub ** 2)) * np.exp(-sub * 1.7) * np.minimum(1, sub / .01), T0["pod"] - .06, .55)
    # --- tail beats
    for shot, rate, g in (("pod", SWIM, .17), ("kelp", .95, .24), ("ice", .45, .13)):
        d = shot_len(shot) / FPS
        for i in range(int(d * rate * 2)):
            dry.add(whoosh(.9 / (rate * 2) + .25, 120, 520 + 260 * (rate > .8), .45), T0[shot] + i / (rate * 2), g * rng.uniform(.7, 1), .35 * (-1) ** i)
    # --- calls: mother, calf, bull
    M = orca_call([(0, 620), (.18, 980), (.55, 860), (.8, 1240), (1, 760)], 1.15)
    C = orca_call([(0, 1500), (.3, 2150), (.6, 1750), (1, 2700)], .62, harm=7, bright=1.5, vib=8)
    B = orca_call([(0, 360), (.25, 560), (.7, 500), (.86, 900), (1, 420)], 1.35, harm=22, pulse=42, bright=.8)
    W = orca_call([(0, 900), (.4, 1500), (.65, 1300), (1, 2100)], .9, harm=5, bright=1.2)
    for x, at, g, p in ((M, .55, .17, .1), (M, 4.95, .34, -.65), (C, 6.15, .24, -.35), (C[::1], 6.95, .20, -.15), (B, 7.75, .42, .60), (W, 9.0, .15, .1),
                        (C, 10.55, .20, .5), (W, 11.7, .26, .55), (B, 12.75, .22, -.3), (M, 15.5, .12, -.5), (C, 17.0, .13, .3), (B, 18.75, .30, .4), (W, 19.4, .26, -.4),
                        (M, 24.95, .32, -.45), (C, 25.75, .20, .0), (B, 26.25, .24, .45)):
        dry.add(x, at, g, p)
    # --- school of fish parting around us
    sh = np.stack([sweep_filter(noise(2.0, .1), 900, 4200, 1.0), sweep_filter(noise(2.0, .1), 1100, 3700, 1.0)], 1)
    k = np.linspace(0, 1, len(sh)); trem = .6 + .4 * np.sin(2 * np.pi * 17 * tt(2.0) + 3 * np.sin(2 * np.pi * 3 * tt(2.0)))
    dry.add(sh / np.abs(sh).max() * (np.sin(np.pi * k) ** 2 * trem)[:, None], T0["kelp"] + 1.3, .20)
    # --- under the ice: groans, cracks and distant echolocation in a frozen cathedral
    ic = T0["ice"]
    for at, d, f0, f1, g, p in ((.25, 1.7, 210, 74, .26, -.5), (1.75, 2.1, 96, 168, .22, .55), (3.05, 1.5, 260, 90, .22, -.1)):
        u = tt(d); k = u / d
        f = f0 * (f1 / f0) ** k * (1 + .05 * np.convolve(rng.normal(size=len(u)), np.hanning(2400) / 60, "same"))
        ph = 2 * np.pi * np.cumsum(f) / SR
        stick = .5 + .5 * np.sign(np.sin(ph * .125 + 2 * np.sin(ph * .013)))         # stick-slip friction
        x = sum(np.sin(ph * h + h) / h ** .8 for h in range(1, 9)) * (.45 + .55 * np.convolve(stick, np.ones(90) / 90, "same"))
        dry.add(x / np.abs(x).max() * env(len(u), .25, .7), ic + at, g, p)
    for at, g, p in ((.12, .30, .4), (1.30, .16, -.7), (2.62, .26, .2), (2.80, .12, .3), (4.0, .15, -.4)):
        u = tt(.9)
        x = filt(rng.normal(size=len(u)), "bandpass", [700, 6000]) * np.exp(-u * 60)
        x += .5 * np.sin(2 * np.pi * (900 * u + 1500 * (1 - np.exp(-u * 26)) / 26)) * np.exp(-u * 13)     # dispersive "pew" of cracking ice
        dry.add(x / np.abs(x).max(), ic + at, g * .55, p)
    for at, r0, r1, g, p in ((.9, 14, 45, .085, .65), (2.3, 20, 90, .075, -.55), (3.6, 12, 60, .07, .1)):
        dry.add(filt(clicks(.75, r0, r1), "lowpass", 6500), ic + at, g, p)
    # --- the rise
    dry.add(whoosh(2.1, 110, 2600, .90), br - 1.98, .72)
    dry.add(bubbles(1.9, 170), rise, .24)
    r = tt(1.85)
    dry.add(np.sin(2 * np.pi * (45 * r + 19 * r ** 2)) * (r / 1.85) ** 2, rise, .34)
    # --- BREACH: sound opens up to the full spectrum
    air.add(splash(2.6, 1.3), br - .03, .92)
    tb = tt(1.0)
    blow = filt(noise(1.0, .15), "bandpass", [500, 6500]) * np.minimum(1, tb / .03) * np.exp(-tb * 5.2)
    air.add(blow / np.abs(blow).max(), br + .55, .40, .1)                    # exhale through the blowhole
    wind = np.stack([sweep_filter(noise(4.1, .55), 350, 800, 1.1), sweep_filter(noise(4.1, .55), 420, 700, 1.1)], 1)
    wind /= np.abs(wind).max()
    tw = tt(4.1)
    air.add(wind * (smooth(0, .5, tw) * (1 - smooth(3.7, 4.05, tw)) * (.7 + .3 * np.sin(tw * 3.1)))[:, None], br, .17)
    surf = np.stack([filt(noise(4.1, .45), "bandpass", [180, 3800]) for _ in range(2)], 1); surf /= np.abs(surf).max()
    air.add(surf * (smooth(0, .4, tw) * (1 - smooth(3.7, 4.05, tw)))[:, None], br, .13)
    # drops raining back
    for i in range(170):
        L = int(.010 * SR)
        s = np.sin(2 * np.pi * rng.uniform(1800, 7000) * np.arange(L) / SR) * np.exp(-np.arange(L) / (.0024 * SR))
        air.add(s, br + .3 + rng.uniform(0, 1) ** 1.6 * 3.0, .05 * rng.uniform(.2, 1), rng.uniform(-1, 1))
    # gulls
    for at, g, p, f in ((1.0, .055, -.6, 1.0), (1.38, .050, -.55, 1.02), (1.72, .042, -.5, .98), (2.5, .05, .65, 1.12), (2.85, .04, .6, 1.1)):
        air.add(orca_call([(0, 900 * f), (.22, 1500 * f), (.6, 1250 * f), (1, 820 * f)], .30, harm=9, bright=1.4, vib=11), br + at, g, p)
    # the leap (it pierces the surface at .34 s) and the crash (head first, 2.55 s)
    air.add(splash(1.7, .6), br + .34, .38, .20)
    air.add(orca_call([(0, 420), (.3, 700), (1, 500)], .8, harm=20, pulse=38), br + 1.55, .13, .2)
    air.add(splash(2.0, 1.4), br + 2.55, .66, -.10)
    # --- PLUNGE: slam shut into the muffled world
    st = tt(3.2)
    slam = np.sin(2 * np.pi * (30 * st + 48 * (1 - np.exp(-st * 7)) / 7)) * np.exp(-st * 1.9) * np.minimum(1, st / .004)
    dry.add(slam, pl - .04, .95)
    dry.add(filt(splash(2.2, 0), "lowpass", 900), pl - .04, .75)
    dry.add(bubbles(2.6, 230, 180, 1900), pl, .52)
    # --- music, D minor -> D major at the breach
    ch = [((38, 50, 57), 0, 5.4, 2.0, 1.8, .22, 420), ((38, 50, 57, 62, 64, 69), 4.2, 4.6, 1.6, 1.6, .30, 800),
          ((34, 46, 53, 62, 65, 69), 8.0, 4.2, 1.2, 1.4, .30, 850), ((43, 50, 58, 62, 67), 11.4, 3.6, 1.0, 1.4, .27, 900),
          ((26, 38, 45, 52), 14.0, 5.4, 1.2, 1.2, .26, 350), ((74, 81, 88), 14.6, 4.6, 2.2, 1.6, .055, 2500),
          ((33, 45, 57, 61, 64, 69), rise - .2, 2.15, 1.9, .10, .34, 1300)]
    for notes, at, d, a, r_, g, br_ in ch:
        music.add(pad([NOTE(n) for n in notes], d, a, r_, br_, int(at * 10)), at, g)
    music.add(pad([NOTE(n) for n in (26, 38, 50, 57, 62, 66, 69, 74, 78)], 2.6, .04, 1.3, 2300, 5), br, .50)
    music.add(pad([NOTE(n) for n in (31, 43, 50, 59, 62, 67, 71, 78)], 2.4, .5, .5, 2100, 6), br + 1.75, .46)
    music.add(pad([NOTE(n) for n in (26, 38, 50, 57, 62, 66, 69)], 4.2, .10, 3.0, 700, 7), pl - .05, .34)
    # bell-like piano motif
    def bell(n, d=3.0):
        u = tt(d); f = NOTE(n)
        return sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * u) * np.exp(-u * (1.1 + .8 * h)) * a for h, a in ((1, 1), (2, .45), (3, .18), (4, .10), (5.4, .05))) * np.minimum(1, u / .004)
    for n, at, g in ((74, 4.55, .13), (69, 5.35, .10), (76, 6.2, .12), (77, 7.4, .12), (74, 8.3, .13), (69, 9.2, .10), (65, 10.0, .11),
                     (81, br + .05, .15), (78, br + .75, .13), (86, br + 1.5, .14), (83, br + 2.2, .12), (79, br + 2.85, .11),
                     (74, pl + .75, .13), (69, pl + 1.45, .11), (78, pl + 2.1, .10)):
        music.add(bell(n), at, g, .25 * np.sin(n))
    # deep drum hits
    def drum(f=46):
        u = tt(1.6)
        return np.sin(2 * np.pi * (f * u + 55 * (1 - np.exp(-u * 22)) / 22)) * np.exp(-u * 3.8) + .12 * filt(noise(1.6, .5), "lowpass", 700) * np.exp(-u * 16)
    for at, g in ((T0["kelp"], .42), (T0["kelp"] + 1.0, .28), (T0["kelp"] + 1.5, .32), (T0["kelp"] + 2.0, .38), (T0["kelp"] + 3.0, .30), (T0["kelp"] + 3.5, .36),
                  (rise, .4), (rise + .5, .42), (rise + 1.0, .46), (rise + 1.33, .5), (rise + 1.58, .55), (br, 1.0), (br + 1.75, .55)):
        music.add(drum(), at, g * .62)
    # --- spaces: the sea is a huge dark hall, the air is open
    w = reverb(dry.b, 3.4, 3800, .03, .55)[:N]
    lp = np.stack([filt(w[:, c], "lowpass", 7500) for c in (0, 1)], 1)
    u2 = np.maximum(under, seg(t, [(0, 0), (28, 0)]))[:, None]
    muff = np.stack([filt(w[:, c], "lowpass", 500) for c in (0, 1)], 1)
    wet = lp * u2 + muff * (1 - u2) * .25
    a = reverb(air.b, 2.0, 7000, .05, .22)[:N]
    ag = (1 - under)[:, None]
    am = np.stack([filt(a[:, c], "lowpass", 420) for c in (0, 1)], 1)
    a = a * ag + am * (1 - ag) * .5 * (t > br - .1)[:, None]
    m = reverb(music.b, 3.0, 5000, .02, .45)[:N]
    out = sea.b + wet + a + m * seg(t, [(0, .42), (4.3, .50), (13.8, .55), (14.3, .38), (18.6, .42), (br - .1, .85), (br, 1.05), (pl - .1, .95), (pl + .1, .62), (28, .5)])[:, None]
    out = np.stack([filt(out[:, c], "highpass", 24) for c in (0, 1)], 1)
    # duck a breath of silence right before the surface breaks
    out *= seg(t, [(0, 1), (br - .16, 1), (br - .07, .12), (br - .03, .12), (br, 1), (28, 1)])[:, None]
    # glue: slow RMS compressor + soft limiter
    e = np.sqrt(np.maximum(filt((out ** 2).mean(1), "lowpass", 3, 1), 1e-9))
    out = out * (np.maximum(e, .16) / .16)[:, None] ** -.25
    # dramatic arc: intimate eye, hushed ice, full-scale breach
    out *= seg(t, [(0, .75), (4, .8), (4.6, .8), (10, .85), (11, .95), (14, .95), (14.4, .72), (18.6, .78), (br - .1, 1.0), (br, 1.45), (br + 3.9, 1.3), (pl + .3, 1.15), (28, .75)])[:, None]
    out *= .95 / np.percentile(np.abs(out), 99.9)
    out = np.tanh(out * 1.05)
    out /= np.abs(out).max()
    out *= (smooth(0, .35, t) * (1 - smooth(27.0, 27.97, t)))[:, None]
    return out * .89                                       # -1 dBFS ceiling


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    x = compose()
    p = os.path.join(OUT, "soundtrack.wav")
    aud.Sound.buffer(x.astype(np.float32), SR).write(p, SR, aud.CHANNELS_STEREO, aud.FORMAT_S24, aud.CONTAINER_WAV, aud.CODEC_PCM)
    print("wrote", p, x.shape, "peak", np.abs(x).max(), "rms", np.sqrt((x ** 2).mean()))

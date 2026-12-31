"""Sound building blocks synthesised with numpy: noise, filters, calls, whooshes, bubbles,
splashes, footsteps, birds, pads, bells, drums, reverb, and mastering. No samples, no AI."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy  # noqa: F401  (makes Blender's `aud` module importable)
import aud
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from common import *

SR = 48000
DUR = sum(n for _, n in SHOTS) / FPS
N = int(SR * DUR)
rng = np.random.default_rng(42)
T0 = {s: shot_start(s) / FPS for s, _ in SHOTS}
NOTE = lambda n: 440 * 2 ** ((n - 69) / 12)            # MIDI note -> Hz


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


def step_sound(weight=1.0, ground="soil"):
    """One footfall. weight 0.2 cat, 1 dog, 6 horse, 40 elephant; ground: soil, grass, snow, rock, sand."""
    d = .16 + .10 * min(weight, 10) ** .4
    t = tt(d)
    lo = 95 / max(weight, .1) ** .28
    x = np.sin(2 * np.pi * lo * t * (1 - .8 * t)) * np.exp(-t * 34 / max(weight, .3) ** .25) * dict(soil=.8, grass=.6, snow=.5, rock=.5, sand=.6)[ground]
    band, dec, g = dict(soil=([250, 1800], 45, .5), grass=([900, 5200], 26, .7), snow=([500, 3600], 20, 1.0), rock=([900, 4200], 90, 1.2), sand=([400, 2600], 28, .7))[ground]
    h = filt(noise(d, .2), "bandpass", band) * np.exp(-t * dec) * np.minimum(1, t / .004)
    if ground == "snow":                                       # the grains creak as they are pressed
        h *= .5 + .5 * np.abs(np.convolve(rng.normal(size=len(t)), np.ones(160) / 13, "same"))
    x = x + g * h / np.abs(h).max()
    return x / np.abs(x).max()


def bird(kind=0):
    """Short songbird phrases, different for every kind."""
    r = np.random.default_rng(100 + kind)
    out = np.zeros(int(1.6 * SR)); at = 0.0
    for _ in range(r.integers(3, 8)):
        d = r.uniform(.05, .16); t = tt(d); f0, f1 = r.uniform(2600, 5200, 2)
        f = np.geomspace(f0, f1, len(t)) * (1 + .03 * np.sin(2 * np.pi * r.uniform(18, 45) * t))
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / d) ** .7
        i = int(at * SR); m = min(len(s), len(out) - i)
        out[i:i + m] += s[:m] * r.uniform(.5, 1); at += d + r.uniform(.03, .12)
        if at > 1.4:
            break
    return out


def breath(d=.5, f=900, inhale=False):
    x = filt(noise(d, .3), "bandpass", [f * .5, f * 2.4]); k = np.linspace(0, 1, len(x))
    x = x * (k ** 1.4 * (1 - smooth(.8, 1, k)) if inhale else np.minimum(1, k / .08) * np.exp(-k * 3.2))
    return x / np.abs(x).max()


call = orca_call          # any voice made of gliding harmonics: call([(0, f0), (.5, f1), (1, f2)], seconds, harm, pulse, bright, vib)


def bell(n, d=3.0):
    u = tt(d); f = NOTE(n)
    return sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * u) * np.exp(-u * (1.1 + .8 * h)) * a for h, a in ((1, 1), (2, .45), (3, .18), (4, .10), (5.4, .05))) * np.minimum(1, u / .004)


def drum(f=46):
    u = tt(1.6)
    return np.sin(2 * np.pi * (f * u + 55 * (1 - np.exp(-u * 22)) / 22)) * np.exp(-u * 3.8) + .12 * filt(noise(1.6, .5), "lowpass", 700) * np.exp(-u * 16)


def master(x, arc=((0, 1), (1, 1))):
    """Glue compression, a loudness arc over the film (time in s, gain), limiting to -1 dBFS, fades."""
    t = np.arange(N) / SR
    x = np.stack([filt(x[:N, c], "highpass", 24) for c in (0, 1)], 1)
    e = np.sqrt(np.maximum(filt((x ** 2).mean(1), "lowpass", 3, 1), 1e-9))
    x = x * (np.maximum(e, .16) / .16)[:, None] ** -.25 * seg(t, arc)[:, None]
    x *= .95 / np.percentile(np.abs(x), 99.9)
    x = np.tanh(x * 1.05); x /= np.abs(x).max()
    return x * (smooth(0, .35, t) * (1 - smooth(DUR - 1.0, DUR - .03, t)))[:, None] * .89


def write(x):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "soundtrack.wav")
    aud.Sound.buffer(x.astype(np.float32), SR).write(p, SR, aud.CHANNELS_STEREO, aud.FORMAT_S24, aud.CONTAINER_WAV, aud.CODEC_PCM)
    print("wrote", p, x.shape, "peak", np.abs(x).max(), "rms", np.sqrt((x ** 2).mean()))

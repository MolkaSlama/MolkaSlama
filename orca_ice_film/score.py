"""The music of the ice film, the same as in the reef film: a warm tune for harp, thumb piano, flute, soft hand drums and bass.
E major, one bar = 2 s, counted so that the leap and the return to the water both fall on a first beat."""
from scipy.signal import lfilter
from synth import *

BAR = 2.0
R_ = np.random.default_rng(11)
E_, CM, A_, B_, FM = (40, 52, 59, 64, 66, 68, 71), (37, 49, 56, 59, 64, 68, 71), (45, 52, 57, 59, 61, 64, 68), (47, 54, 59, 61, 64, 66, 71), (42, 54, 57, 61, 64, 66, 68)


def pluck(n, d=2.6, soft=.55, ring=1.0):
    """A plucked string: a short burst of noise running round a tuned delay line."""
    f = NOTE(n); g = 10 ** (-3 / (f * ring * np.interp(n, [40, 60, 90], [6, 4.2, 2.2])))   # seconds until the note is gone
    s = float(np.interp(n, [45, 85], [.5, .05]))                          # high strings lose less of their brightness each round
    P = SR / f - s; k = int(P) - 1; fr = P - k                                # between 1 and 2: smooth four-point interpolation
    tap = np.array([-(fr - 1) * (fr - 2) * (fr - 3) / 6, fr * (fr - 2) * (fr - 3) / 2, -fr * (fr - 1) * (fr - 3) / 2, fr * (fr - 1) * (fr - 2) / 6])
    x = np.zeros(int(d * SR)); b = R_.normal(size=k); b = lfilter([1 - soft], [1, -soft], b); b -= b.mean(); x[:k] = b * np.hanning(k + 2)[1:-1] ** .3
    a = np.zeros(k + 5); a[0] = 1; a[k:k + 5] = -g * np.convolve(tap, [1 - s, s])
    y = lfilter([1], a, x); y /= np.abs(y).max()
    return y * np.minimum(1, (d - tt(d)) / .25)[:len(y)]


def kalimba(n, d=1.6):
    u = tt(d); f = NOTE(n)
    return (np.sin(2 * np.pi * f * u) * np.exp(-u * 3.4) + .28 * np.sin(2 * np.pi * 2 * f * u) * np.exp(-u * 6) + .22 * np.sin(2 * np.pi * 5.42 * f * u) * np.exp(-u * 22)) * np.minimum(1, u / .002)


def flute(notes):
    """notes = [(midi, start, length)], played in one breath: the pitch glides from note to note."""
    t0 = notes[0][1]; d = notes[-1][1] + notes[-1][2] - t0 + .35; u = tt(d)
    m = np.full(len(u), float(notes[0][0])); amp = np.zeros(len(u))
    for n, at, L in notes:
        k = u >= at - t0; m[k] = n
        v = np.clip((u - (at - t0)) / .07, 0, 1) * np.clip((at - t0 + L + .12 - u) / .16, 0, 1); amp = np.maximum(amp, v * (.82 + .18 * np.sin(np.pi * np.clip((u - at + t0) / L, 0, 1))))
    w = int(.045 * SR); m = np.convolve(np.pad(m, (w // 2, w - w // 2 - 1), "edge"), np.ones(w) / w, "valid"); amp = lfilter([.0015], [1, -.9985], amp)
    f = NOTE(m) * (1 + .0045 * np.sin(2 * np.pi * 4.9 * u) * np.clip(u - .35, 0, 1)); ph = 2 * np.pi * np.cumsum(f) / SR
    air_ = filt(noise(d, .2)[:len(u)], "bandpass", [900, 4200]); air_ /= np.abs(air_).max()
    return t0, (np.sin(ph) + .30 * np.sin(2 * ph + .4) + .10 * np.sin(3 * ph) + .22 * air_) * amp


def hand(kind):
    """low = palm on a clay pot, high = fingers on a small skin, shake = seeds in a gourd."""
    if kind == "shake":
        u = tt(.11); x = filt(R_.normal(size=len(u)), "highpass", 4500); return x / np.abs(x).max() * np.sin(np.pi * np.clip(u / .09, 0, 1)) ** 1.5
    f0, f1, dec, d = (78, 46, 9, .6) if kind == "low" else (230, 80, 24, .25)
    u = tt(d); tap = filt(R_.normal(size=len(u)), "bandpass", [500, 2600]); tap /= np.abs(tap).max()
    return (np.sin(2 * np.pi * (f0 * u + f1 * (1 - np.exp(-u * 30)) / 30)) * np.exp(-u * dec) + .22 * tap * np.exp(-u * 70)) * np.minimum(1, u / .002)


def music(br, pl):
    mx = Mix(); b0 = br - 8 * BAR                                         # the tune starts as his eye opens
    nudge = lambda: R_.uniform(0, .012)                                 # human hands are never exactly on time
    harp = lambda n, at, g, p=0.0: mx.add(pluck(n), at + nudge(), 1.55 * g * R_.uniform(.85, 1.1), p)
    # ---- the eye: a few lonely plucks
    for n, at, g in ((52, .67, .13), (59, .92, .10), (68, 1.17, .11), (64, 1.67, .09), (49, 2.67, .13), (56, 2.92, .10), (64, 3.17, .11), (71, 3.67, .11), (73, 4.17, .09)):
        harp(n, at, 2.0 * g, .3)
    bars = [(E_, .7), (CM, .8), (A_, .85), (E_, 1.0), (CM, .95), (A_, .95), (FM, .75), (B_, 1.0)]
    for i, (c, lv) in enumerate(bars):
        at = b0 + i * BAR
        for k, j in enumerate((0, 3, 5, 4, 6, 3, 5, 4)):                     # rolling harp
            harp(c[j], at + k * .25, .135 * lv * (1.25 if k in (0, 3, 6) else .85), -.35 + .1 * j)
        if i:
            for q, j in ((.375, 6), (.875, 5), (1.125, 6), (1.625, 4)):        # the thumb piano answers between the beats
                mx.add(kalimba(c[j] + 12), at + q + nudge(), .050 * lv, .45)
        for q, L in ((0, 1), (.75, .8), (1.5, .9)):
            mx.add(pluck(c[0] if c[0] > 39 else c[0] + 12, 1.3, .93, .35), at + q, .24 * lv * L)
        if i > 1:
            for q, kd, g in ((0, "low", .30), (.75, "low", .20), (.5, "high", .10), (1.0, "high", .13), (1.25, "low", .18), (1.625, "high", .09), (1.75, "high", .11)):
                mx.add(hand(kd), at + q + nudge(), g * lv, .15 if kd == "high" else 0)
            for q in range(8):
                mx.add(hand("shake"), at + q * .25 + nudge(), (.045 if q % 2 else .022) * lv, -.4)
    # ---- the flute: with the manta, in the air, and a last goodnight
    M = b0 + 3 * BAR
    for ph, g in (([(71, M, 1.0), (73, M + 1, .5), (76, M + 1.5, .5), (80, M + 2, 1.2), (78, M + 3.25, .25), (76, M + 3.5, .5), (73, M + 4, 1.5), (71, M + 5.5, .5), (69, M + 6, 1.0), (66, M + 7, .8)], .105),
                  ([(76, br, .5), (80, br + .5, .5), (83, br + 1, .95), (85, br + 2, .75), (83, br + 2.75, .25), (80, br + 3, .5), (78, br + 3.5, .45)], .165),
                  ([(68, pl + .5, .75), (71, pl + 1.25, .7), (73, pl + 2, .95), (71, pl + 3, 1.7)], .110)):
        at, x = flute(ph); mx.add(x, at, g, .08)
    # ---- the climb: a harp run that quickens
    run = [47, 54, 59, 61, 64, 66, 71, 73, 76, 78, 83, 85, 88, 90]
    for i, n in enumerate(run):
        harp(n, br - 1.7 + 1.62 * (i / len(run)) ** .85, .10 + .006 * i, -.5 + i / 14)
    for i in range(12):
        mx.add(hand("high"), br - 1.5 + 1.45 * (i / 12) ** .9, .06 + .010 * i, .1)
    # ---- the leap: everybody plays
    for i, (c, d) in enumerate(((E_, 2.0), (A_, 1.0), (B_, 1.0))):
        at = br + (0, 2, 3)[i]
        mx.add(pad([NOTE(n) for n in c[1:]], d + .5, .05 if i == 0 else .2, .5, 1900, 40 + i), at, .13)
        for k in range(int(d / .125)):
            j = (0, 3, 5, 6, 4, 6, 5, 3)[k % 8]; harp(c[j] + 12 * (k % 8 in (3, 5)), at + k * .125, .125 * (1.3 if k % 4 == 0 else .8), -.4 + .13 * j)
        for q in np.arange(0, d, .5):
            mx.add(pluck(c[0], 1.0, .93, .35), at + q, .30); mx.add(hand("low"), at + q, .27)
        for q in np.arange(.25, d, .25):
            mx.add(hand("high"), at + q + nudge(), .15, .2); mx.add(hand("shake"), at + q - .125 + nudge(), .06, -.4)
        for q, j in ((.375, 6), (.875, 5)):
            mx.add(kalimba(c[j] + 12), at + q, .08, .5)
    # ---- home: the harp slows down and stops on one open chord
    for n, at, g in ((49, 0, .17), (56, .25, .11), (64, .5, .11), (59, .75, .10), (68, 1.0, .12), (64, 1.25, .09), (71, 1.5, .10), (45, 2.0, .16), (52, 2.27, .11), (61, 2.55, .11), (68, 2.85, .10)):
        harp(n, pl + at, g, .3 * np.sin(n))
    for i, n in enumerate((40, 52, 59, 64, 68, 71, 76, 83)):
        harp(n, pl + 3.0 + .075 * i + .003 * i * i, .24 - .010 * i, -.5 + i / 8)
    mx.add(kalimba(88, 2.0), pl + 4.2, .05, .4)
    return mx.b

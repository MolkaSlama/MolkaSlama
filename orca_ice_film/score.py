"""The music of the ice film: a winter waltz. Glass and celesta for the ice, plucked strings and a clarinet for the penguins,
a lone cello for the whale, voices for the world above. A minor to C major, 3/4, one bar = 4/3 s: leap and return fall on a first beat."""
from scipy.signal import lfilter
from synth import *

BAR = 4 / 3; Q = BAR / 3
R_ = np.random.default_rng(23)


def pizz(n, d=.9):
    """A plucked cello or viola string, damped by the wood."""
    f = NOTE(n); u = tt(d); x = np.zeros(len(u))
    for h in range(1, 14):
        x += np.sin(2 * np.pi * f * h * (1 + .00012 * h * h) * u + h) * np.sin(np.pi * h * .17) / h ** 1.1 * np.exp(-u * (5.0 + 2.6 * h * (f / 200) ** .4))
    k = filt(R_.normal(size=len(u)), "bandpass", [250, 1400]) * np.exp(-u * 90)
    x = x / np.abs(x).max() + .25 * k / np.abs(k).max()
    return x * np.minimum(1, u / .0015)


def celesta(n, d=2.2):
    u = tt(d); f = NOTE(n)
    return (np.sin(2 * np.pi * f * u) * np.exp(-u * 2.6) + .35 * np.sin(2 * np.pi * 4.01 * f * u) * np.exp(-u * 9) + .12 * np.sin(2 * np.pi * 2 * f * u) * np.exp(-u * 4) + .10 * np.sin(2 * np.pi * 9.2 * f * u) * np.exp(-u * 40)) * np.minimum(1, u / .0015)


def glass(n, d):
    """Wet fingers on the rim of a glass."""
    u = tt(d); f = NOTE(n); tr = 1 + .22 * np.sin(2 * np.pi * (3.1 + .07 * (n % 7)) * u + n)
    x = (np.sin(2 * np.pi * f * u) + .6 * np.sin(2 * np.pi * (f * 1.0022) * u) + .10 * np.sin(2 * np.pi * 2.76 * f * u)) * tr
    return x * np.sin(np.pi * np.clip(u / d, 0, 1)) ** .8 * .6


def _line(notes, glide, tail=.25):
    t0 = notes[0][1]; d = notes[-1][1] + notes[-1][2] - t0 + tail; u = tt(d); m = np.full(len(u), float(notes[0][0])); a = np.zeros(len(u))
    for n, at, L in notes:
        m[u >= at - t0] = n; v = np.clip((u - at + t0) / .06, 0, 1) * np.clip((at - t0 + L + .08 - u) / .12, 0, 1); a = np.maximum(a, v)
    w = int(glide * SR); m = np.convolve(np.pad(m, (w // 2, w - w // 2 - 1), "edge"), np.ones(w) / w, "valid"); return t0, u, m, lfilter([.002], [1, -.998], a)


def clarinet(notes):
    t0, u, m, a = _line(notes, .020); ph = 2 * np.pi * np.cumsum(NOTE(m)) / SR
    x = sum(np.sin(ph * h) * g for h, g in ((1, 1), (2, .06), (3, .42), (4, .05), (5, .20), (7, .09), (9, .04)))
    return t0, (x + .03 * filt(R_.normal(size=len(u)), "bandpass", [1500, 5000])) * a


def cello(notes):
    """Bowed, with a slow warm vibrato."""
    t0, u, m, a = _line(notes, .070, .5); f = NOTE(m) * (1 + .006 * np.sin(2 * np.pi * 5.1 * u) * np.clip(u - .25, 0, 1)); ph = 2 * np.pi * np.cumsum(f) / SR
    body = lambda q: 1 / (1 + (q / 1500) ** 2) * (1 + .9 * np.exp(-((q - 230) / 90) ** 2) + .8 * np.exp(-((q - 620) / 180) ** 2))
    x = sum(np.sin(ph * h + h * h) * body(f * h) / h ** .85 for h in range(1, 22)); return t0, x / np.abs(x).max() * a


def voices(notes, d, a, r, seed=0):
    """A small choir singing ah."""
    g = np.random.default_rng(seed); u = tt(d); L, R = np.zeros(len(u)), np.zeros(len(u))
    form = lambda q: np.exp(-((q - 720) / 190) ** 2) + .6 * np.exp(-((q - 1150) / 230) ** 2) + .16 * np.exp(-((q - 2700) / 450) ** 2) + .30 * np.exp(-q / 500)
    for n in notes:
        for _ in range(4):
            f = NOTE(n) * (1 + g.normal(0, .0035)) * (1 + .007 * np.sin(2 * np.pi * g.uniform(4.6, 5.8) * u + g.uniform(0, 6))); ph = 2 * np.pi * np.cumsum(f) / SR + g.uniform(0, 6)
            s = sum(np.sin(ph * h) * form(NOTE(n) * h) for h in range(1, int(3600 / NOTE(n)) + 1)); p = g.uniform(.1, .9); L += s * np.sqrt(1 - p); R += s * np.sqrt(p)
    x = np.stack([L, R], 1) * env(len(u), a, r, 1.3)[:, None]; return x / np.abs(x).max()


def music(br, pl):
    mx = Mix(); b0 = br - 12 * BAR; B = lambda i, beat=0.0: b0 + i * BAR + beat * Q; hum = lambda: R_.uniform(0, .010)
    # ---- the eye: glass, and a few drops of celesta
    for n, at, d, g in ((57, .2, 4.4, .10), (64, .9, 3.9, .085), (71, 1.8, 3.2, .06), (76, 2.6, 2.6, .05)):
        mx.add(glass(n, d), at, g, .3 * np.sin(n))
    for n, at in ((88, 1.0), (83, 1.45), (84, 2.35), (76, 2.8), (81, 3.7)):
        mx.add(celesta(n), at, .070, .4 * np.cos(n))
    # ---- the waltz: bass on one, two soft plucks on two and three
    AM, F_, C_, G_, DM, E7 = (45, 60, 64, 69), (41, 60, 65, 69), (48, 60, 64, 67), (43, 59, 62, 67), (38, 57, 62, 65), (40, 56, 62, 64)
    for i, (c, lv) in enumerate(((AM, .7), (F_, .85), (C_, 1.0), (G_, 1.0), (AM, 1.0), (F_, .95), (DM, .8), (E7, .6), (None, 0), (None, 0), (DM, .8), (G_, 1.1))):
        if not c:
            continue
        mx.add(pizz(c[0], 1.3), B(i) + hum(), .34 * lv); mx.add(pizz(c[0] - 12 if c[0] > 43 else c[0], 1.3), B(i) + hum(), .16 * lv)
        for b in (1, 2):
            for k, n in enumerate(c[1:]):
                mx.add(pizz(n), B(i, b) + .012 * k + hum(), .125 * lv, -.35 + .2 * k)
        for b, j in ((.5, 3), (1.5, 2), (2.5, 1)):
            mx.add(celesta(c[j] + 24), B(i, b) + hum(), .034 * lv, .5 - .3 * j)
    # ---- the clarinet skips along with the penguins
    for ph, g in (([(76, B(1, .5), .18), (77, B(1, 1), .18), (76, B(1, 1.5), .18), (72, B(1, 2), .36), (79, B(2), .42), (76, B(2, 1), .18), (74, B(2, 1.5), .18), (72, B(2, 2), .36), (71, B(3), .18), (74, B(3, .5), .18), (79, B(3, 1), .80)], .105),
                  ([(81, B(4), .42), (79, B(4, 1), .18), (76, B(4, 1.5), .18), (72, B(4, 2), .36), (77, B(5), .18), (76, B(5, .5), .18), (72, B(5, 1), .36), (69, B(5, 2), .36), (74, B(6), .9), (71, B(7), 1.2)], .100)):
        at, x = clarinet(ph); mx.add(x, at, g, -.15)
    # ---- the whale: everything stops, the cello sings alone over low glass
    at, x = cello([(45, B(7, 1.5), 1.05), (52, B(8, 1), .85), (57, B(9), 1.0), (55, B(9, 2.2), .40), (53, B(10), 1.25), (50, B(11), .62), (55, B(11, 1.5), .62)]); mx.add(x, at, .26, .05)
    for n, i, d in ((33, 7.3, 5.2), (57, 7.6, 4.2), (64, 8.0, 3.6), (69, 8.6, 3.0)):
        mx.add(glass(n, d), B(0) + i * BAR, .10 if n < 40 else .05, .3 * np.cos(n))
    # ---- the climb: strings of celesta, voices that open
    run = [62, 65, 69, 74, 77, 81, 79, 83, 86, 91, 95, 98]
    for i, n in enumerate(run):
        mx.add(celesta(n), B(10, .5) + 2.25 * (i / len(run)) ** .9, .035 + .004 * i, -.6 + i / 10)
    mx.add(voices((55, 59, 62, 67), 2.0, 1.75, .18, 3), br - 1.9, .17)
    # ---- the leap: C major, wide and bright
    for i, c in enumerate(((36, 48, 55, 60, 64, 67, 72), (41, 53, 57, 60, 65, 69, 72), (43, 50, 55, 59, 62, 67, 74))):
        at = br + i * BAR
        mx.add(voices(c[2:], BAR + .35, .07 if i == 0 else .15, .3, 10 + i), at, .30); mx.add(pad([NOTE(n) for n in c], BAR + .4, .05 if i == 0 else .15, .35, 1500, 50 + i), at, .15)
        mx.add(pizz(c[0] + 12, 1.3), at, .36); mx.add(pizz(c[0], 1.3), at, .20)
        for b in (1, 2):
            for k, n in enumerate(c[3:6]):
                mx.add(pizz(n), at + b * Q + .01 * k, .14, -.3 + .3 * k)
        for k in range(6):
            mx.add(celesta(c[3 + (0, 2, 3, 1, 3, 2)[k]] + 24), at + k * Q / 2 + hum(), .060, .5 * np.sin(k * 2))
    at, x = cello([(67, br, .85), (72, br + 2 * Q, .42), (76, br + BAR, .85), (77, br + BAR + 2 * Q, .42), (79, br + 2 * BAR, .85), (74, br + 2 * BAR + 2 * Q, .42)]); mx.add(x, at, .22, -.1)
    # ---- home: the waltz as a music box, slower and slower
    for n, at, g in ((45, 0, .0), (88, .10, .085), (84, .55, .070), (81, 1.0, .065), (89, 1.50, .080), (84, 1.97, .065), (81, 2.45, .060), (91, 3.00, .075), (88, 3.52, .065), (84, 4.10, .085)):
        mx.add(celesta(n, 2.6), pl + at, g, .4 * np.sin(n))
    at, x = cello([(57, pl + .15, 1.15), (53, pl + 1.45, 1.35), (48, pl + 2.95, 1.9)]); mx.add(x, at, .17, .05)
    for n, at, d in ((57, .0, 2.0), (53, 1.3, 2.2), (60, 2.7, 2.6), (67, 2.8, 2.5), (76, 3.0, 2.3)):
        mx.add(glass(n, d), pl + at, .085, .3 * np.cos(n))
    return mx.b

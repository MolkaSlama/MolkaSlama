"""Whale shark, 8 m (metres, +X forward): the biggest fish there is, and it only eats plankton."""
import sys
import numpy as np
from creature import *

VOXEL, RELAX, SET = .030, 8, "water"
# x along the body, half width, half height, centre height
_X = [4.00, 3.92, 3.70, 3.30, 2.70, 1.90, .90, -.20, -1.20, -2.10, -2.90, -3.35]
_Wd = [.42, .60, .68, .74, .79, .80, .76, .66, .50, .34, .20, .13]
_Ht = [.13, .24, .33, .43, .56, .68, .74, .66, .50, .33, .18, .13]
_Zc = [.04, .03, .02, .02, .02, .02, .02, .03, .05, .07, .09, .10]
_i = np.argsort(_X)
_fx = lambda y: PchipInterpolator(np.asarray(_X)[_i], np.asarray(y)[_i], extrapolate=True)
WD, HT, ZC = _fx(_Wd), _fx(_Ht), _fx(_Zc)

BONES = pair({
    "body": (None, (1.6, 0, 0), (.6, 0, 0), .75), "head": ("body", (1.9, 0, 0), (3.8, 0, 0), .75),
    "b1": ("body", (.6, 0, 0), (-.5, 0, 0), .70), "b2": ("b1", (-.5, 0, 0), (-1.4, 0, 0), .55), "b3": ("b2", (-1.4, 0, .05), (-2.2, 0, .07), .42),
    "b4": ("b3", (-2.2, 0, .07), (-2.9, 0, .09), .32), "b5": ("b4", (-2.9, 0, .09), (-3.5, 0, .12), .32), "fluke": ("b5", (-3.5, 0, .12), (-4.3, 0, .55), .50),
    "fin.L": ("body", (1.75, .66, -.28), (1.05, 1.75, -.62), .22)})
EYES = dict(bone="head", pos=(3.42, .68, -.045), dir=(.12, .99, -.02), r=.036, open=(60, 56), tilt=0, sink=.95, iris=.8)


def parts():
    p = [tube(np.stack([_X, 0 * np.array(_X), _Zc], 1), _Wd, _Ht, n=72, rows=130)]
    p += both(blade((1.62, .55, -.27), (.98, 1.88, -.66), (1, .35, 0), [.30, .34, .27, .17, .04], [.34, .30, .20, .13, .06], (.095, .040), bow=(.10, .05, .06)))
    p.append(blade((-.62, 0, .52), (-1.15, 0, 1.36), (1, 0, .35), [.42, .33, .20, .06], [.32, .22, .20, .14], (.075, .034)))
    p.append(blade((-1.95, 0, .33), (-2.25, 0, .68), (1, 0, .3), [.22, .15, .05], [.16, .13, .10], (.050, .032)))
    p.append(blade((-2.05, 0, -.18), (-2.32, 0, -.50), (1, 0, -.3), [.18, .13, .05], [.13, .11, .08], (.045, .032)))
    p += both(blade((-1.15, .25, -.32), (-1.52, .58, -.56), (1, .2, 0), [.18, .13, .05], [.14, .11, .07], (.045, .030)))
    p.append(tube([(-3.1, 0, .10), (-3.45, 0, .11), (-3.75, 0, .16)], [.15, .11, .05], [.15, .17, .20]))
    p.append(blade((-3.42, 0, .08), (-4.48, 0, 1.50), (1, 0, .4), [.22, .22, .20, .15, .04], [.26, .24, .17, .12, .05], (.085, .036), bow=(.08, 0, 0)))
    p.append(blade((-3.42, 0, .10), (-3.98, 0, -.74), (1, 0, -.4), [.20, .18, .12, .03], [.22, .18, .12, .05], (.075, .034)))
    return p


_RIDGE = (.62, .32, .02)                                                   # height of the three ridges on each flank, share of the half height


def _around(P):
    x, y, z = P.T
    return np.arctan2(np.abs(y) / WD(np.clip(x, -3.35, 4)), (z - ZC(np.clip(x, -3.35, 4))) / HT(np.clip(x, -3.35, 4)))      # 0 back .. pi belly


def sculpt(P, N):
    x, y, z = P.T
    k = _around(P); P = P.copy()
    rid = sum(np.exp(-((k - np.arccos(h)) / .055) ** 2) for h in _RIDGE) * smooth(3.1, 2.3, x) * smooth(-3.3, -2.5, x) * (np.abs(y) < WD(np.clip(x, -3.35, 4)) * 1.12)
    P += N * (.030 * rid)[:, None]
    lip = np.exp(-((z - (.015 - .02 * (np.abs(y) / .6) ** 2)) / .030) ** 2) * smooth(3.60, 3.75, x)                       # the wide straight mouth
    P -= N * (.075 * lip)[:, None]
    for i in range(5):                                                                                               # gills
        g = np.exp(-((x - (2.30 - .17 * i + .10 * (z + .1))) / .016) ** 2) * smooth(.30, .20, z) * smooth(-.42 + .03 * i, -.30 + .03 * i, z) * (np.abs(N[:, 1]) > .5)
        P -= N * (.040 * g)[:, None]
    return P


def paint(P, N):
    x, y, z = P.T
    k = _around(P)
    trunk = smooth(1.35, 1.12, np.sqrt((y / WD(np.clip(x, -3.35, 4))) ** 2 + ((z - ZC(np.clip(x, -3.35, 4))) / HT(np.clip(x, -3.35, 4))) ** 2)) * (x > -3.4)
    pale = np.where(trunk > .5, smooth(1.80, 2.15, k + .05 * np.sin(x * 5)), smooth(.1, -.5, N[:, 2]) * (np.abs(y) > .3))
    lip = np.exp(-((z - .012) / .026) ** 2) * smooth(3.60, 3.75, x)
    gill = sum(np.exp(-((x - (2.30 - .17 * i + .10 * (z + .1))) / .018) ** 2) for i in range(5)) * smooth(.30, .20, z) * smooth(-.42, -.30, z) * (np.abs(N[:, 1]) > .5)
    off = np.linalg.norm(np.stack([x, np.abs(y), z], 1) - EYES["at"], axis=1)
    return dict(pale=np.clip(pale, 0, 1), dark=np.clip(lip + gill * .8 + smooth(.052, .036, off), 0, 1), trunk=trunk, arc=k * (.5 * (WD(np.clip(x, -3.35, 4)) + HT(np.clip(x, -3.35, 4)))),
                head=smooth(2.45, 2.85, x))


def _detail(N, pos, col, rough):
    x, y, z = N.xyz(pos)
    tr, hd = N.attr("trunk"), N.attr("head")
    arc = N.mix(tr, N.n("ShaderNodeCombineXYZ", {0: N.m("ADD", N.m("ABSOLUTE", y), z)}), N.n("ShaderNodeCombineXYZ", {0: N.attr("arc")}))
    arc = N.xyz(arc)[0]
    n = N.noise(pos, 3.0, 4, .6)
    wob = N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, 2.2, 3, .5), .5), .11)
    # rows of pale spots between pale vertical bars: the checkerboard every whale shark wears
    P_ = .27
    u = N.m("DIVIDE", N.m("ADD", x, wob), P_); bar = N.m("ABSOLUTE", N.m("SUBTRACT", N.m("FRACT", u), .5))
    col1 = N.m("FLOOR", u)
    v = N.m("ADD", N.m("DIVIDE", N.m("ADD", arc, wob), .150), N.m("MULTIPLY", N.m("SINE", N.m("MULTIPLY", col1, 12.9)), .35))
    dv = N.m("ABSOLUTE", N.m("SUBTRACT", N.m("FRACT", v), .5))
    d = N.m("SQRT", N.m("ADD", N.m("POWER", N.m("MULTIPLY", bar, P_), 2), N.m("POWER", N.m("MULTIPLY", dv, .150), 2)))
    size = N.m("ADD", .024, N.m("MULTIPLY", n, .018))
    spot = N.step(1.0, .72, N.m("DIVIDE", d, size))
    line = N.m("MULTIPLY", N.step(.445, .468, bar), N.step(.38, .55, N.noise(pos, 5, 3)))
    # the head has denser, smaller dots
    w = N.n("ShaderNodeTexVoronoi", {"Vector": N.n("ShaderNodeCombineXYZ", {0: x, 1: arc, 2: 0.0}), "Scale": 10.5, "Randomness": .75}, out="Distance", feature="F1")
    dots = N.step(.27, .19, w)
    pat = N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", 1, hd), N.m("MAXIMUM", spot, N.m("MULTIPLY", line, .55))), N.m("MULTIPLY", hd, dots))
    pat = N.m("MULTIPLY", pat, N.m("SUBTRACT", 1, N.m("MAXIMUM", N.attr("pale"), N.attr("dark"))))
    col = N.mix(N.m("MULTIPLY", pat, .80), col, N.mix(n, (.30, .36, .36), (.52, .58, .55)))
    fine = N.noise(pos, 60, 5, .65)
    scr = N.step(.67, .70, N.noise(N.v("MULTIPLY", pos, (1, 16, 9)), 1.6, 3, .6))
    col = N.mix(N.m("MULTIPLY", scr, .14), col, (.30, .34, .34))
    return col, N.m("ADD", N.m("MULTIPLY", fine, .003), N.m("MULTIPLY", pat, .002)), .55


def materials(fog=None, tint=None):
    skin = coat_material(((.024, .036, .046), (.066, .088, .102)), [("pale", (.38, .42, .42), (.60, .63, .60)), ("dark", (.006, .008, .010), (.016, .02, .023))],
                         fog, tint, rough=.55, spec=.28, scale=1.1, mottle=.3, bump=(130, .25, .0016), rim=(.02, .025, .03), detail=_detail)
    return skin, None, eyeball_material(((.008, .007, .006), (.05, .045, .035)), size=.8, pupil=.5, white=((.05, .06, .06), (.12, .13, .13)), fog=fog)


def gait(t, rate=.22, amp=.13):
    turn = wave(t, rate, amp, ("b1", "b2", "b3", "b4", "b5", "fluke"), lag=.55)
    w = 2 * np.pi * rate * t
    turn["head"] = (0, 0, .025 * np.sin(w + 1.2)); turn["body"] = (0, 0, .02 * np.sin(w + .6))
    for side, s in ((".L", 1), (".R", -1)):
        turn["fin" + side] = rot(s * .06 * np.sin(w * .5), .04 * np.sin(w * .5 + 1), 0)
    return turn, {}, 1.1

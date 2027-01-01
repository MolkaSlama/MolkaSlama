"""Humpback whale, 13 m (metres, +X forward): wings a third of its length, pleated throat, knobs on the head."""
import numpy as np
from creature import *

VOXEL, RELAX, SET = .048, 7, "water"
_X = np.array([-5.85, -5.2, -4.4, -3.2, -1.6, .4, 2.2, 3.8, 5.0, 5.8, 6.25, 6.42])
_W = np.array([.13, .18, .30, .62, 1.04, 1.40, 1.46, 1.28, 1.00, .72, .46, .20])
_H = np.array([.17, .27, .43, .74, 1.13, 1.45, 1.52, 1.30, .92, .58, .33, .13])
_Z = np.array([.26, .25, .22, .15, .05, -.04, -.10, -.12, -.10, -.04, .02, .03])
WD, HT, ZC = (PchipInterpolator(_X, y, extrapolate=True) for y in (_W, _H, _Z))
BONES = pair({
    "body": (None, (1.5, 0, 0), (.3, 0, 0), 1.5), "head": ("body", (3.2, 0, -.1), (6.2, 0, 0), 1.3), "b1": ("body", (0, 0, 0), (-1.5, 0, .05), 1.3), "b2": ("b1", (-1.5, 0, .05), (-3.0, 0, .14), .95),
    "b3": ("b2", (-3.0, 0, .14), (-4.4, 0, .22), .60), "b4": ("b3", (-4.4, 0, .22), (-5.5, 0, .26), .38), "fluke": ("b4", (-5.6, 0, .26), (-6.6, 0, .27), .60), "tip.L": ("fluke", (-5.95, .70, .26), (-6.6, 2.1, .28), .50),
    "arm.L": ("body", (2.75, 1.05, -.70), (2.20, 2.3, -1.05), .42), "hand.L": ("arm.L", (2.20, 2.3, -1.05), (1.15, 4.5, -1.60), .42)})
EYES = dict(bone="head", pos=(4.15, 1.10, -.46), dir=(.10, .98, -.15), r=.060, open=(55, 40), tilt=0, sink=.95)
_knob = lambda s: np.array([.56, .66, .60, .66, .54, .58, .46, .48, .34, .30, .08]) * s


def parts():
    p = [tube(np.stack([_X, 0 * _X, _Z], 1), _W, _H, n=80, rows=150)]
    p += both(blade((2.72, .98, -.66), (1.05, 4.62, -1.62), (1, .46, 0), _knob(.92), [.50, .56, .58, .56, .52, .46, .40, .34, .26, .18, .08], (.17, .060), bow=(.22, .10, .10)))
    p += both(blade((-5.55, .02, .25), (-6.62, 2.25, .28), (1, .48, 0), [.42, .46, .40, .30, .18, .03], [.30, .50, .42, .36, .24, .05], (.15, .055), bow=(.16, 0, 0)))
    p.append(blade((-1.95, 0, .95), (-2.55, 0, 1.52), (1, 0, .5), [.62, .36, .16, .03], [.34, .26, .16, .05], (.14, .06)))
    for x, y in [(6.0, .0), (5.5, .0), (4.95, .0), (4.4, 0)] + [(x_, s * y_) for x_, y_ in ((5.85, .42), (5.4, .60), (4.9, .74), (4.4, .84)) for s in (1, -1)]:      # the knobs, each with one hair
        q = float(HT(x)) * np.sqrt(max(0, 1 - (y / float(WD(x))) ** 2)); p.append(ball((x, y, float(ZC(x)) + q * .97), (.085, .085, .075)))
    return p


def _jaw(x):
    return np.interp(x, [3.9, 4.4, 5.2, 6.0, 6.45], [-.62, -.30, -.12, -.02, .03])


def sculpt(P, N):
    x, y, z = P.T; xc = np.clip(x, -5.8, 6.4); ang = np.arctan2(y / WD(xc), -(z - ZC(xc)) / HT(xc))                     # 0 = belly
    pl = np.exp(-(np.sin(ang * 13) / .30) ** 2) * smooth(1.15, .95, np.abs(ang)) * smooth(.2, 1.0, x) * smooth(6.35, 5.9, x) * (z < _jaw(x) - .05)
    m = np.exp(-((z - _jaw(x)) / .032) ** 2) * smooth(3.85, 4.1, x)
    return P - N * (pl * .055 + m * .060)[:, None]


def paint(P, N):
    x, y, z = P.T; xc = np.clip(x, -5.8, 6.4); e = (z - ZC(xc)) / HT(xc); a = np.abs(y)
    arm = smooth(.10, .35, a - WD(xc)) * (x > 0) * (x < 4); fl = smooth(-5.5, -5.75, x); low = smooth(.15, -.35, N[:, 2])
    return dict(belly=smooth(-.45, -.80, e + .10 * np.sin(x * 2.1) * np.sin(y * 3)) * (1 - arm) * (1 - fl), wing=arm * np.maximum(low, smooth(2.2, 4.2, a) * .55), fl=fl * low * smooth(.25, .6, a),
                crust=np.maximum(near(np.stack([x, a, z], 1), (6.1, .2, -.25), (5.2, .5, -.7), r=.55) * .9, arm * .12), knob=smooth(4.2, 4.6, x) * smooth(.5, .8, e))


def _detail(N, pos, col, rough):
    n = N.noise(pos, 1.6, 7, .62); f = N.noise(pos, 16, 5, .65)
    ed = N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", n, .5), 1.0), N.m("MULTIPLY", N.attr("wing"), .9)); white = N.mix(f, (.42, .44, .44), (.72, .73, .71))
    col = N.mix(N.m("MULTIPLY", N.step(.45, .55, ed), .92), col, white)
    col = N.mix(N.m("MULTIPLY", N.step(.50, .60, N.m("ADD", N.attr("fl"), N.m("MULTIPLY", N.m("SUBTRACT", n, .5), 1.2))), .85), col, white)
    col = N.mix(N.m("MULTIPLY", N.step(.600, .665, N.m("ADD", N.m("MULTIPLY", N.attr("belly"), .20), n)), .85), col, white)
    v = N.n("ShaderNodeTexVoronoi", {"Vector": pos, "Scale": 9.0, "Randomness": 1.0}, out=None, feature="F1"); rd = N.xyz(v.outputs["Color"])[0]                 # barnacles
    b = N.m("MULTIPLY", N.step(.30, .24, N.m("DIVIDE", v.outputs["Distance"], N.m("ADD", .5, rd))), N.step(.58, .66, N.m("ADD", N.m("MULTIPLY", N.attr("crust"), .45), N.m("MULTIPLY", rd, .45))))
    col = N.mix(N.m("MULTIPLY", b, .8), col, (.55, .54, .47))
    scr = N.step(.66, .70, N.noise(N.v("MULTIPLY", pos, (.5, 6, 3)), 2.4, 4, .6)); col = N.mix(N.m("MULTIPLY", scr, .28), col, (.34, .36, .37))
    return col, N.m("ADD", N.m("MULTIPLY", b, .030), N.m("ADD", N.m("MULTIPLY", f, .010), N.m("MULTIPLY", n, .02))), .52


def materials(fog=None, tint=None):
    skin = coat_material(((.010, .012, .015), (.030, .034, .040)), [("belly", (.05, .055, .06), (.11, .12, .125))], fog, tint, rough=.5, spec=.32, scale=1.0, mottle=.3, bump=(60, .2, .004), rim=(.01, .01, .01), detail=_detail)
    return skin, None, eyeball_material(((.008, .006, .005), (.05, .035, .022)), size=.8, pupil=.5, fog=fog)


def gait(t, rate=.17, amp=.20):
    """turn, move, speed: slow strokes of the tail, wings held wide."""
    w = 2 * np.pi * rate * t; turn = wave(t, rate, amp, ["b1", "b2", "b3", "b4"], lag=.45, axis="pitch", grow=1.2)
    turn["fluke"] = (0, -.34 * np.cos(w - 2.3), 0)
    for side, s in ((".L", 1), (".R", -1)):
        turn["tip" + side] = rot(s * .16 * np.sin(w - 3.2), 0, 0)
        turn["arm" + side] = rot(s * (.16 * np.sin(w * .8 + .6) - .05), .10 * np.cos(w * .8), s * .08 * np.sin(w * .8)); turn["hand" + side] = rot(s * .15 * np.sin(w * .8 - .3), 0, 0)
    turn["head"] = (0, .03 * np.cos(w), 0)
    return turn, {"body": (0, 0, -.10 * np.sin(w - .4))}, 1.7

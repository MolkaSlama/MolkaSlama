"""Weddell seal, 2.8 m (metres, +X forward): a fat barrel with a small smiling head."""
import numpy as np
from creature import *

VOXEL, RELAX, SET = .0105, 8, "water"
_X = np.array([-1.22, -1.08, -.85, -.50, -.10, .25, .55, .80, .96, 1.07, 1.16, 1.235, 1.29, 1.325])
_W = np.array([.055, .100, .175, .275, .345, .330, .262, .184, .152, .144, .112, .078, .060, .028])
_H = np.array([.055, .092, .160, .258, .330, .322, .258, .184, .150, .136, .092, .060, .048, .024])
_Z = np.array([.02, .02, .01, 0, 0, 0, .01, .03, .048, .052, .024, .004, -.002, -.004])
WD, HT, ZC = (PchipInterpolator(_X, y, extrapolate=True) for y in (_W, _H, _Z))
BONES = pair({
    "body": (None, (.20, 0, 0), (-.20, 0, 0), .38), "chest": ("body", (.30, 0, 0), (.62, 0, .01), .32), "neck": ("chest", (.70, 0, .02), (.92, 0, .04), .19),
    "head": ("neck", (.98, 0, .045), (1.30, 0, .02), .13), "b1": ("body", (-.25, 0, 0), (-.60, 0, 0), .32), "b2": ("b1", (-.62, 0, .01), (-.95, 0, .02), .20), "b3": ("b2", (-.97, 0, .02), (-1.18, 0, .02), .11),
    "hind.L": ("b3", (-1.17, .045, .02), (-1.56, .13, .02), .085), "arm.L": ("chest", (.50, .25, -.14), (.36, .38, -.20), .080), "hand.L": ("arm.L", (.36, .38, -.20), (.14, .53, -.27), .080)})
EYES = dict(bone="head", pos=(1.092, .100, .098), dir=(.50, .70, .48), r=.0350, open=(66, 60), tilt=-8, sink=.92)


_q = lambda x: np.where(x > 1.04, 1.04 + (x - 1.04) * .72, x)                # a short muzzle
_u = lambda x: np.where(x > 1.04, 1.04 + (x - 1.04) / .72, x)


def parts():
    p = [tube(np.stack([_X, 0 * _X, _Z], 1), _W, _H, n=80, rows=150)]
    p += both(ball((1.255, .036, -.014), (.058, .046, .040)))                                    # whisker pads
    p += both(blade((.53, .22, -.13), (.12, .55, -.28), (.80, .60, 0), [.060, .070, .066, .050, .014], [.060, .074, .074, .060, .020], (.038, .016), bow=(.02, .02, 0)))
    for s in (1, -1):                                                                           # hind flippers, sole to sole: long outer toes, a web drawn in between them
        y0, y1 = s * .045, s * .150
        p.append(blade((-1.10, y0, .035), (-1.67, y1, .175), (0, 0, 1), [.050, .046, .044, .036, .010], [.050, .052, .050, .036, .010], (.036, .014)))
        p.append(blade((-1.10, y0, .005), (-1.63, y1, -.135), (0, 0, 1), [.050, .052, .050, .036, .010], [.050, .046, .042, .034, .010], (.036, .014)))
        p.append(blade((-1.10, y0, .02), (-1.52, y0 + .80 * (y1 - y0), .02), (0, 0, 1), [.060, .066, .090, .098, .060], [.060, .066, .088, .094, .060], (.036, .013)))
    return [(np.stack([_q(V[:, 0]), V[:, 1], V[:, 2]], 1), F) for V, F in p]


def _mouth(x):
    return np.interp(x, [1.10, 1.15, 1.22, 1.30, 1.33], [.000, -.026, -.044, -.034, -.026])


def sculpt(P, N):
    x, y, z = P.T; x = _u(x); a = np.abs(y)
    m = np.exp(-((z - _mouth(x)) / .0042) ** 2) * smooth(1.095, 1.12, x) * (N[:, 2] < .75)
    nos = np.exp(-(((a - .016 - .30 * (1.318 - x)) / .0050) ** 2 + ((x - 1.300) / .017) ** 2)) * (z > .004)
    dig = sum(np.exp(-((z - .02 - k * (.05 + .20 * smooth(-1.25, -1.6, x))) / .009) ** 2) for k in (-.5, 0, .5)) * smooth(-1.30, -1.42, x)
    return P - N * (m * .0085 + nos * .011 + dig * .004)[:, None]


def paint(P, N):
    x, y, z = P.T; x = _u(x); a = np.abs(y); xc = np.clip(x, -1.22, 1.32); e = (z - ZC(xc)) / HT(xc)
    fin = np.maximum(smooth(-1.18, -1.28, x), smooth(.0, .05, a - WD(xc)) * (x < .62) * (x > 0) * (z < -.05))
    A = np.stack([x, a, z], 1)
    return dict(belly=smooth(.25, -.65, e + .12 * np.sin(x * 7) * np.sin(y * 9 + 1)) * (1 - fin), side=smooth(.75, .2, e) * (1 - fin),
                muzzle=near(A, (1.27, .035, -.018), (1.20, .07, -.036), r=.058), mouth=np.exp(-((z - _mouth(x)) / .0036) ** 2) * smooth(1.10, 1.12, x) * (N[:, 2] < .75),
                nose=near(A, (1.322, 0, .004), (1.305, .016, .020), r=.024), fin=fin, eye=near(A, (1.112, .100, .098), r=.060, soft=.9))


def _detail(N, pos, col, rough):
    """Short flat hair, and the pale streaks and blotches every Weddell seal wears differently."""
    w = N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": 5, "Detail": 4}, out="Color"), scale=.20))
    b = N.noise(N.v("MULTIPLY", w, (.55, 1, 1)), 7.5, 4, .55); s = N.noise(N.v("MULTIPLY", w, (.45, 1, 1)), 19, 4, .6)
    on = N.m("ADD", N.m("MULTIPLY", N.attr("side"), .10), N.m("MULTIPLY", N.attr("belly"), .06))
    k = N.m("MAXIMUM", N.step(.66, .80, N.m("ADD", b, on)), N.step(.655, .74, N.m("ADD", s, on)))
    k = N.m("MULTIPLY", k, N.m("SUBTRACT", 1, N.m("MAXIMUM", N.attr("fin"), N.attr("muzzle"))))
    col = N.mix(N.m("MULTIPLY", k, .55), col, N.mix(s, (.24, .27, .27), (.46, .46, .43)))
    dk = N.m("MULTIPLY", N.step(.60, .66, N.noise(N.v("ADD", w, (3, 1, 5)), 15, 4, .6)), N.attr("belly"))
    col = N.mix(N.m("MULTIPLY", dk, .7), col, (.05, .055, .065))
    hair = N.noise(N.v("MULTIPLY", pos, (1, 9, 9)), 130, 3, .6)
    col = N.mix(N.m("MULTIPLY", N.step(.4, .75, hair), .35), col, N.v("SCALE", col, scale=.5))
    fold = N.m("MULTIPLY", N.noise(N.v("MULTIPLY", pos, (4, 1, 1)), 6, 3, .5), .010)
    return col, N.m("ADD", N.m("MULTIPLY", hair, .0011), fold), .48


def WHISKERS():
    g = np.random.default_rng(6); return [("head", (_q(1.235 + .016 * j), .078 - .010 * j, -.006 - .013 * i), (.35 + .1 * j + g.normal(0, .06), 1, -.25 - .22 * i + g.normal(0, .06)), .085 + .03 * g.random()) for i in range(4) for j in range(4)]


def materials(fog=None, tint=None):
    skin = coat_material(((.026, .030, .037), (.075, .083, .095)),
                         [("belly", (.26, .27, .27), (.46, .46, .44)), ("muzzle", (.20, .19, .17), (.36, .34, .30)), ("fin", (.035, .038, .044), (.085, .090, .100)), ("eye", (.03, .03, .035), (.07, .072, .078)),
                          ("nose", (.006, .006, .007), (.016, .016, .018)), ("mouth", (.006, .005, .006), (.014, .012, .013))], fog, tint, rough=.5, spec=.32, scale=7, mottle=.16, bump=(500, .2, .0005), rim=(.005, .005, .006), gloss=("nose", .25, .5), detail=_detail)
    return skin, None, eyeball_material(((.004, .003, .003), (.022, .013, .009)), size=.93, pupil=.62, white=((.02, .015, .015), (.05, .04, .04)), fog=fog)


def gait(t, rate=.55, amp=.34):
    """turn, move, speed: the hind part sweeps from side to side, the front flippers only steer."""
    w = 2 * np.pi * rate * t; turn = wave(t, rate, amp, ["b1", "b2", "b3"], lag=.55, axis="yaw", grow=1.0)
    for side, s in ((".L", 1), (".R", -1)):
        turn["hind" + side] = (0, 0, .42 * np.sin(w - 4.0) + s * .05)
        turn["arm" + side] = rot(s * (-.18 + .05 * np.sin(w * .5)), 0, s * .30); turn["hand" + side] = rot(s * -.10, 0, s * .15)
    turn["chest"] = (0, 0, -.05 * np.sin(w)); turn["neck"], turn["head"] = (0, -.04, .05 * np.sin(w)), (0, .02 * np.sin(w * .6), .03 * np.sin(w))
    return turn, {}, 1.4

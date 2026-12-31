"""Reef manta ray, 4 m from wing tip to wing tip (metres, +X forward)."""
import sys
import numpy as np
from creature import *
from creature import _cap

VOXEL, RELAX, SET = .0125, 8, "water"
_S = [0, .10, .20, .32, .46, .62, .78, .90, 1.0]                                    # station on the half span
_LE = [.60, .60, .55, .47, .34, .13, -.12, -.34, -.60]                              # leading edge
_TE = [-.74, -.72, -.64, -.46, -.35, -.36, -.42, -.49, -.64]                        # trailing edge
_TH = [.185, .180, .150, .105, .072, .046, .031, .025, .020]                        # half thickness
_f = lambda y: PchipInterpolator(_S, y)
LE, TE, TH = _f(_LE), _f(_TE), _f(_TH)
_W = [.18, .55, .85, 1.15, 1.42, 1.67, 1.98]                                        # wing joints, from the shoulder out
_ax = lambda y: float((LE(y / 2) * .45 + TE(y / 2) * .55))

BONES = {
    "body": (None, (0, 0, 0), (.30, 0, 0), .34),
    "back": ("body", (-.02, 0, 0), (-.50, 0, 0), .30),
    "tail1": ("back", (-.70, 0, .0), (-1.05, 0, .0), .06), "tail2": ("tail1", (-1.05, 0, 0), (-1.45, 0, 0), .06),
    "tail3": ("tail2", (-1.45, 0, 0), (-1.95, 0, 0), .06),
    "lobe.L": ("body", (.62, .27, -.01), (1.0, .23, -.06), .075)}
for _i in range(6):
    BONES[f"w{_i}.L"] = (f"w{_i - 1}.L" if _i else "body", (_ax(_W[_i]), _W[_i], 0), (_ax(_W[_i + 1]), _W[_i + 1], 0), .26)
BONES = pair(BONES)
EYES = dict(bone="body", pos=(.545, .325, .000), dir=(.22, .96, .06), r=.022, open=(52, 38), tilt=0, sink=1.0, iris=.85)


def parts():
    q = np.linspace(-1, 1, 150); q = np.sign(q) * np.abs(q) ** .92
    a = np.abs(q); l, t, th = LE(a), TE(a), TH(a)
    k = np.linspace(0, 2 * np.pi, 44, endpoint=False); c = (1 - np.cos(k)) / 2
    x = l[:, None] - (l - t)[:, None] * c
    up = np.sin(k) * np.clip(c, 0, 1) ** .02 * np.sqrt(np.clip(1 - .93 * c, 0, 1)) * 1.12
    z = up * th[:, None] * np.where(np.sin(k) < 0, .80, 1.05) + .030 * (1 - a[:, None])
    V = np.stack([x, np.repeat((q * 2.0)[:, None], 44, 1), z], -1)
    p = [_cap(V.reshape(-1, 3), 150, 44)]
    p.append(tube([(-.10, 0, .02), (.25, 0, .02), (.50, 0, .012), (.665, 0, .006)], [.26, .335, .335, .305], [.15, .145, .108, .070]))     # the broad flat head
    p.append(tube([(-.55, 0, .01), (-.80, 0, .01), (-1.10, 0, .008), (-1.50, 0, .004), (-1.95, 0, 0)], [.10, .042, .026, .021, .018], [.075, .036, .025, .021, .018]))
    p.append(blade((-.60, 0, .06), (-.80, 0, .20), (1, 0, .5), [.13, .09, .03], [.05, .05, .03], (.024, .018)))                          # small back fin
    # the two rolled lobes that funnel plankton into the mouth
    p += both(blade((.56, .292, .000), (1.02, .235, -.085), (0, .10, 1), [.066, .078, .072, .050, .016], [.070, .092, .090, .066, .020], (.036, .020), bow=(0, .035, 0)))
    return p


def sculpt(P, N):
    x, y, z = P.T; a = np.abs(y)
    P = P.copy()
    # the wide mouth between the lobes
    gap = .050 * np.sqrt(np.clip(1 - (a / .262) ** 2.6, 0, 1))
    m = smooth(.262, .215, a) * smooth(1.05, .70, np.abs(z - .004) / (gap + 1e-4)) * smooth(.56, .60, x)
    P[:, 0] -= .20 * m
    # five gill slits on each side of the belly
    for i in range(5):
        g = np.exp(-(((x - (.27 - .085 * i - .10 * (a - .17))) / .009) ** 2)) * smooth(.075, .10, a) * smooth(.27 - .012 * i, .235 - .012 * i, a) * (N[:, 2] < -.3)
        P[:, 2] += .018 * g
    return P


def paint(P, N):
    x, y, z = P.T; a = np.abs(y) / 2
    low = smooth(.06, -.16, N[:, 2] + .10 * np.sin(x * 9) * np.sin(y * 7))
    q = (LE(np.minimum(a, 1)) - x) / (LE(np.minimum(a, 1)) - TE(np.minimum(a, 1)) + 1e-6)                    # 0 leading .. 1 trailing edge
    edge = low * np.maximum(smooth(.66, .97, q + .06 * np.sin(y * 11)), smooth(.80, 1.0, a) * .9)            # smoky margin under the wings
    A = np.stack([x, np.abs(y), 0 * z], 1)
    sh = near(A, (.36, .33, 0), (.22, .62, 0), (.10, .86, 0), r=.120, soft=.85) * (1 - low) * (.80 + .20 * np.sin(x * 17 + 2 * np.sin(y * 9)))                    # white shoulders
    mouth = smooth(.258, .235, np.abs(y)) * smooth(1.0, .80, np.abs(z - .004) / (.050 * np.sqrt(np.clip(1 - (np.abs(y) / .262) ** 2.6, 0, 1)) + 1e-4)) * smooth(.40, .44, x) * smooth(.662, .60, x)
    gill = sum(np.exp(-(((x - (.27 - .085 * i - .10 * (np.abs(y) - .17))) / .010) ** 2)) for i in range(5)) * smooth(.075, .10, np.abs(y)) * smooth(.29, .24, np.abs(y)) * low
    lobe = smooth(.62, .70, x) * smooth(.12, .16, np.abs(y))
    eye = smooth(.004, .001, lid_edge(P, EYES))
    tipw = (1 - low) * smooth(.90, .98, a) * .5
    return dict(back=1 - low, belly=low * (1 - lobe * smooth(.0, .5, N[:, 1] * np.sign(y))), edge=np.clip(edge, 0, 1), shoulder=np.clip(sh + tipw, 0, 1), dark=np.clip(np.maximum(np.maximum(mouth, gill * .9), eye), 0, 1),
                spots=low * smooth(.42, .22, a) * smooth(-.70, -.50, x) * smooth(.45, .25, x))


def _detail(N, pos, col, rough):
    fine, n = N.noise(pos, 150, 5, .65), N.noise(pos, 9, 6, .65)
    # every manta carries its own pattern of black spots on the belly
    q = N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": 14, "Detail": 3}, out="Color"), scale=.05))
    q = N.v("MULTIPLY", q, (1, 1, 0))
    v = N.n("ShaderNodeTexVoronoi", {"Vector": q, "Scale": 8.0, "Randomness": 1.0}, out=None, feature="F1")
    r = N.m("SUBTRACT", N.m("MULTIPLY", N.xyz(v.outputs["Color"])[0], .42), .12)
    sp = N.m("MULTIPLY", N.step(.03, -.03, N.m("SUBTRACT", v.outputs["Distance"], r)), N.attr("spots"))
    col = N.mix(N.m("MULTIPLY", sp, .92), col, (.016, .018, .022))
    scr = N.step(.665, .70, N.noise(N.v("MULTIPLY", pos, (1.5, 26, 6)), 2.2, 3, .6))                           # old scratches
    col = N.mix(N.m("MULTIPLY", scr, .16), col, (.30, .32, .33))
    col = N.mix(N.m("MULTIPLY", N.step(.45, .75, n), .22), col, N.mix(.5, col, (.05, .065, .075)))
    return col, N.m("ADD", N.m("MULTIPLY", fine, .0012), N.m("MULTIPLY", n, .004)), .52


def materials(fog=None, tint=None):
    skin = coat_material(((.010, .012, .016), (.034, .039, .047)),
                         [("shoulder", (.20, .22, .24), (.52, .54, .55)), ("belly", (.50, .52, .52), (.74, .76, .75)), ("edge", (.060, .070, .080), (.15, .17, .19)),
                          ("dark", (.0035, .004, .005), (.010, .012, .014))], fog, tint, rough=.5, spec=.32, scale=2.2, mottle=.25, bump=(320, .2, .0006), rim=(.008, .009, .01), gloss=("back", .72, .05), detail=_detail)          # matt back: no white sheen against the sun
    return skin, None, eyeball_material(((.006, .005, .004), (.045, .035, .022)), size=.86, pupil=.5, white=((.03, .03, .03), (.08, .08, .08)), fog=fog)


def gait(t, rate=.30, amp=.115):
    """turn, move, speed: slow wing beats that run from the shoulder out to the tip."""
    w = 2 * np.pi * rate * t
    turn = {}
    for i in range(6):
        up = amp * (1 + .22 * i) * np.sin(w - .42 * i) + (.022 if i < 3 else -.018)
        tw = -.045 * (1 + .35 * i) * np.cos(w - .42 * i)                                        # the leading edge pitches with the stroke
        for side, s in ((".L", 1), (".R", -1)):
            turn[f"w{i}{side}"] = rot(s * up, tw, 0)
    turn["body"] = (0, .025 * np.cos(w), 0)
    for i in (1, 2, 3):
        turn[f"tail{i}"] = (0, .05 * np.sin(w - .7 * i), .05 * np.sin(w * .5 - .8 * i))
    for side, s in ((".L", 1), (".R", -1)):
        turn["lobe" + side] = rot(0, .05 * np.sin(w * .5), s * -.05)
    return turn, {"body": (0, 0, -.055 * np.sin(w - .3))}, 1.5

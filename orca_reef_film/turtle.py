"""Green sea turtle: worked example of a flipper swimmer with a patterned shell (metres)."""
import sys
import numpy as np
from creature import *

VOXEL, RELAX, SET = .0046, 10, "water"
BONES = pair({
    "body": (None, (0, 0, 0), (-.30, 0, 0), .26),
    "chest": ("body", (.05, 0, 0), (.30, 0, 0), .24),
    "neck": ("chest", (.36, 0, .010), (.46, 0, .025), .060),
    "head": ("neck", (.47, 0, .028), (.62, 0, .020), .060),
    "arm.L": ("chest", (.300, .215, -.010), (.345, .400, -.020), .055),
    "hand.L": ("arm.L", (.345, .400, -.020), (.215, .600, -.030), .055),
    "tip.L": ("hand.L", (.215, .600, -.030), (.020, .770, -.035), .055),
    "hip.L": ("body", (-.370, .170, -.025), (-.500, .270, -.035), .055),
    "foot.L": ("hip.L", (-.500, .270, -.035), (-.640, .330, -.040), .055),
})
EYES = dict(bone="head", pos=(.556, .038, .041), dir=(.45, .86, .20), r=.0190, open=(50, 31), tilt=-12, sink=.95)

# the plates of the shell: 5 along the spine, 4 pairs beside it, a rim of small ones
_V = [(.33, 0), (.185, 0), (.02, 0), (-.145, 0), (-.30, 0)]
_C = [(.265, .165), (.10, .215), (-.075, .205), (-.235, .150)]
_M = [(.425 * np.cos(a) - .01, .345 * np.sin(a) * (1 - .10 * np.cos(a) * -1)) for a in np.linspace(.13, np.pi - .13, 12)]
SITES = np.array(_V + _C + [(x, -y) for x, y in _C] + _M + [(x, -y) for x, y in _M])


def parts():
    a = np.linspace(-1, 1, 15)
    w = .345 * (1 - np.abs(a) ** 2.5) ** .60 * (1 + .14 * a)                                    # heart-shaped: widest in front
    shell = tube(np.stack([a * .435 - .01, 0 * a, .045 + .012 * (1 - a ** 2)], 1), np.maximum(w, .02), np.maximum(.125 * (1 - np.abs(a) ** 2.4) ** .62, .012), n=72, rows=90)
    V, F = shell
    V = V.copy(); V[:, 2] = np.where(V[:, 2] < .05, .05 + (V[:, 2] - .05) * .72, V[:, 2])      # flat plastron
    p = [(V, F),
         tube([(.30, 0, .015), (.40, 0, .018), (.48, 0, .028)], [.115, .072, .055], [.075, .060, .052]),
         tube([(.445, 0, .028), (.49, 0, .033), (.54, 0, .033), (.585, 0, .024), (.622, 0, .010), (.640, 0, .000)], [.040, .057, .056, .043, .026, .010], [.040, .052, .052, .043, .031, .014])]
    # front flippers: a long backward-swept wing made of two blades
    p += both(tube([(.27, .15, -.005), (.315, .27, -.012), (.345, .40, -.020)], [.080, .066, .060], [.045, .030, .021], ref=(1, -.2, 0)))
    p += both(blade((.330, .345, -.016), (.010, .775, -.035), (1, .72, 0), [.040, .062, .052, .036, .018, .004], [.026, .064, .072, .056, .034, .004], (.018, .0075), bow=(.060, .040, .004)))
    p += both(blade((-.330, .130, -.018), (-.650, .335, -.040), (.55, .83, 0), [.050, .055, .062, .056, .010], [.045, .055, .066, .060, .010], (.024, .008)))
    p.append(tube([(-.38, 0, .000), (-.47, 0, -.015), (-.53, 0, -.028)], [.050, .024, .006], [.032, .018, .006]))
    return p


def _plates(P):
    d = np.sort(np.stack([np.hypot(P[:, 0] - x, (P[:, 1] - y) * 1.0) for x, y in SITES], 1), 1)
    return d[:, 1] - d[:, 0]                                                                    # 0 on the seams


def _shell(P):
    x, y, z = P.T
    r = np.hypot((x + .01) / .455, y / (.375 * (1 + .14 * (x + .01) / .435)))
    neck = smooth(.330, .365, x) * smooth(.13, .10, np.abs(y))
    return smooth(1.05, .99, r) * smooth(.005 + .085 * neck, .030 + .075 * neck, z)


def sculpt(P, N):
    s = _shell(P)
    seam = np.exp(-(_plates(P) / .0075) ** 2) * s
    beak = np.exp(-((P[:, 2] - .002 + .10 * (.60 - P[:, 0])) / .0022) ** 2) * smooth(.545, .565, P[:, 0]) * (np.abs(P[:, 1]) > .004)
    nos = sum(np.exp(-(np.linalg.norm(P - [.634, k * .006, .017], axis=1) / .003) ** 2) for k in (1, -1))
    return P - N * (seam * .0045 + beak * .0032 + nos * .004)[:, None]


def paint(P, N):
    x, y, z = P.T
    s = _shell(P)
    D = np.stack([np.hypot(x - a, y - b) for a, b in SITES], 1); i = D.argmin(1)
    size = np.where(i < len(_V) + 2 * len(_C), .085, .045)
    # each plate grows outward from a point near its back edge: rays and rings start there
    gx, gy = (x - SITES[i, 0]) / size + .75, (y - SITES[i, 1]) / size + .35 * np.sign(SITES[i, 1])
    under = smooth(-.10, -.50, N[:, 2] + .25 * np.sin(x * 31) * np.sin(y * 27 + 1)) * (1 - s)
    face = near(np.stack([x, np.abs(y), z], 1), (.60, .012, -.012), (.52, .035, -.022), r=.026) * (1 - s)
    fold = near(np.stack([x, np.abs(y), z], 1), (.32, .0, .02), (.455, 0, .02), r=.085) * (1 - s)
    return dict(shell=s, seam=np.exp(-(_plates(P) / .0042) ** 2) * s, gx=gx, gy=gy, plate=np.random.default_rng(4).uniform(0, 1, len(SITES))[i],
                ring=np.minimum(_plates(P) / size, 1), pale=np.maximum(under, face * .55), fold=fold)


def _detail(N, pos, col, rough):
    """Everything finer than the mesh: scales, leathery folds, the flames and growth rings of the shell."""
    sh, fold = N.step(.35, .65, N.attr("shell")), N.attr("fold")
    n = N.noise(pos, 34, 5, .65); fine = N.noise(pos, 260, 4, .65)
    # --- skin
    e, c = scales(N, pos, .021)
    seam = N.m("SUBTRACT", 1, N.step(.0003, N.m("ADD", .0002, N.m("MULTIPLY", N.m("MULTIPLY", n, n), .0065)), e))
    skin = N.mix(N.m("MULTIPLY", c, .55), col, N.mix(.5, col, (.10, .045, .014)))
    skin = N.mix(N.m("MULTIPLY", N.step(.52, .72, fine), .35), skin, (.012, .009, .006))
    keep = N.m("SUBTRACT", 1, N.m("MULTIPLY", N.attr("pale"), .75))
    skin = N.mix(N.m("MULTIPLY", N.m("MULTIPLY", seam, keep), .80), skin, N.mix(n, (.24, .17, .075), (.46, .36, .19)))
    creases = N.noise(N.v("MULTIPLY", pos, (3.4, 1, 1)), 30, 4, .55)
    h1 = N.m("ADD", N.m("MULTIPLY", N.step(0, .0045, e), .0011), N.m("ADD", N.m("MULTIPLY", N.m("MULTIPLY", creases, fold), .010), N.m("MULTIPLY", fine, .00035)))
    # --- shell
    gx, gy = N.attr("gx"), N.attr("gy")
    ang = N.m("ARCTAN2", gy, gx)
    rad = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", gx, gx), N.m("MULTIPLY", gy, gy)))
    q = N.n("ShaderNodeCombineXYZ", {"X": N.m("MULTIPLY", ang, 5.0), "Y": N.m("MULTIPLY", rad, .55), "Z": N.m("MULTIPLY", N.attr("plate"), 40)})
    f1, f2 = N.noise(q, 1.5, 4, .60), N.noise(N.v("ADD", q, (7, 3, 1)), 4.5, 4, .65)
    flame = N.m("ADD", N.m("MULTIPLY", f1, .65), N.m("MULTIPLY", f2, .35))
    body = N.mix(N.step(.42, .53, flame), (.030, .015, .006), (.150, .068, .020))
    body = N.mix(N.m("MULTIPLY", N.step(.54, .63, flame), .85), body, (.42, .22, .065))
    body = N.mix(N.m("MULTIPLY", N.attr("plate"), .30), body, (.05, .030, .012))
    rings = N.m("SINE", N.m("ADD", N.m("MULTIPLY", N.attr("ring"), 75), N.m("MULTIPLY", n, 5)))
    algae = N.step(.50, .68, N.m("ADD", N.m("MULTIPLY", N.noise(pos, 7, 6, .7), .8), N.m("MULTIPLY", N.m("SUBTRACT", fine, .4), .5)))
    body = N.mix(N.m("MULTIPLY", algae, .55), body, N.mix(fine, (.045, .052, .020), (.13, .135, .065)))
    scratch = N.step(.67, .72, N.noise(N.v("MULTIPLY", pos, (6, 60, 6)), 3, 3, .6))
    body = N.mix(N.m("MULTIPLY", scratch, .30), body, (.22, .19, .13))
    body = N.mix(N.m("MULTIPLY", N.attr("seam"), .75), body, N.mix(fine, (.020, .016, .009), (.12, .10, .06)))
    h2 = N.m("ADD", N.m("MULTIPLY", rings, .00016), N.m("ADD", N.m("MULTIPLY", algae, .0006), N.m("SUBTRACT", N.m("MULTIPLY", fine, .0004), N.m("MULTIPLY", scratch, .0004))))
    ro = lerp_(N, sh, N.m("ADD", .50, N.m("MULTIPLY", seam, .20)), N.m("ADD", .42, N.m("MULTIPLY", algae, .45)))
    return N.mix(sh, skin, body), lerp_(N, sh, h1, h2), ro


def materials(fog=None, tint=None):
    skin = coat_material(((.030, .017, .008), (.115, .060, .022)),
                         [("shell", (.05, .03, .012), (.12, .07, .03)), ("pale", (.30, .26, .16), (.50, .45, .31))],
                         fog, tint, rough=.5, spec=.35, scale=7, bump=(420, .35, .0004), rim=(.010, .008, .006), detail=_detail)
    return skin, None, eyeball_material(((.006, .004, .003), (.040, .024, .012)), size=.86, pupil=.46, white=((.03, .02, .012), (.07, .05, .03)), fog=fog)


def gait(t, rate=.42, amp=.62):
    """turn, move, speed: the slow underwater flight of the front flippers; hind ones steer."""
    w = 2 * np.pi * rate * t
    turn = {}
    for side, s in ((".L", 1), (".R", -1)):
        up = amp * np.sin(w) + .10
        turn["arm" + side] = rot(s * up, -.42 * np.cos(w), s * -.16 * np.cos(w))              # beat, twist, sweep
        turn["hand" + side] = rot(s * amp * .50 * np.sin(w - .75), -.20 * np.cos(w - .5), 0)
        turn["tip" + side] = rot(s * amp * .55 * np.sin(w - 1.35), -.10 * np.cos(w - 1), 0)
        turn["hip" + side] = rot(s * .10 * np.sin(w * .5 + s), .06 * np.sin(w * .5), s * .10 * np.sin(w * .5))
        turn["foot" + side] = rot(s * .14 * np.sin(w * .5 - .8 + s), 0, 0)
    turn["body"] = (0, .035 * np.cos(w), 0)
    turn["neck"], turn["head"] = (0, -.05 * np.cos(w) - .02, 0), (0, .03 * np.cos(w), .05 * np.sin(w * .31))
    return turn, {"body": (0, 0, -.018 * np.sin(w))}, .75

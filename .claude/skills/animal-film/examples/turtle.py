"""Green sea turtle: worked example of a flipper swimmer with a patterned shell (metres)."""
import sys
import numpy as np
from creature import *

VOXEL, RELAX = .0065, 9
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
EYES = dict(bone="head", pos=(.553, .040, .045), dir=(.42, .86, .24), r=.0165, open=(47, 33), tilt=-8)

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
    p += both(blade((.330, .345, -.016), (.010, .775, -.035), (1, .72, 0), [.040, .062, .052, .036, .018, .004], [.050, .072, .072, .056, .034, .004], (.018, .0075), bow=(.060, .040, .004)))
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
    # scales of head and flippers: cells of a point set scattered on the skin itself
    r = np.random.default_rng(2)
    skin = np.where((s < .2) & (N[:, 2] > -.6))[0]
    size = lambda q: np.where(q[:, 0] > .42, .017, .023)
    keep = []
    for i in r.permutation(skin)[:9000]:
        q = P[i]
        if not keep or np.min(np.linalg.norm(P[keep] - q, axis=1) / size(P[keep])) > 1:
            keep.append(i)
    d = cKDTree(P[keep]).query(P, 2)[0]
    edge = smooth(.0045, .0012, d[:, 1] - d[:, 0]) * (1 - s)
    ray = .5 + .5 * np.sin(np.arctan2(y - 0, x - .0) * 34 + 6 * _plates(P) / .08)
    under = smooth(-.15, -.55, N[:, 2]) * (1 - s)
    return dict(shell=s, ray=s * smooth(.35, .9, ray) * smooth(.0, .05, _plates(P)) * .8, seam=np.maximum(np.exp(-(_plates(P) / .0050) ** 2) * s, 0), edge=edge * (1 - under * .5), pale=under)


def materials(fog=None, tint=None):
    skin = coat_material(((.028, .024, .014), (.105, .080, .042)),
                         [("shell", (.040, .026, .012), (.120, .072, .028)), ("ray", (.17, .105, .035), (.33, .20, .07)), ("seam", (.10, .085, .055), (.17, .14, .085)),
                          ("pale", (.36, .32, .20), (.55, .49, .33)), ("edge", (.24, .21, .125), (.42, .37, .22))],
                         fog, tint, rough=.55, spec=.12, scale=7, bump=(90, .3, .0012))
    return skin, None, eyeball_material(((.012, .008, .005), (.050, .032, .018)), size=.80, pupil=.42, fog=fog)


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

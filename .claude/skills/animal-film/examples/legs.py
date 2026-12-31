"""Neutral four-legged mannequin with fur (metres, feet on z = 0). It is no real species: it only shows how
bones, body parts, coat and gait fit together. Replace every measurement, colour and hair length."""
import sys
import numpy as np
from creature import *

VOXEL, RELAX, FUR = .0034, 10, 900000
C0, TILT = np.array([.47, 0, .745]), .25                                    # midpoint between the eyes; muzzle points down a little
_c, _s = np.cos(TILT), np.sin(TILT)


def H(u, y, v):
    """Head coordinates (forward, side, up from the eyes) -> body space. Move or tilt the head with C0, TILT."""
    return np.array([C0[0] + _c * u + _s * v, y, C0[2] - _s * u + _c * v])


def local(P):
    q = P - C0
    return _c * q[:, 0] - _s * q[:, 2], np.abs(P[:, 1]), _s * q[:, 0] + _c * q[:, 2]


BONES = pair({
    "body": (None, (0, 0, .56), (-.15, 0, .57), .12),
    "hips": ("body", (-.15, 0, .57), (-.40, 0, .56), .11),
    "chest": ("body", (0, 0, .56), (.26, 0, .54), .13),
    "neck": ("chest", (.26, 0, .59), (.37, 0, .69), .080),
    "head": ("neck", (.39, 0, .715), tuple(H(.08, 0, -.03)), .070),
    "ear.L": ("head", tuple(H(-.070, .055, .045)), tuple(H(-.085, .080, .110)), .030),
    "tail1": ("hips", (-.41, 0, .57), (-.52, 0, .49), .035),
    "tail2": ("tail1", (-.52, 0, .49), (-.60, 0, .38), .035),
    "tail3": ("tail2", (-.60, 0, .38), (-.64, 0, .27), .035),
    "upper.L": ("chest", (.25, .065, .50), (.175, .080, .355), .052),
    "fore.L": ("upper.L", (.175, .080, .355), (.205, .075, .125), .026),
    "pastern.L": ("fore.L", (.205, .075, .125), (.232, .075, .040), .021),
    "hand.L": ("pastern.L", (.232, .075, .040), (.280, .075, .018), .024),
    "thigh.L": ("hips", (-.33, .065, .53), (-.235, .088, .355), .065),
    "shin.L": ("thigh.L", (-.235, .088, .355), (-.405, .078, .195), .029),
    "hock.L": ("shin.L", (-.405, .078, .195), (-.375, .078, .040), .020),
    "paw.L": ("hock.L", (-.375, .078, .040), (-.315, .078, .018), .024),
})
EYES = dict(bone="head", pos=tuple(H(.002, .037, 0)), dir=tuple(H(.70, .69, .10) - H(0, 0, 0)), r=.0115, open=(50, 34), tilt=-12, sink=.95, iris=.82)


def parts():
    h = lambda *q: H(*q)
    p = [tube([(-.45, 0, .54), (-.39, 0, .55), (-.21, 0, .565), (0, 0, .545), (.17, 0, .530), (.29, 0, .545), (.33, 0, .56)],           # trunk
              [.03, .075, .078, .088, .088, .070, .032], [.035, .090, .085, .118, .132, .105, .045]),
         tube([(.18, 0, .57), (.29, 0, .62), (.36, 0, .68), (.42, 0, .728)], [.078, .072, .064, .054], [.110, .094, .078, .060]),       # neck
         tube([(.40, 0, .66), (.34, 0, .58), (.27, 0, .50)], [.045, .060, .052], [.045, .060, .060]),                                   # throat into breast
         tube([h(-.125, 0, -.004), h(-.090, 0, .008), h(-.045, 0, .010), h(0, 0, -.004), h(.028, 0, -.014), h(.060, 0, -.020), h(.092, 0, -.024), h(.112, 0, -.022)],
              [.026, .052, .056, .044, .033, .027, .023, .012], [.026, .046, .050, .046, .036, .029, .025, .013]),                       # braincase, step, muzzle
         tube([h(-.065, 0, -.045), h(-.015, 0, -.053), h(.040, 0, -.053), h(.080, 0, -.052), h(.100, 0, -.048)], [.034, .031, .022, .017, .009], [.018, .018, .014, .011, .007]),   # lower jaw
         ball(h(.112, 0, -.013), (.011, .0135, .010)),                                                                                  # nose
         tube([(-.40, 0, .565), (-.52, 0, .49), (-.60, 0, .38), (-.64, 0, .27)], [.032, .026, .024, .010])]
    p += both(ball(h(-.036, .046, -.018), (.046, .024, .030)))                                          # cheek
    p += both(ball(h(.000, .025, .020), (.024, .015, .010)))                                            # brow
    p += both(ball(h(.088, .012, -.032), (.020, .012, .015)))                                           # whisker pad
    p += both(cup(h(-.066, .050, .030), h(-.085, .080, .108), (.80, .60, .05), [.028, .034, .032, .026, .017, .006], [.022, .023, .019, .013, .007, .002], .0095))
    p += both(ball((.215, .062, .52), (.080, .036, .100))) + both(ball((-.33, .056, .51), (.095, .042, .105)))                         # shoulder, haunch
    p += both(tube([(.23, .045, .55), (.245, .067, .49), (.178, .080, .36), (.192, .077, .24), (.205, .075, .125), (.226, .075, .048)],
                   [.032, .035, .027, .018, .016, .017], [.066, .064, .037, .022, .017, .018]))
    p += both(tube([(.215, .075, .034), (.243, .075, .028), (.286, .075, .018)], [.018, .026, .018], [.019, .022, .012]))
    p += both(tube([(-.36, .040, .56), (-.315, .064, .48), (-.243, .086, .36), (-.33, .082, .265), (-.402, .078, .195), (-.393, .078, .12), (-.373, .078, .046)],
                   [.036, .047, .033, .022, .014, .014, .016], [.088, .088, .048, .032, .020, .017, .018]))
    p += both(tube([(-.392, .078, .034), (-.362, .078, .028), (-.314, .078, .018)], [.018, .025, .017], [.019, .021, .012]))
    return p


_lip = lambda u: -.043 - .005 * smooth(.080, .015, u)


def sculpt(P, N):
    u, a, v = local(P)
    x, y, z = P.T
    lip = np.exp(-((v - _lip(u)) / .0017) ** 2) * smooth(.008, .022, u) * (a > .002) * (u < .113)
    nos = np.exp(-(((a - .0068) / .0028) ** 2 + ((v + .013) / .0025) ** 2)) * smooth(.112, .117, u)
    P = P - N * (lip * .0033 + nos * .006)[:, None]
    for x0, mid in ((.272, .075), (-.330, .078)):                                                       # toes
        for dy in (-.0092, 0, .0092):
            d = np.abs(np.abs(y) - mid - dy)
            P -= N * (.0044 * np.exp(-(d / .0021) ** 2) * smooth(x0 - .018, x0 + .006, x) * (x < x0 + .07) * (z < .045))[:, None]
    return P


def paint(P, N):
    x, y, z = P.T
    u, a, v = local(P)
    front = smooth(-.14, -.09, u) * smooth(-.12, -.08, v)
    nose = near(P, tuple(H(.114, 0, -.012)), r=.0140, soft=.06) * (u > .096)
    lip = np.exp(-((v - _lip(u)) / .0022) ** 2) * smooth(.008, .022, u) * front
    pale = np.maximum(smooth(-.030, -.042, v) * front * smooth(-.09, -.02, u), smooth(.49, .43, z) * smooth(-.2, -.7, N[:, 2]) * (z > .38))
    back = smooth(.60, .67, z) * (x < .34) + smooth(-.42, -.52, x) * smooth(-.2, .5, N[:, 2]) * .8
    return dict(back=np.clip(back, 0, 1), pale=pale, black=np.maximum(lip, smooth(.0025, .0013, lid_edge(P, EYES))), nose=nose, tick=np.clip(back, 0, 1) * .8 + .15)


def HAIR(P, N):
    x, y, z = P.T
    u, a, v = local(P)
    A = np.stack([x, np.abs(y), z], 1); hl = lambda *q: tuple(H(*q))
    head = smooth(-.150, -.100, u) * smooth(-.105, -.075, v)
    L = np.full(len(P), .040)
    L = lerp(L, .055, near(A, (.27, 0, .54), (.38, 0, .66), r=.12))                                     # neck
    L = lerp(L, .055, smooth(-.44, -.54, x))                                                            # tail
    L = lerp(L, .016, head); L = lerp(L, .0085, smooth(-.018, .022, u) * head); L = lerp(L, .0055, smooth(.024, .080, u) * head)
    ear = near(A, hl(-.068, .056, .055), hl(-.085, .080, .108), r=.045) * smooth(.050, .068, v)
    L = lerp(L, .010, ear)
    L = lerp(L, .013, smooth(.36, .23, z) * (np.abs(x) < .46)); L = lerp(L, .008, smooth(.06, .025, z))
    L *= 1 - near(P, tuple(H(.114, 0, -.012)), r=.0130, soft=.06) * (u > .096)
    e = lid_edge(P, EYES)
    L = np.minimum(L, .0040 + .45 * np.maximum(e, 0)) * smooth(.0005, .0012, e)
    comb = np.tile([-1.0, 0, -.28], (len(P), 1)); comb[(z < .36) & (np.abs(x) < .46)] = (-.12, 0, -1)
    f = P - H(.13, 0, -.012); f[:, 1] *= 1.6; f /= np.linalg.norm(f, axis=1, keepdims=True)             # on the head: away from the nose
    comb = lerp(comb, f, head[:, None])
    return L, np.where((ear > .5)[:, None], np.stack([-.15 + 0 * y, .2 * np.sign(y), 1 + 0 * y], 1), comb)


def WHISKERS():
    return [("head", H(.095 - .008 * i, .0215, -.026 - .005 * k), H(-.1 - .16 * i, 1, .16 - .16 * k) - H(0, 0, 0), .04 + .01 * i) for k in range(4) for i in range(4)]


def materials(fog=None, tint=None):
    """(skin, fur, eyes)"""
    base = ((.085, .055, .034), (.230, .160, .105))
    lay = [("back", (.030, .020, .014), (.110, .076, .050)), ("pale", (.30, .25, .19), (.55, .48, .39)), ("black", (.003, .0027, .0025), (.014, .011, .009))]
    dim = lambda c: tuple(.55 * v + .22 * sum(c) / 3 for v in c)                                        # skin: a greyer coat
    skin = coat_material((dim(base[0]), dim(base[1])), [(n, dim(a), dim(b)) for n, a, b in lay] + [("nose", (.0045, .004, .004), (.013, .011, .011))],
                         fog, tint, rough=.95, spec=.02, gloss=("nose", .36, .5), scale=6, bump=(600, .25, .0004), rim=(.006, .005, .005))
    return skin, fur_material(base, lay, fog=fog, tint=tint), eyeball_material(((.050, .022, .007), (.24, .12, .035)), size=.82, pupil=.42, white=((.03, .02, .015), (.08, .06, .045)), fog=fog)


def gait(t):
    """turn, move, speed (m/s)"""
    return quadruped(sys.modules[__name__], t, rate=1.5, stride=.44, lift=.065, gait="trot")

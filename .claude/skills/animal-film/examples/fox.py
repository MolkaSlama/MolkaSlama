"""Red fox: worked example of a furred quadruped (sizes in metres, paws on z = 0).
Head measured from life: nose to eye 80 mm, eye to ear 45, ear 95 high, eyeball 17 across."""
import sys
import numpy as np
from creature import *

VOXEL, RELAX = .0021, 10
C0, TILT = np.array([.366, 0, .506]), .20                                   # between the eyes; muzzle points slightly down
_c, _s = np.cos(TILT), np.sin(TILT)


def H(u, y, v):
    """Head coordinates (forward, side, up from the eye line) -> body space."""
    return np.array([C0[0] + _c * u + _s * v, y, C0[2] - _s * u + _c * v])


def local(P):
    q = P - C0
    return _c * q[:, 0] - _s * q[:, 2], np.abs(P[:, 1]), _s * q[:, 0] + _c * q[:, 2]


BONES = pair({
    "body": (None, (0, 0, .385), (-.10, 0, .39), .080),
    "hips": ("body", (-.10, 0, .39), (-.28, 0, .385), .075),
    "chest": ("body", (0, 0, .385), (.19, 0, .365), .085),
    "neck": ("chest", (.20, 0, .405), (.278, 0, .474), .058),
    "head": ("neck", (.292, 0, .496), tuple(H(.06, 0, -.02)), .048),
    "ear.L": ("head", tuple(H(-.050, .034, .036)), tuple(H(-.060, .054, .125)), .024),
    "tail1": ("hips", (-.29, 0, .400), (-.39, 0, .365), .030),
    "tail2": ("tail1", (-.39, 0, .365), (-.49, 0, .310), .030),
    "tail3": ("tail2", (-.49, 0, .310), (-.59, 0, .265), .030),
    "tail4": ("tail3", (-.59, 0, .265), (-.70, 0, .245), .030),
    "upper.L": ("chest", (.185, .045, .340), (.125, .056, .235), .036),
    "fore.L": ("upper.L", (.125, .056, .235), (.150, .052, .085), .018),
    "pastern.L": ("fore.L", (.150, .052, .085), (.172, .052, .026), .014),
    "hand.L": ("pastern.L", (.172, .052, .026), (.205, .052, .012), .016),
    "thigh.L": ("hips", (-.235, .045, .360), (-.165, .062, .235), .045),
    "shin.L": ("thigh.L", (-.165, .062, .235), (-.292, .055, .130), .020),
    "hock.L": ("shin.L", (-.292, .055, .130), (-.268, .055, .026), .013),
    "paw.L": ("hock.L", (-.268, .055, .026), (-.225, .055, .012), .016),
})
_d = H(.74, .64, .10) - H(0, 0, 0)
EYES = dict(bone="head", pos=tuple(H(.001, .0245, .000)), dir=tuple(_d), r=.0088, open=(54, 35), tilt=-22, sink=.95, iris=.84)


def parts():
    h = lambda *q: H(*q)
    p = [tube([(-.318, 0, .366), (-.275, 0, .376), (-.15, 0, .386), (0, 0, .374), (.12, 0, .362), (.205, 0, .372), (.235, 0, .385)],      # trunk
              [.022, .050, .050, .058, .058, .046, .022], [.024, .060, .052, .076, .086, .070, .030]),
         tube([(.13, 0, .385), (.21, 0, .425), (.258, 0, .458), (.302, 0, .492)], [.052, .048, .042, .036], [.072, .062, .052, .041]),   # neck
         ball((.180, 0, .372), (.055, .046, .066)),                                                         # breast
         tube([(.292, 0, .462), (.250, 0, .405), (.205, 0, .345)], [.034, .042, .036], [.030, .042, .040]),                              # throat into breast
         # skull: braincase, the step in front of the eyes, the narrow bridge of the muzzle
         tube([h(-.088, 0, -.002), h(-.062, 0, .006), h(-.030, 0, .007), h(0, 0, -.004), h(.018, 0, -.0125), h(.036, 0, -.0175), h(.056, 0, -.0205), h(.072, 0, -.0215), h(.0815, 0, -.0200)],
              [.018, .035, .038, .0290, .0200, .0148, .0128, .0112, .0065], [.018, .031, .034, .0315, .0235, .0180, .0158, .0140, .0080]),
         tube([h(-.045, 0, -.030), h(-.010, 0, -.036), h(.025, 0, -.0370), h(.055, 0, -.0375), h(.0700, 0, -.0355)], [.022, .0205, .0135, .0100, .0055], [.012, .0120, .0092, .0072, .0050]),   # lower jaw
         ball(h(.0815, 0, -.0125), (.0078, .0088, .0068)),                                                                               # nose leather
         tube([(-.27, 0, .388), (-.39, 0, .360), (-.49, 0, .310), (-.59, 0, .265), (-.70, 0, .245)], [.030, .024, .028, .025, .010])]
    p += both(ball(h(-.024, .031, -.014), (.032, .017, .021)))                                          # cheek bone and jaw muscle
    p += both(ball(h(.001, .0165, .0130), (.017, .0105, .0068)))                                        # brow
    p += both(ball(h(.0660, .0075, -.0245), (.0145, .0076, .0100)))                                     # whisker pads
    p += both(cup(h(-.047, .032, .026), h(-.064, .056, .115), (.80, .60, .05), [.022, .0285, .0275, .0215, .0120, .0035], [.020, .021, .017, .011, .005, .001], .0062, bow=(-.004, .005, 0)))
    p += both(ball((.158, .042, .362), (.055, .024, .070)))                                             # shoulder
    p += both(ball((-.232, .038, .352), (.066, .028, .072)))                                            # haunch
    p += both(tube([(.17, .030, .385), (.180, .046, .335), (.128, .056, .238), (.140, .053, .160), (.150, .052, .085), (.166, .052, .032)],
                   [.022, .024, .018, .0120, .0105, .0115], [.045, .044, .025, .0145, .0112, .0118]))
    p += both(tube([(.158, .052, .022), (.178, .052, .018), (.207, .052, .012)], [.012, .0175, .012], [.013, .0145, .008]))
    p += both(tube([(-.255, .026, .385), (-.222, .044, .330), (-.172, .060, .240), (-.235, .058, .178), (-.290, .055, .130), (-.282, .055, .080), (-.266, .055, .030)],
                   [.024, .032, .023, .0150, .0092, .0092, .0105], [.060, .060, .033, .0220, .0135, .0112, .0118]))
    p += both(tube([(-.280, .055, .022), (-.258, .055, .018), (-.226, .055, .012)], [.012, .0165, .011], [.012, .0140, .008]))
    return p


def _lip(u):
    return -.0300 - .0035 * smooth(.055, .010, u) + .004 * smooth(.066, .080, u)


def sculpt(P, N):
    P = P.copy()
    u, a, v = local(P)
    x, y, z = P.T
    lip = np.exp(-((v - _lip(u)) / .0011) ** 2) * smooth(.004, .014, u) * (a > .0012) * (u < .082)
    slit = np.exp(-(a / .0008) ** 2) * smooth(.080, .084, u) * smooth(-.031, -.028, v) * smooth(-.010, -.013, v)     # groove under the nose
    nos = np.exp(-(((a - .0046) / .0019) ** 2 + ((v + .0125 - .10 * (a - .0046)) / .0017) ** 2)) * smooth(.080, .084, u)
    side = np.exp(-(((a - .0082) / .0020) ** 2 + ((v + .0135) / .0010) ** 2)) * smooth(.077, .081, u)
    P -= N * (lip * .0022 + slit * .0012 + nos * .0042 + side * .0018)[:, None]
    for x0 in (.198, -.236):                                                                                         # toes
        for dy in (-.0062, 0, .0062):
            d = np.abs(np.abs(y) - (.052 if x0 > 0 else .055) - dy)
            P -= N * (.0030 * np.exp(-(d / .0014) ** 2) * smooth(x0 - .012, x0 + .004, x) * (x < x0 + .05) * (z < .03))[:, None]
    return P


def paint(P, N):
    x, y, z = P.T
    u, a, v = local(P)
    A = np.stack([x, np.abs(y), z], 1)
    front = smooth(-.10, -.06, u) * smooth(-.09, -.06, v)
    hl = lambda *q: tuple(H(*q))
    # white: lips, chin, cheeks, throat and belly
    lipw = smooth(-.0215, -.0275, v - .10 * (.07 - u)) * smooth(.000, .020, u)
    white = np.maximum.reduce([lipw * front, near(A, hl(.02, .018, -.034), hl(-.030, .042, -.030), hl(-.055, .044, -.020), r=.016),
                               near(A, (.315, 0, .455), (.275, 0, .41), (.225, 0, .30), r=.046) * smooth(.70, .15, N[:, 2]), near(A, (.10, 0, .28), (-.17, 0, .315), r=.030),
                               smooth(-.625, -.665, x)])
    leg = np.maximum(smooth(.200, .135, z) * (x > .05), smooth(.140, .095, z) * (x < -.05) * (x > -.33)) * smooth(-.25, .25, N[:, 0] * .6 + .35 + 0 * z)
    ear = near(A, hl(-.048, .036, .050), hl(-.060, .056, .128), r=.034) * smooth(.022, .036, v) * smooth(.016, .024, a)
    into = (N @ (np.array([.80, 0, .05]) / .8) + N[:, 1] * np.sign(y) * .60)
    back = ear * smooth(.05, -.25, into)
    tear = near(A, hl(.010, .0195, -.004), hl(.030, .0135, -.013), hl(.044, .0125, -.0185), r=.0042, soft=.9) * .58
    e = lid_edge(P, EYES)
    eye = np.maximum(smooth(.0019, .0010, e), near(A, tuple(np.array(EYES['at']) + H(.0085, -.0052, -.0030) - H(0, 0, 0)), r=.0022, soft=.6) * .9)
    pads = near(P, tuple(H(.0835, 0, -.0120)), r=.0094, soft=.06) * (u > .070)
    mouth = np.exp(-((v - _lip(u)) / .0016) ** 2) * smooth(.004, .014, u) * front
    saddle = smooth(.395, .445, z) * (x < .24) + smooth(-.36, -.44, x) * smooth(-.2, .5, N[:, 2]) * .8 + smooth(-.052, -.030, u) * smooth(.018, .030, v) * smooth(.022, .012, a)
    flank = smooth(.44, .34, z) * (x < .22) * (x > -.33) * (z > .2) * .55
    return dict(flank=flank, saddle=np.clip(saddle, 0, 1) * .8, white=white * (1 - leg) * (1 - ear), inner=ear * (1 - back), black=np.maximum.reduce([leg, back * smooth(.050, .075, v), tear, eye, mouth]), nose=np.maximum(pads, 0),
                tick=np.maximum(smooth(.36, .43, z) * (x < .30), smooth(-.34, -.42, x)) * .9 + .12)


def HAIR(P, N):
    x, y, z = P.T
    u, a, v = local(P)
    A = np.stack([x, np.abs(y), z], 1)
    hl = lambda *q: tuple(H(*q))
    head = smooth(-.105, -.070, u) * smooth(-.075, -.050, v)
    L = np.full(len(P), .043)
    L = lerp(L, .056, near(A, (.20, 0, .38), (.29, 0, .455), r=.085))                    # ruff
    L = lerp(L, .092, smooth(-.30, -.44, x))                                           # brush
    L = lerp(L, .0125, head)
    L = lerp(L, .036, near(A, hl(-.040, .042, -.022), hl(-.072, .036, -.015), r=.028))   # cheek ruff
    L = lerp(L, .0062, smooth(-.012, .016, u) * head); L = lerp(L, .0042, smooth(.016, .055, u) * head)
    ear = near(A, hl(-.048, .036, .050), hl(-.060, .056, .128), r=.034) * smooth(.036, .052, v)
    into = N @ (np.array([.80, 0, .05]) / .8) + N[:, 1] * np.sign(y) * .60
    L = lerp(L, np.where(into > 0, .010 + .012 * smooth(.012, .030, a) * smooth(.09, .05, v), .0060), ear)
    legs = smooth(.25, .15, z) * (np.abs(x) < .33)
    L = lerp(L, .0095, legs); L = lerp(L, .0060, smooth(.040, .018, z))
    L *= 1 - near(P, tuple(H(.0835, 0, -.0120)), r=.0088, soft=.06) * (u > .070)
    e = lid_edge(P, EYES)
    L = np.minimum(L, .0030 + .45 * np.maximum(e, 0)) * smooth(.0004, .0009, e)      # short round the eye
    comb = np.tile([-1.0, 0, -.28], (len(P), 1))
    comb[(z < .25) & (np.abs(x) < .33)] = (-.12, 0, -1)
    f = P - H(.095, 0, -.012); f[:, 1] *= 1.6; f /= np.linalg.norm(f, axis=1, keepdims=True)  # on the head hair flows away from the nose
    comb = lerp(comb, f, head[:, None])
    k = (ear > .5)[:, None]
    up = np.stack([-.15 + 0 * y, np.sign(y) * np.where(into > 0, -.25, .25), 1 + 0 * y], 1)
    return L, np.where(k, up, comb)


def WHISKERS():
    r = np.random.default_rng(5)
    w = []
    for row in range(4):
        for i in range(5):
            w.append(("head", H(.071 - .0055 * i, .0140 + .0004 * i, -.0195 - .0032 * row), H(-.10 - .16 * i + r.normal(0, .05), 1, .16 - .16 * row + r.normal(0, .05)) - H(0, 0, 0), .030 + .008 * i + r.uniform(0, .008)))
    for i in range(3):
        w.append(("head", H(.006 - .004 * i, .017 + .002 * i, .0195), H(.1 - .3 * i, .7, .8) - H(0, 0, 0), .026))
    return w


def materials(fog=None, tint=None):
    """(skin, fur, eyes)"""
    lay = [("saddle", (.105, .024, .006), (.29, .080, .018)), ("flank", (.27, .110, .038), (.46, .235, .100)), ("white", (.46, .42, .36), (.70, .665, .61)), ("inner", (.30, .235, .19), (.62, .54, .46)), ("black", (.0030, .0026, .0024), (.014, .011, .009))]
    base = ((.135, .030, .0045), (.36, .105, .016))
    dim = lambda c: tuple(.55 * v + .22 * sum(c) / 3 for v in c)                            # skin close to the coat, so thin spots do not show
    skin = coat_material((dim(base[0]), dim(base[1])), [(n, dim(a), dim(b)) for n, a, b in lay] + [("nose", (.0045, .004, .004), (.013, .011, .011))], fog, tint, rough=.95, spec=.02, gloss=("nose", .36, .5), scale=9, bump=(900, .25, .0003), rim=(.006, .005, .005))
    fur = fur_material(base, lay, fog=fog, tint=tint)
    return skin, fur, eyeball_material(((.090, .034, .006), (.46, .235, .050)), size=.84, pupil=.36, shape=2.0, white=((.02, .012, .010), (.05, .03, .025)), fog=fog)


FUR = 1200000


def gait(t):
    """turn, move, speed (m/s): an unhurried trot."""
    return quadruped(sys.modules[__name__], t, rate=1.9, stride=.30, lift=.045, gait="trot")

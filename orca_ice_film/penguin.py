"""Emperor penguin, 1.2 m (metres, +X forward, in the swimming pose): body like a torpedo, wings like paddles."""
import numpy as np
from creature import *

VOXEL, RELAX, SET = .0046, 6, "water"
BONES = pair({
    "body": (None, (0, 0, 0), (-.25, 0, 0), .17), "chest": ("body", (.06, 0, 0), (.26, 0, .004), .15),
    "neck": ("chest", (.30, 0, .006), (.40, 0, .012), .080), "head": ("neck", (.43, 0, .014), (.60, 0, .014), .055),
    "arm.L": ("chest", (.200, .112, .004), (.130, .235, -.006), .045), "hand.L": ("arm.L", (.130, .235, -.006), (-.030, .440, -.018), .045),
    "rear": ("body", (-.30, 0, 0), (-.46, 0, 0), .11), "tail": ("rear", (-.50, 0, .004), (-.66, 0, .006), .045),
    "foot.L": ("rear", (-.46, .055, -.040), (-.60, .062, -.050), .030)})
EYES = dict(bone="head", pos=(.513, .040, .030), dir=(.25, .95, .18), r=.0095, open=(52, 44), tilt=0, sink=.95)
_X = np.array([-.58, -.52, -.42, -.28, -.12, .04, .18, .29, .37, .42, .47, .515, .55, .580])
_W = np.array([.016, .042, .084, .130, .156, .152, .128, .093, .067, .058, .0555, .047, .031, .012])
_H = np.array([.012, .032, .080, .127, .152, .148, .126, .093, .068, .059, .0575, .048, .032, .012])
_Z = np.array([.004, .004, .002, 0, 0, 0, .002, .006, .010, .012, .014, .016, .016, .014])
WD, HT, ZC = (PchipInterpolator(_X, y, extrapolate=True) for y in (_W, _H, _Z))


def parts():
    p = [tube(np.stack([_X, 0 * _X, _Z], 1), _W, _H, n=72, rows=150),
         tube([(.545, 0, .017), (.590, 0, .017), (.635, 0, .012), (.672, 0, .001), (.684, 0, -.006)], [.018, .0105, .0078, .0064, .004], [.019, .0115, .0078, .0064, .004])]
    p += both(blade((.215, .095, .006), (-.055, .455, -.020), (.80, .60, 0), [.030, .043, .046, .038, .024, .006], [.040, .046, .042, .036, .026, .006], (.0125, .0066), bow=(.018, .012, .004)))
    p.append(tube([(-.50, 0, .004), (-.58, 0, .005), (-.66, 0, .006), (-.70, 0, .006)], [.040, .046, .036, .012], [.020, .012, .008, .006]))
    p += both(tube([(-.42, .050, -.050), (-.50, .057, -.060), (-.57, .062, -.058), (-.625, .066, -.052)], [.020, .024, .030, .014], [.018, .012, .0095, .007]))
    return p


def sculpt(P, N):
    x, y, z = P.T
    mouth = np.exp(-((z - (.010 - .9 * np.maximum(x - .62, 0) ** 1.3)) / .0016) ** 2) * smooth(.54, .56, x) * smooth(.684, .675, x) * (np.abs(y) > .002)
    return P - N * (mouth * .0022)[:, None]


def _wing(P):
    x, y, z = P.T; a = np.abs(y)
    return smooth(.0, .035, a - np.clip(WD(np.clip(x, -.58, .58)), .01, 1)) * (x > -.2) * (x < .32)


def paint(P, N):
    x, y, z = P.T; a = np.abs(y); xc = np.clip(x, -.58, .58)
    w = _wing(P); feet = smooth(-.43, -.47, x) * smooth(-.034, -.046, z); tail = smooth(-.50, -.54, x) * (1 - feet)
    e = (z - ZC(xc)) / HT(xc)                                                      # -1 belly .. 1 back
    wob = .03 * np.sin(x * 21 + 1)
    line = np.interp(x, [-.5, -.35, -.1, .15, .25, .33], [-.15, .0, .12, .16, .10, .30]) + wob
    back = np.maximum(smooth(line - .05, line + .05, e), tail)
    # the hood: black down to the throat; behind it the gold patch runs round the side of the neck
    hood = smooth(.375, .392, x + .030 * smooth(-.2, .8, e) - .010 * np.cos(e * 3))
    ear = near(np.stack([x, a, z], 1), (.420, .058, .026), (.385, .066, .014), (.340, .074, -.020), r=.030, soft=.95)
    hood = np.clip(hood - ear, 0, 1)
    band = np.exp(-((e - line + .03) / .085) ** 2) * smooth(-.02, .14, x) * smooth(.40, .36, x)
    gold = smooth(.16, .34, x) * (1 - back) * (1 - w)
    bill = smooth(.566, .578, x)
    wb = w * smooth(-.15, .25, N[:, 2] * 1.0 + .0)                                 # upper side of the wing
    q = np.minimum(1, np.abs((x - .215 + .75 * (a - .095)) / .040))
    under = w * (1 - smooth(-.15, .25, N[:, 2])) * smooth(.72, 1.0, q)
    return dict(back=np.clip(back * (1 - w) + wb, 0, 1), gold=gold, ear=ear * (1 - back * 0), black=np.clip(np.maximum.reduce([hood * (1 - w), band * (1 - w), bill, feet, under * .9]), 0, 1),
                stripe=bill * smooth(.0105, .0085, z + .9 * np.maximum(x - .62, 0) ** 1.3) * smooth(.676, .655, x), slick=np.clip(bill + feet, 0, 1))


def _detail(N, pos, col, rough):
    """Short stiff feathers, overlapping like tiles, a little paler at the tip."""
    soft = N.m("SUBTRACT", 1, N.attr("slick"))
    e, c = scales(N, pos, .0062, .9, (.5, 1, 1))
    f = N.noise(N.v("MULTIPLY", pos, (1, 7, 7)), 60, 4, .6); big = N.noise(pos, 7, 5, .6)
    col = N.mix(N.m("MULTIPLY", N.m("MULTIPLY", N.step(.0012, .0, e), soft), .13), col, N.mix(.5, col, (.30, .34, .40)))
    col = N.mix(N.m("MULTIPLY", N.m("MULTIPLY", c, soft), .22), col, N.v("SCALE", col, scale=.55))
    col = N.mix(N.m("MULTIPLY", N.step(.45, .8, big), .20), col, N.v("SCALE", col, scale=.6))
    h = N.m("MULTIPLY", N.m("ADD", N.m("MULTIPLY", N.step(0, .003, e), .00022), N.m("MULTIPLY", f, .0009)), soft)
    return col, h, N.m("ADD", .36, N.m("MULTIPLY", soft, .18))


def materials(fog=None, tint=None):
    skin = coat_material(((.60, .60, .57), (.84, .84, .80)),
                         [("gold", (.72, .62, .36), (.84, .77, .55)), ("back", (.030, .038, .052), (.085, .102, .130)), ("black", (.005, .006, .008), (.014, .016, .020)),
                          ("ear", (.62, .23, .012), (.80, .40, .05)), ("stripe", (.55, .14, .06), (.68, .24, .12))], fog, tint, rough=.5, spec=.30, scale=9, mottle=.3, bump=(600, .2, .0003), rim=(.006, .006, .007), detail=_detail)
    return skin, None, eyeball_material(((.006, .004, .003), (.035, .020, .012)), size=.9, pupil=.5, white=((.02, .02, .02), (.05, .05, .05)), fog=fog)


def gait(t, rate=1.25, amp=.62):
    """turn, move, speed: wings beat both ways, like flying; rate 0 glides."""
    w = 2 * np.pi * rate * t; g = 1.0 if rate else 0.0
    turn = {}
    for side, s in ((".L", 1), (".R", -1)):
        turn["arm" + side] = rot(s * (g * amp * np.sin(w) - .10), -.38 * g * np.cos(w), s * (.10 if g else .55))
        turn["hand" + side] = rot(s * g * .24 * np.sin(w - .7), -.16 * g * np.cos(w - .5), 0)
        turn["foot" + side] = rot(0, .05 * np.sin(w * .5 + s), 0)
    turn["body"] = (0, .035 * g * np.cos(w), 0); turn["neck"] = (0, -.05 * g * np.cos(w) - .02, 0); turn["tail"] = (0, .08 * np.sin(w * .5), 0)
    return turn, {"body": (0, 0, -.018 * g * np.sin(w))}, 2.6


def stand(t, seed=0.0):
    """Upright on the ice: put the body on end (forward = up) and bend the head forward."""
    n = .10 * np.sin(t * .8 + seed); turn = {"neck": (0, .62 + n, 0), "head": (0, .72 - n * .5, .5 * np.sin(t * .37 + seed * 3)), "tail": (0, -.35, 0), "rear": (0, .0, 0)}
    for side, s in ((".L", 1), (".R", -1)):
        turn["arm" + side] = rot(s * -.25, 0, s * .78); turn["hand" + side] = rot(s * -.05, 0, s * .16); turn["foot" + side] = rot(0, 1.25, 0)
    return turn, {}, 0

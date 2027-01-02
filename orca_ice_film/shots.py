"""The four shots. Every builder returns update(frame) and render settings."""
import numpy as np
from common import *
import ocean as oc
from ocean import (SUN, Gobo, Waves, Snow, Blobs, water_groups, under_world,
                   surface_from_below, sun_light, bubble_material, world)
from orca import Orca, orca_material
import creatures as cr
import spray
from scipy.interpolate import PchipInterpolator

ICE = dict(down=(.002, .014, .036), mid=(.006, .070, .135), up=(.030, .175, .270), glow=(.22, .34, .36))
LOW_SUN = np.array([.42, .46, .78]); LOW_SUN /= np.linalg.norm(LOW_SUN)          # the sun as the water bends it
import ice, penguin, seal, humpback                                       # noqa: E402
from creature import Creature                                             # noqa: E402
from scipy.interpolate import CubicSpline                                 # noqa: E402

MEM_GB = 2.9                                                              # one render process


def rel_dir(yaw, pitch):
    """Direction from yaw (0 = +Y, positive = right) and pitch, radians."""
    return np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])


def swim_bob(t, rate=.55, a=.09):
    """The head of a swimming orca nods against its tail beat."""
    w = 2 * np.pi * rate * t
    return a * np.sin(w), .022 * np.cos(w), .018 * np.sin(w * .5 + 1)


# ================================================================== 1  THE EYE
def eye(n):
    """An orca materialises out of the haze, comes alongside and looks at us;
    we drift into its eye."""
    sun = np.array([-.42, .34, .84]); sun /= np.linalg.norm(sun)
    Y0 = -13.0                                                            # just before the place where the next shot starts
    fog, tint, sea, gobo = open_water(ICE, .046, sun_e=34, seed=3, fill=1.5, sun=sun)
    ice.ceiling(fog, tint, (-34, 2), .11)
    skin = orca_material(fog, tint)
    snow = Snow(fog, n=7000, box=7.0, seed=4)
    L = 6.6
    a = Orca("hero", skin, L, False, .6, .42, .040, eye=True, fog=fog)
    V = 1.5
    T = n / FPS
    light_animals([a.o], 7.0, sun)

    def om(f):
        t = f / FPS
        return body_matrix((0, Y0 + V * t, -4.4 + .10 * np.sin(t * 1.1)), (0, 1, .02 * np.cos(t * 1.1)), .05 * np.sin(t * .9))
    bake(a.o, om, n)
    e0 = np.array([(.4 - .108) * L, a.eye_y, -.0035 * L])        # left eye in body space
    head = lambda t: a.nod(t)

    def cam(f):
        t = max(f, 0) / FPS; k = np.clip(t / T, 0, 1)
        E = head(t) + 0
        # offsets from the eye: forward, sideways, up
        s = smooth(0, .66, k)
        fw_ = lerp(6.4, .16, s ** .80); sd = lerp(2.5, .92, s) ; up = lerp(-.55, .02, s)
        z = smooth(.60, 1.0, k) ** 1.6
        d = np.array([fw_, sd, up]) * (1 - z) + np.array([.0, .012, .0]) * z
        hand = np.array([np.sin(t * 1.7), np.sin(t * 1.3 + 1), np.sin(t * 2.1 + 2)]) * .015 * (1 - z)
        pos = E + d + hand
        tgt = E + np.array([-.55, -.10, .04]) * (1 - smooth(.25, .70, k))
        M = np.array(om(f))
        pw, tw = M[:3, :3] @ pos + M[:3, 3], M[:3, :3] @ tgt + M[:3, 3]
        return look_matrix(pw, tw - pw, roll=.05 * np.sin(t * .8) * (1 - z))
    c = camera(cam, n, 24)
    c.data.dof.use_dof = True
    c.data.dof.aperture_fstop = 1.6

    def update(f):
        t = f / FPS
        cp = np.array(c.matrix_world.translation)
        sea.pose(t, *cp[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        a.lids(1 - .98 * float(np.exp(-((f - 62) / 2.4) ** 2)))        # one slow blink
        look = .22 * float(smooth(40, 52, f))
        for b, s_ in zip(a.balls, (1, -1)):
            b.rotation_euler = (0, 0, (np.pi if s_ < 0 else 0) - s_ * (.30 - look - .08 * float(smooth(66, 72, f))))
        set_value("pupil", .30 + .22 * float(smooth(74, 100, f)))
        set_value("coat", .55 * (1 - float(smooth(88, 101, f))))
        a.pose(t, stiff=1)
        snow.pose(t, cp)
        M = np.array(om(f)); E = M[:3, :3] @ head(t) + M[:3, 3]
        dst = float(max(.02, np.linalg.norm(E - cp)))
        c.data.dof.focus_distance = dst
        c.data.dof.aperture_fstop = 2.0 + 9.0 * float(smooth(1.0, .1, dst))        # stop down as we close in
    return update, dict(samples=20, rays=dict(gain=.30, k=.05), sun=sun)


def light_animals(objs, e, sun=SUN, color=(.50, .84, 1.0), side=.38):
    """Soft daylight for the animals only: ice scatters light round every corner, more than a few bounces can show."""
    co = bpy.data.collections.new("animals")
    for o in objs:
        for q in (o, *o.children_recursive):
            co.objects.link(q)
    for k, d, a in ((1.0, (sun[0] * .3, sun[1] * .3, 1), .7), (side, (-.8, -.5, .1), 1.2), (side, (.8, -.5, .1), 1.2)):
        l = sun_light(e * k, color, a, d); l.data.use_shadow = False; l.light_linking.receiver_collection = co


# ------------------------------------------------------------------ helper: common open-water set
def open_water(pal, k, sun_e=11, skyl=1.0, amp=.26, seed=1, fill=1.0, tile=2.2, soft=1.0, bump=.55, sun=SUN, **world_kw):
    fog, tint, wcol = water_groups(pal, k, sun)
    under_world(wcol, sun=sun, **world_kw)
    set_value("skyl", skyl)
    sun_light(sun_e, sun=sun)
    # light scattered by the water itself: from all around, strongest from above
    for e, d in ((.9, (0, 0, 1)), (.45, (-1, -.3, .25)), (.45, (1, -.3, .25)), (.35, (0, .2, -1))):
        sun_light(e * fill, (.62, .92, 1), 1.4, d)
    sea = Waves(surface_from_below(fog, bump), amp=amp, seed=seed)
    return fog, tint, sea, Gobo(tile=tile, contrast=soft)


def swimmer(name, spec, fog, tint, path, n, rate=None, roll=lambda t: 0.0, lod=0, scale=1.0, phase=0.0):
    """Bake a creature along path(t); .go(t) moves its fins."""
    skin, _, eye_ = spec.materials(fog, tint)
    c = Creature(name, spec, skin, eye_mat=eye_, lod=lod, scale=scale)
    bake(c.o, lambda f: body_matrix(path(f / FPS), np.array(path(f / FPS + .06)) - np.array(path(f / FPS - .06)), roll(f / FPS)), n)
    c.go = lambda t: c.pose(*(spec.gait(t + phase, rate) if rate else spec.gait(t + phase))[:2])
    return c


def apart(ways, fixed, T, gap=1.12):
    """Nudge the ways of a group so that nobody swims through anybody: fixed = [(way, distance to keep)]."""
    from scipy.ndimage import gaussian_filter1d
    t = np.arange(-1, T + 2, .08); Q = np.array([[w(u) for u in t] for w in ways]); F = [(np.array([w(u) for u in t]), g) for w, g in fixed]; D = np.zeros_like(Q); g_ = np.random.default_rng(1).normal(size=(len(ways), 1, 3)) * .02
    for _ in range(400):
        X = Q + D + g_; push = np.zeros_like(Q)
        for i in range(len(X)):
            for j in range(len(X)):
                if i != j:
                    v = X[i] - X[j]; d = np.linalg.norm(v, axis=1, keepdims=True); push[i] += v / d * np.clip(gap * 1.06 - d, 0, None) * .5
            for W, g in F:
                v = X[i] - W; d = np.linalg.norm(v, axis=1, keepdims=True); push[i] += v / d * np.clip(g * 1.06 - d, 0, None)
        if not push.any():
            break
        D += gaussian_filter1d(push * [1, 1, .7], 4, axis=1) * 1.2
    f = [CubicSpline(t, q) for q in Q + D]; return [lambda u, s=s: s(u) for s in f]


def curious(c, k):
    """A seal that turns its head to look at him, k(t) = how much."""
    def go(t):
        tr, mv, _ = seal.gait(t, .5); tr["neck"] = (0, -.04, tr["neck"][2] - .46 * k(t)); tr["head"] = (0, tr["head"][1], tr["head"][2] - .62 * k(t)); c.pose(tr, mv)
    return go


class Trail:
    """Strings of fine bubbles shed by fast swimmers: each is born on the way and then stays behind and rises."""

    def __init__(self, name, fog, paths, t0, t1, each=900, life=2.6, seed=1):
        r = np.random.default_rng(seed); M = len(paths) * each; self.life = life
        self.te = np.concatenate([np.sort(r.uniform(a, b, each)) for a, b in zip(t0, t1)])
        self.p = np.concatenate([np.array([p(t) for t in self.te[i * each:(i + 1) * each]]) for i, p in enumerate(paths)])
        self.e = r.normal(size=(M, 3)); self.r = .0022 + .0125 * r.power(.30, M); self.ph = r.uniform(0, 6.28, M)
        self.b = Blobs(name, M, bubble_material(fog), 1)

    def pose(self, t, cam):
        a = t - self.te; on = (a > 0) & (a < self.life) & (self.p[:, 2] < -.35); a = np.clip(a, 0, self.life)
        p = self.p + self.e * (.05 + .10 * a ** .6)[:, None]; p[:, 2] += (.10 + 16 * self.r) * a; p[:, 0] += .02 * np.sin(self.ph + 9 * a)
        s = self.r * on * (1 - (a / self.life) ** 3) * smooth(.15, .6, np.linalg.norm(p - cam, axis=1)) * (p[:, 2] < -1.0 + 2 * (ice.light(p[:, 0], p[:, 1]) > .5))
        self.b.pose(p, s)


def through(points):
    """A smooth way through (time, x, y, z) points."""
    q = np.array(points, float); f = CubicSpline(q[:, 0], q[:, 1:], bc_type="natural"); v0, v1 = f(q[0, 0], 1), f(q[-1, 0], 1)
    return lambda t: f(t) if q[0, 0] <= t <= q[-1, 0] else (f(q[0, 0]) + v0 * (t - q[0, 0]) if t < q[0, 0] else f(q[-1, 0]) + v1 * (t - q[-1, 0]))


def family(fog, tint, n, members):
    """His family: members = [(name, length, male, tail beats per second, way)]."""
    skin = orca_material(fog, tint); out = []
    for i, (name, L, male, rate, way) in enumerate(members):
        a = Orca(name, skin, L, male, 1.3 * i + .6, rate, .055 if L > 4 else .064, 1 if male else 0, fog=fog)
        bake(a.o, lambda f, w=way, i=i: body_matrix(w(f / FPS), np.array(w(f / FPS + .1)) - np.array(w(f / FPS - .1)), .10 * np.sin(.8 * f / FPS + 2 * i)), n)
        a.go = a.pose; out.append(a)
    light_animals([a.o for a in out], 9.0, LOW_SUN)
    return out


def along(way, L, keep):
    """A long body as a row of points that others stay away from."""
    def at(t, s):
        d = np.array(way(t + .1)) - np.array(way(t - .1)); return np.array(way(t)) + s * L * d / (np.linalg.norm(d) + 1e-9)
    return [(lambda t, s=s: at(t, s), keep) for s in (-.50, -.32, -.14, .04, .22, .38)]


# ================================================================== 2  UNDER THE ICE
def swim(n):
    """One unbroken take, one place: a seal at his side below the ice, penguins diving in through a crack,
    along the drowned wall of an iceberg, over a humpback whale, and up to the one big opening."""
    fog, tint, sea, gobo = open_water(ICE, .036, sun_e=36, fill=1.0, sun=LOW_SUN)
    ice.ceiling(fog, tint, (-4, 50)); ice.berg(fog, tint)
    snow = Snow(fog, n=4500)
    T = n / FPS
    tq = np.linspace(-1, T + 2, 1200)
    sp_ = PchipInterpolator([-1, 4.5, 6.5, 9, 12, 13.2, 14.5, T + 2], [2.5, 2.5, 2.5, 2.8, 2.7, 2.2, 2.2, 2.4])(tq)
    yq = np.concatenate([[0], np.cumsum((sp_[1:] + sp_[:-1]) / 2 * np.diff(tq))]); yq += ice.HOLE[1] - 2.2 - np.interp(T, tq, yq)        # he arrives exactly in the opening
    Y = lambda t: np.interp(t, tq, yq)
    zq = PchipInterpolator([-1, 0, 4.0, 6.6, 9.4, 11.2, 12.6, 13.7, 14.8, T, T + 2], [-4.6, -4.6, -4.9, -5.6, -6.6, -6.9, -6.7, -6.0, -4.3, -.35, 6])
    xq = PchipInterpolator([-1, 0, 3, 5.5, 8.5, 11, 13, T, T + 2], [.9, .9, .5, .2, -.9, -.5, .1, ice.HOLE[0], ice.HOLE[0]])
    tilt = PchipInterpolator([-1, 0, 2.2, 3.6, 5.0, 6.2, 7.4, 9.2, 10.6, 11.8, 12.9, 14.4, T + 1], [.06, .06, .10, .30, .46, .34, .08, -.02, -.34, -.60, -.44, .72, .98])
    turn = PchipInterpolator([-1, 0, 1.4, 2.6, 4.0, 5.6, 7.2, 8.8, 10.2, 11.6, 12.8, 14.2, T + 1], [-.58, -.60, -.70, -.62, .0, .02, -.36, -.46, -.06, .14, .0, .02, 0])
    lean = PchipInterpolator([-1, 0, 3.2, 5.0, 6.8, 8.6, 10.2, 11.8, 13.2, 15.0, T + 1], [-.05, -.05, -.10, .05, -.10, -.14, .06, .10, -.06, 0, 0])
    path = lambda t: np.array([float(xq(t)), Y(t), float(zq(t))])

    def cam(f):
        t = f / FPS
        b, p, r = swim_bob(t, .5, .07)
        h = path(t + .15) - path(t - .15); hd = np.arctan2(h[0], h[1]); up = smooth(13.8, T, t)
        return look_matrix(path(t) + [0, 0, b * (1 - up)], rel_dir(.75 * hd + float(turn(t)), float(tilt(t)) + p), r + float(lean(t)) + .02 * up * np.sin(t * 9))
    c = camera(cam, n, 19)
    # ---- company
    P0 = path(0); r = np.random.default_rng(12)
    x0, y0 = P0[0] - .9, P0[1]
    se = through([(-1, x0 - 4.6, y0 + 3.6, -4.5), (0, x0 - 3.1, y0 + 4.4, -4.35), (1, x0 - 1.9, y0 + 5.4, -4.3), (2, x0 - 1.1, y0 + 6.9, -4.4), (3, x0 - 1.3, y0 + 8.8, -4.7), (4, x0 - 2.3, y0 + 10.3, -5.2), (5, x0 - 4.0, y0 + 11.4, -6.0), (7, x0 - 7.0, y0 + 12.2, -7.6)])      # across his bow, then away under the ice
    pal = [swimmer("seal", seal, fog, tint, se, n, rate=.50, roll=lambda t: .12 * np.sin(.9 * t))]
    pal[0].go = curious(pal[0], lambda t: float(smooth(4.2, 3.0, t)))
    ways, t0, t1 = [], [], []
    for i in range(6):                                                      # the first ones shoot past him
        s = 2.35 + .27 * i; x = (-1.9, 1.6, -.5, 2.9, .6, -2.9)[i]; tp = s + 1.55; q = path(tp); o = ((-1.7, -.2), (1.5, .5), (-.55, 1.35), (2.5, -.7), (.9, -1.5), (-2.8, .9))[i]
        ways.append(through([(s - .25, x - .1, 14.9, .55), (s, x, 14.1, -.3), (s + .55, lerp(x, q[0] + o[0], .35), 12.6, -2.6), (s + 1.1, lerp(x, q[0] + o[0], .8), lerp(12.6, q[1], .62), q[2] + o[1] + .5),
                             (tp, q[0] + o[0], q[1], q[2] + o[1]), (tp + .8, q[0] + o[0] * 1.5, q[1] - 2.9, q[2] + o[1] + .2), (tp + 2, q[0] + o[0] * 2.2, q[1] - 7, q[2] + o[1] + .8)])); t0.append(s - .05); t1.append(s + 3.6)
    for i in range(7):                                                      # the others lead the way along the iceberg and out
        s = 3.3 + .33 * i; x = -2.7 + .98 * (i * 3 % 7); a = i * 2.4; pts = [(s - .25, x, 13.6, .55), (s, x, 14.1, -.3), (s + .6, x - .2, 15.6, -2.5)]
        for t in np.arange(s + 1.9, 12.6, 1.15):
            ah = lerp(5.0, 5.6, smooth(5, 9, t)) + 1.5 * np.sin(1.1 * t + a); R_ = .9 + .8 * np.sin(.7 * t + 2 * a)
            pts.append((t, path(t)[0] + .5 + R_ * 1.5 * np.cos(a + .55 * t) + .8 * (t < 10), path(t)[1] + ah, max(-9.5, path(t)[2] + .6 + R_ * np.sin(a + .55 * t) + .5 * smooth(9, 12, t))))
        e = 13.25 + .26 * i; ang = a; pts += [(e, ice.HOLE[0] + 2.6 * np.cos(ang), ice.HOLE[1] - .6 + 2.0 * np.sin(ang), -3.9), (e + .8, ice.HOLE[0] + 2.0 * np.cos(ang + .8), ice.HOLE[1] + .4 + 1.8 * np.sin(ang + .8), -1.5), (e + 1.25, ice.HOLE[0] + 1.9 * np.cos(ang + 1), ice.HOLE[1] + .6 + 1.7 * np.sin(ang + 1), .9)]
        ways.append(through(pts)); t0.append(s - .05); t1.append(min(e + 1.2, T))
    # his family comes up from behind on the right, swims beside him over the whale and glides on below the ice
    by = lambda pts, end: through([(t, *(path(t) + o)) for t, *o in pts] + [(t, *(path(12.4) + o)) for t, *o in end])
    kin = [("mother", 6.3, False, .55, by([(7.6, 7.4, -3.5, .2), (9.0, 5.9, 2.4, -.5), (10.4, 5.0, 6.0, -2.1), (11.5, 4.9, 8.6, -3.5), (12.4, 5.3, 10.9, -3.5)], [(14.0, 6.6, 15.8, -2.9), (16.5, 9.2, 23.0, -2.4)])),
           ("calf", 3.0, False, .85, by([(8.0, 5.2, -3.2, -.3), (9.3, 3.9, 1.9, -1.0), (10.5, 3.2, 4.7, -2.7), (11.5, 3.1, 6.7, -4.1), (12.4, 3.5, 9.0, -4.2)], [(14.0, 4.5, 14.0, -3.8), (16.5, 6.4, 21.5, -3.4)])),
           ("bull", 7.6, True, .48, by([(8.0, 12.5, -1.0, .6), (9.5, 10.4, 5.2, .2), (11.0, 9.2, 10.2, -2.2), (12.4, 9.2, 14.4, -3.6)], [(14.0, 10.2, 19.0, -3.4), (16.5, 12.4, 26.0, -2.6)]))]
    ways = apart(ways, [(se, 1.75)] + [q for k in kin for q in along(k[4], k[1], 1.0 + .13 * k[1])], T)
    for i, w in enumerate(ways):
        pal.append(swimmer(f"penguin{i}", penguin, fog, tint, w, n, rate=1.3 + .12 * np.sin(i * 3), roll=lambda t, i=i: .30 * np.sin(1.3 * t + i * 2), phase=i * .37, scale=.96 + .03 * (i % 3), lod=0 if i < 6 else 1))
    bub = [Trail("trailA", fog, ways[:6], t0[:6], t1[:6], 1500, 2.4, 3), Trail("trailB", fog, ways[6:], t0[6:], t1[6:], 1700, 1.8, 4)]
    W0 = path(11.9) + [2.2, 8.6, -7.4]; wh = lambda t: W0 + np.array([-1.25, .95, .13]) * (t - 11.9)
    pal.append(swimmer("whale", humpback, fog, tint, wh, n, roll=lambda t: .10, phase=2.0))
    light_animals([a.o for a in pal[:-1]], 4.0, LOW_SUN); light_animals([pal[-1].o], 15.0, LOW_SUN, side=.14)
    pal += family(fog, tint, n, kin)
    # ---- bubbles hanging in the column
    B = 2600
    bb = Blobs("bub", B, bubble_material(fog), 2)
    p0 = np.stack([ice.HOLE[0] + r.normal(0, 2.2, B), ice.HOLE[1] + .4 + r.normal(0, 2.2, B), r.uniform(-9, 0, B)], 1)
    rad = .002 + .013 * r.power(.28, B)

    def update(f):
        t = f / FPS
        cp = np.array(c.matrix_world.translation)
        sea.pose(t, *cp[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        set_value("skyl", 1 - .55 * float(smooth(3.0, 4.6, t) * smooth(7.6, 6.4, t)) - .60 * float(smooth(12.8, 14.6, t)))
        for a in pal:
            a.go(t)
        for q in bub:
            q.pose(t, cp)
        p = p0.copy()
        p[:, 2] = -9 + (p[:, 2] + 9 + 1.2 * t) % 9
        p[:, :2] += .05 * np.sin(p0[:, :2] * 7 + t * 5)
        bb.pose(p, rad * (p[:, 2] < -.35) * smooth(.4, 1.1, np.linalg.norm(p - cp, axis=1)) * float(smooth(12.5, 14, t)))
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.55, k=.036), sun=LOW_SUN)


# ================================================================== 3  THE BREACH
AIR_SUN = np.array([.16, .968, .19]); AIR_SUN = AIR_SUN / np.linalg.norm(AIR_SUN)


def sky_color(N, d):
    """Golden-hour sky."""
    x, y, z = N.xyz(d)
    dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(AIR_SUN)), 0)
    c = N.mix(N.step(-.02, .16, z), (1.20, .66, .34), (.66, .56, .50))
    c = N.mix(N.step(.08, .60, z), c, (.070, .22, .50))
    c = N.mix(N.m("MULTIPLY", N.step(.45, -.4, y), .85), c, (.11, .20, .36))
    zz = N.m("ADD", N.m("MAXIMUM", z, 0.0), .13)
    p = N.n("ShaderNodeCombineXYZ", {0: N.m("DIVIDE", x, zz), 1: N.m("DIVIDE", y, zz), 2: 0.0})
    p2 = N.v("MULTIPLY", p, (.55, 1.25, 1))
    cl = N.noise(p2, .62, 9, .60)
    cm = N.m("MULTIPLY", N.step(.47, .70, cl), N.step(.015, .10, z))
    lit = N.mix(N.m("POWER", dt, 5), (.34, .25, .33), (2.1, 1.30, .74))
    lit = N.mix(N.step(.60, .80, cl), lit, (.24, .20, .29))
    c = N.mix(N.m("MULTIPLY", cm, .85), c, lit)
    g = N.m("ADD", N.m("MULTIPLY", N.m("POWER", dt, 14), .55), N.m("MULTIPLY", N.m("POWER", dt, 220), 2.4))
    return N.v("ADD", c, N.v("SCALE", (1.0, .55, .22), scale=g))


def breach(n):
    def wd(N, d):
        c = sky_color(N, d)
        dt = N.v("DOT_PRODUCT", d, tuple(AIR_SUN))
        disc = N.m("MULTIPLY", N.step(.99965, .99982, dt), 55)
        cam_or_gl = N.m("SUBTRACT", 1, N.n("ShaderNodeLightPath", out="Is Diffuse Ray"))
        return N.v("ADD", c, N.v("SCALE", (1.0, .74, .42), scale=N.m("MULTIPLY", disc, cam_or_gl)))
    world(wd)
    sun_light(6.0, (1.0, .70, .46), .012, AIR_SUN)
    sun_light(1.5, (.62, .80, 1.0), 1.6, np.array([-.45, -.75, .48]))        # broad cool skylight from behind us

    def haze(N, sh, k=.00020):
        ln = N.n("ShaderNodeLightPath", out="Ray Length")
        f = N.m("SUBTRACT", 1, N.m("EXPONENT", N.m("MULTIPLY", ln, -k)))
        d = N.v("SCALE", N.n("ShaderNodeNewGeometry", out="Incoming"), scale=-1)
        x, y, z = N.xyz(d)
        flat = N.n("ShaderNodeCombineXYZ", {0: x, 1: y, 2: .03})
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", flat, tuple(AIR_SUN)), 0)
        hc = N.mix(N.m("POWER", dt, 6), (.40, .42, .54), (1.10, .66, .46))
        return N.n("ShaderNodeMixShader", {0: f, 1: sh, 2: N.emit(hc)})
    # ---- sea from above
    m, N = material("sea_above")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    ln = N.n("ShaderNodeLightPath", out="Ray Length")
    tm = N.value("time")
    pw = N.v("MULTIPLY", pos, (1.0, 1.9, 1.0))                  # ripples lie across the wind
    det = N.m("ADD", N.noise(pos, 2.4, 6, .66, w=tm), N.m("ADD", N.m("MULTIPLY", N.noise(pw, .75, 6, .62, w=tm), 2.6), N.m("MULTIPLY", N.noise(pw, .16, 5, .62, w=N.m("MULTIPLY", tm, .6)), 7.0)))
    bm = N.bump(det, .5, N.m("DIVIDE", .20, N.m("ADD", 1, N.m("MULTIPLY", ln, .0035))))
    foam = N.attr("foam")
    fn_ = N.noise(pos, 1.9, 8, .72, w=N.m("MULTIPLY", tm, .5))
    fm = N.step(.0, .22, N.m("SUBTRACT", N.m("ADD", foam, N.m("MULTIPLY", N.m("SUBTRACT", fn_, .5), 1.5)), .52))
    w = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.003, .030, .045, 1), "Roughness": N.m("ADD", .045, N.m("MULTIPLY", N.m("DIVIDE", ln, 900, clamp=True), .16)),
                                         "IOR": 1.333, "Normal": bm})
    crest = N.step(.15, .95, N.m("ADD", N.xyz(pos)[2], N.m("MULTIPLY", foam, .3)))
    w = N.n("ShaderNodeAddShader", {0: w, 1: N.emit((.006, .11, .17), N.m("ADD", .75, N.m("MULTIPLY", crest, .5)))})
    fo = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.62, .67, .70, 1), "Roughness": .8, "Normal": N.bump(fn_, .8, .2)})
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: fm, 1: w, 2: fo})))
    sea = Waves(m, amp=.085, seed=7, far=9000, lmin=.5, lmax=34, segs=720, rings=360, dirn=-1.2, near=.25)
    sea.o.visible_diffuse = True
    # ---- the ice, the icebergs, the mountains of the white continent
    OFF = np.array([ice.HOLE[0], ice.HOLE[1] - 3.4, 0])                     # where he comes up, on the map of the ice
    white = [ice.above(haze), ice.table_berg(haze, -52, 150, 70, 120, 27, 21, .25), ice.table_berg(haze, 330, 900, 420, 260, 42, 22, -.3), ice.table_berg(haze, -620, 1500, 700, 300, 50, 23, .2),
             ice.peak_berg(haze, 62, 190, 46, 34, 24, ((-.15, 0, .42, .72), (.22, .1, .30, 1.0), (.05, -.25, .5, .35))), ice.peak_berg(haze, -160, 620, 90, 58, 26, ((.0, 0, .35, 1.0), (.35, .1, .30, .6), (-.35, -.1, .4, .5)))]
    rock, N = material("range"); p = N.n("ShaderNodeNewGeometry", out="Position"); nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]; q = N.noise(p, .006, 8, .68)
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": N.mix(N.step(.40, .58, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", q, .5), .7))), (.045, .050, .065), (.78, .82, .88)), "Roughness": .9, "Normal": N.bump(q, .9, 40)}), .000055))
    for cx, cy, R, H, sd, pk in ((-4200, 9000, 3600, 1500, 27, ((-.3, 0, .5, .8), (.1, .1, .45, 1.0), (.45, 0, .4, .6), (-.6, .1, .35, .5))), (3600, 10500, 3900, 1300, 28, ((-.45, 0, .4, .6), (-.05, 0, .5, 1.0), (.4, .1, .45, .75))), (-200, 13500, 4200, 1250, 29, ((-.4, 0, .45, .8), (.1, 0, .5, 1.0), (.5, 0, .4, .7)))):
        white.append(ice.peak_berg(haze, cx, cy, R, H, sd, pk, mat=rock, rough=.55))
    for o in white:
        o.location = -Vector(OFF)
    # ---- emperor penguins: some stand and watch, two shoot out of the water and land on their bellies
    nofog = lambda N, sh: haze(N, sh); pskin, _, peye = penguin.materials(nofog, lambda N, col: col); birds = []
    r_ = np.random.default_rng(4)
    for i, (x, y, a) in enumerate(((3.9, 8.6, .5), (4.7, 9.3, -.3), (4.4, 10.4, .9), (5.9, 9.9, -.8), (6.4, 11.6, .2), (3.2, 10.6, -.4), (-4.6, 10.4, .4), (-5.5, 11.4, -.6), (8.2, 13.5, .4), (7.4, 14.8, -.5), (1.5, 15.5, .2), (2.3, 16.3, -.7), (-9, 19, .3), (-8, 20, -.2), (11, 21, .5), (12.2, 21.6, -.5), (13, 24, .1))):
        g = Creature(f"emperor{i}", penguin, pskin, eye_mat=peye, lod=0 if i < 5 else 1, scale=.98 + .03 * r_.uniform(-1, 1))
        fc = np.array([-x * .6 + 1.5 * np.sin(a), -y * .6 + 2 * np.cos(a * 2), 0]); fc /= np.linalg.norm(fc)                                       # most of them look at him
        for _ in range(60):                                                 # never on the water: step back until there is ice under both feet
            q = np.linspace(0, 6.28, 9); w_ = ice.top(x + OFF[0] + .45 * np.cos(q), y + OFF[1] + .45 * np.sin(q))
            if w_.min() > .18:
                break
            x, y = x - .10 * np.sign(x - 2), y + .18
        z = float(ice.top(x + OFF[0], y + OFF[1])) + .60 * g.o.scale[0]; rl = .03 * np.sin(i * 2.3)
        g.o.matrix_world = body_matrix((x, y, z), (rl, 0, 1), up=-fc); birds.append((g, i))
    sl = []
    for i, (p0, p1, ts) in enumerate((((-.1, 6.4), (.9, 10.5), 1.05), ((-2.4, 5.6), (-3.7, 9.6), 1.75))):
        g = Creature(f"jumper{i}", penguin, pskin, eye_mat=peye)
        p0, p1 = np.array(p0, float), np.array(p1, float); zl = float(ice.top(*(p1 + OFF[:2]))) + .16; d_ = (p1 - p0) / np.linalg.norm(p1 - p0); tf = .70

        def jp(t, p0=p0, p1=p1, ts=ts, zl=zl, d_=d_):
            u = (t - ts) / tf
            if u < 0:
                return np.array([*(p0 + (p1 - p0) * u), -.3 + 4.2 * u * tf])
            if u < 1:
                return np.array([*(p0 + (p1 - p0) * u), lerp(-.3, zl, u) + 4.9 * tf * tf * u * (1 - u) * 1.15])
            s = 1.35 * (1 - np.exp(-(t - ts - tf) * 2.6)); q = p1 + d_ * s * 1.6
            return np.array([*q, float(ice.top(*(q + OFF[:2]))) + .16])

        def jm(f, jp=jp, d_=d_, ts=ts):
            t = f / FPS; v = jp(t + .03) - jp(t - .03); k = smooth(ts + tf - .03, ts + tf + .10, t); v = v / (np.linalg.norm(v) + 1e-9); v = v * (1 - k) + np.array([*d_, 0]) * k
            return body_matrix(jp(t), v, .12 * np.sin(t * 6) * (1 - k))
        bake(g.o, jm, n); sl.append((g, ts))

    # ---- the leap, through the eyes of the only orca here: up, a held breath, and back
    T = n / FPS
    G = spray.G

    def eye_at(t):
        k = np.asarray(t, float) / T
        return np.stack([-.5 * k, 1.75 * np.asarray(t, float), .42 + .5 * G * T * T * k * (1 - k)], -1)

    def cam(f):
        t = f / FPS; k = np.clip(t / T, 0, 1)
        pit = lerp(.40, .02, smooth(0, .42, k)) - .17 * smooth(.30, .55, k) - .55 * smooth(.66, 1.03, k)
        yaw = lerp(-.36, .36, smooth(.06, .80, k)) - .22 * smooth(.74, 1.0, k)              # he looks around, left to right
        roll = -.065 * np.sin(np.pi * k) + .012 * np.sin(t * 5.5) * (1 - k)
        return look_matrix(eye_at(t), rel_dir(yaw, pit), roll)
    c = camera(cam, n, 21)
    # ---- the water he takes along (simulated here, drawn in post)
    r = np.random.default_rng(8)
    gr = []

    def ev(t):
        return (eye_at(t + .01) - eye_at(t - .01)) / .02
    # a) the surface tearing open around his head
    J = 420; ph = r.uniform(0, 6.28, J); t = r.uniform(-.25, .30, J)
    o_ = np.stack([1.0 * np.cos(ph), .6 + 1.5 * np.sin(ph) * r.uniform(.6, 1.6, J), .1 + 0 * ph], 1)
    gr.append(spray.jets(r, J, 90, o_, np.stack([1.5 * np.cos(ph), 2.3 + 1.6 * np.sin(ph), r.uniform(2.0, 7.2, J)], 1), t, .09, .5, .22))
    # b) strings of drops flung ahead of him, falling freely beside him in the sun
    J = 210; t = r.beta(1.0, 3.2, J) * 1.3
    d_ = np.stack([r.normal(0, 1.25, J), r.uniform(1.6, 5.0, J), r.normal(-.5, .75, J)], 1)
    g_ = spray.jets(r, J, 26, eye_at(t) + d_, ev(t) * r.uniform(.80, 1.02, (J, 1)) + r.normal(0, .28, (J, 3)), t, .05, .25, .08)
    g_[3][:] *= .42; g_[5][:] *= .7
    gr.append(g_)
    # c) the sea coming back
    J = 900; ph = r.uniform(0, 6.28, J); L0 = eye_at(T)
    q = r.uniform(.05, 1.5, J)
    o_ = np.stack([L0[0] + q * np.cos(ph), L0[1] + .9 + q * np.sin(ph), 0 * ph], 1)
    gr.append(spray.jets(r, J, 260, o_, np.stack([2.6 * q * np.cos(ph), 1.6 + 2.2 * q * np.sin(ph), r.gamma(3.0, 1.7, J)], 1), T - .13 + .04 * q + r.exponential(.05, J), .16, .7, .5))
    spray.save(gr)
    # ---- white petrels, wheeling over the water
    m, N = material("gull")
    tone = N.attr("tone")
    col = N.mix(N.step(.45, .55, tone), (.80, .80, .80), (.70, .72, .75))
    col = N.mix(N.step(1.4, 1.6, tone), col, (.50, .52, .55)); col = N.mix(N.step(2.4, 2.6, tone), col, (.03, .03, .035))
    pr = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .7})
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: .30, 1: pr, 2: N.n("ShaderNodeBsdfTranslucent", {"Color": N.mix(.35, col, (.9, .8, .7))})})))
    # position when he is at the top of the leap, heading, speed, wing phase
    top = eye_at(T / 2)
    bird = [((-1.6, 8.5, 1.05), 1.15, 2.6, .2), ((2.6, 11.5, 1.9), 1.30, 2.4, 2.1), ((-5.6, 14, 2.6), .95, 2.5, 4.0), ((5.8, 17, .9), 1.5, 2.3, 1.1),
            ((-12, 25, 4.4), 1.0, 2.6, 3.2), ((9, 28, 5.6), -1.2, 2.4, 5.0), ((-3, 34, 3.2), 1.3, 2.7, .9), ((15, 38, 3.0), -1.0, 2.4, 2.7),
            ((-19, 44, 7.5), 1.2, 2.6, 4.6), ((3, 55, 8.0), -1.3, 2.5, 1.7), ((24, 60, 6.0), -.9, 2.6, 3.7), ((-30, 70, 9.0), 1.1, 2.7, .4)]
    NG, NS, NC = len(bird), 27, 8
    sp_ = np.linspace(-1, 1, NS); as_ = np.abs(sp_)
    chord = np.interp(as_, [0, .10, .30, .45, .70, .90, 1], [.23, .22, .20, .20, .145, .075, .012])
    lead = np.interp(as_, [0, .10, .42, .70, 1], [.05, .07, .15, .07, -.20])
    cq = np.array([0, .12, .45, 1, 1, .45, .12, 0]); ct = np.array([0, 1, .75, .02, -.02, -.25, -.3, 0]) * .016
    BU = np.array([-.50, -.42, -.30, -.16, 0, .12, .20, .26, .305, .335, .40]); BR = np.array([.004, .016, .040, .066, .078, .066, .050, .046, .036, .014, .003])
    BZ = np.array([.02, .015, .005, 0, 0, .008, .022, .032, .030, .022, .012])
    an_ = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    body = np.stack([np.repeat(BR[:, None], 10, 1) * np.cos(an_) * np.where(BU < -.35, 2.6, 1)[:, None], np.repeat(BU[:, None], 10, 1), BZ[:, None] + BR[:, None] * np.sin(an_) * np.where(BU < -.35, .5, 1)[:, None]], -1).reshape(-1, 3)
    nv = NS * NC + len(body)
    F1, F2 = grid_faces(NS, NC, True), grid_faces(len(BU), 10, True) + NS * NC
    gulls = mesh_obj("gulls", np.zeros((NG * nv, 3)), np.concatenate([np.concatenate([F1, F2]) + i * nv for i in range(NG)]), m)
    gulls.data.shade_smooth()
    tn = np.concatenate([np.where(np.repeat(as_, NC) > .86, 2, 1.0) * 1.0, np.where(np.repeat(BU, 10) > .33, 3, 0.0)])
    set_attr(gulls, "tone", np.tile(tn, NG))

    def gpose(t):
        V = []
        for (p, hd, v, fz) in bird:
            beat = .25 + .75 * smooth(-.3, .5, np.sin(t * 1.1 + fz * 1.7))               # beats, then glides
            w = t * 7.2 + fz
            a1, a2 = .14 + .36 * beat * np.sin(w), -.22 + .36 * beat * np.sin(w - .9)    # shoulder and wrist
            s1, s2 = np.minimum(as_, .42), np.maximum(as_ - .42, 0)
            xw = np.sign(sp_) * (s1 * np.cos(a1) + s2 * np.cos(a1 + a2)); zw = s1 * np.sin(a1) + s2 * np.sin(a1 + a2)
            wing = np.stack([np.repeat(xw[:, None], NC, 1), lead[:, None] - chord[:, None] * cq + 0, zw[:, None] + ct * (chord[:, None] / .2) + .02], -1).reshape(-1, 3)
            q_ = np.concatenate([wing, body]) * [.68, .72, .72]
            bank = .22 * np.sin(t * .9 + fz)
            Rb = np.array([[np.cos(bank), 0, np.sin(bank)], [0, 1, 0], [-np.sin(bank), 0, np.cos(bank)]])
            Rz = np.array([[np.cos(hd), np.sin(hd), 0], [-np.sin(hd), np.cos(hd), 0], [0, 0, 1]])
            V.append(q_ @ Rb.T @ Rz.T + top + np.array(p) + np.array([np.sin(hd), np.cos(hd), 0]) * v * (t - T / 2) + [0, 0, .10 * np.sin(t * 1.3 + fz) - .03 * beat * np.sin(w)])
        set_verts(gulls, np.concatenate(V))

    def update(f):
        t = f / FPS
        X, Y = c.matrix_world.translation[:2]
        L = eye_at(T)
        z = sea.pose(t * .6, X, Y)
        x, y = sea.xy
        fo = .9 * np.exp(-(np.hypot(x, y - .8) / (1.6 + .7 * t)) ** 2) * np.exp(-.25 * t)
        fo += .10 * smooth(.45, .85, z)
        set_attr(sea.o, "foam", fo)
        set_value("time", t * .5)
        for g, i in birds:
            g.pose(*penguin.stand(t, i * 1.7)[:2])
        for g, ts in sl:
            k = float(smooth(ts + .30, ts + .62, t)); tr, mv, _ = penguin.gait(t, 0); tr["neck"] = (0, .25 * k, 0); g.pose(tr, mv)
        gpose(t)
    return update, dict(samples=24, rays=None, sun=AIR_SUN, spray=True)


# ================================================================== 4  BACK UNDER, HIS FAMILY IS WAITING
def plunge(n):
    """Bubbles, and as they clear the penguins are there, then his family: they swim on together towards the next light."""
    fog, tint, sea, gobo = open_water(ICE, .036, sun_e=36, amp=.20, seed=2, fill=1.05, sun=LOW_SUN)
    x0, y0 = ice.HOLE + [0, 1.6]
    ice.ceiling(fog, tint, (38, 70), .10); ice.berg(fog, tint)
    zz = lambda t: -1.0 - 3.9 * (1 - np.exp(-t * 1.4))
    path = lambda t: np.array([x0 + .55 * t + .22 * t * t, y0 + 2.2 * t, zz(t)])

    def cam(f):
        t = f / FPS
        b, p, r_ = swim_bob(t, .45, .05)
        return look_matrix(path(t) + [0, 0, b], rel_dir(lerp(.04, .70, smooth(.4, 2.4, t)), lerp(-.42, .14, smooth(0, 1.7, t)) + .10 * smooth(2.4, 4.0, t) + p), .30 * np.exp(-t * 1.7) + r_)
    c = camera(cam, n, 19)
    ways = []
    for i, (dx, dy, dz) in enumerate(((1.5, 3.2, -.5), (2.6, 4.3, .5), (.2, 4.9, .9), (3.6, 5.6, -.2), (1.4, 6.4, -1.1), (-.7, 7.4, .5), (2.9, 7.6, 1.0))):
        ways.append(lambda t, i=i, dx=dx, dy=dy, dz=dz: path(max(t, .0)) * [1, 1, 0] + [0, 0, -4.9 + .0 * t] + np.array([dx + .30 * np.sin(.9 * t + i), dy + .45 * np.sin(.7 * t + 2 * i) + .12 * t, dz * (1 + .2 * np.sin(t + i)) + .05 * t]) + (np.array([0, 2.3, 0]) * min(t, 0)))
    # his family has waited for him: they come in from the right and swim on with him
    by = lambda pts: through([(t, *(path(t) * [1, 1, 0] + [0, 0, -4.9] + o)) for t, *o in pts])
    kin = [("mother", 6.3, False, .55, by([(-.5, 11.5, 2.2, -1.6), (1, 9.0, 3.4, -1.2), (2.5, 7.3, 4.6, -.7), (4, 6.4, 5.8, -.4), (5.5, 6.0, 7.0, -.3)])),
           ("calf", 3.0, False, .85, by([(-.5, 8.5, 4.2, -1.0), (1, 6.8, 5.9, -.8), (2.5, 5.4, 7.5, -.4), (4, 4.5, 8.6, -.2), (5.5, 4.2, 9.4, -.1)])),
           ("bull", 7.6, True, .48, by([(-.5, 16.5, 8.5, .1), (1, 14.2, 10.4, .1), (2.5, 12.3, 12.4, .2), (4, 11.0, 14.4, .3), (5.5, 10.2, 16.2, .3)]))]
    ways = apart(ways, [q for k in kin for q in along(k[4], k[1], 1.0 + .13 * k[1])], n / FPS)
    pal = [swimmer(f"penguin{i}", penguin, fog, tint, w, n, rate=1.25 + .1 * np.sin(i * 3), roll=lambda t, i=i: .22 * np.sin(1.2 * t + i * 2), phase=i * .41, lod=0 if i < 4 else 1) for i, w in enumerate(ways)]
    pal.append(swimmer("seal", seal, fog, tint, through([(-1, x0 - 4.4, y0 + 4.6, -5.7), (0, x0 - 2.5, y0 + 5.6, -5.8), (1, x0 - .6, y0 + 7.0, -5.9), (2, x0 + 1.4, y0 + 8.8, -5.9), (3, x0 + 3.2, y0 + 11.0, -5.9), (4, x0 + 5.2, y0 + 13.3, -5.9), (6, x0 + 9.4, y0 + 18.0, -6.0)]), n, rate=.5, roll=lambda t: .12 * np.sin(.9 * t)))
    pal[-1].go = curious(pal[-1], lambda t: float(smooth(3.0, 1.8, t)))
    light_animals([a.o for a in pal], 4.5, LOW_SUN)
    pal += family(fog, tint, n, kin)
    trail = Trail("trail", fog, ways, [-1.0] * len(ways), [n / FPS] * len(ways), 1300, 1.5, 7)
    r = np.random.default_rng(9)
    M, K = 15000, 1500                                     # the K largest are finely tessellated
    bm = bubble_material(fog)
    bub, bub2 = Blobs("bub", K, bm, 3), Blobs("bub2", M - K, bm, 2)
    e = r.normal(size=(M, 3)) * [1.8, 1.5, 1.0]
    q0 = np.array([x0, y0 + 2.4, -1.6]) + e
    v0 = e * r.uniform(.4, 1.4, (M, 1)) + np.array([.3, 2.3, -1.4])
    rad = np.sort(.0018 + .017 * r.power(.17, M))[::-1]
    snow = Snow(fog, n=4000)

    def update(f):
        t = f / FPS + .12
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        for a in pal:
            a.go(t)
        cp = np.array(c.matrix_world.translation)
        trail.pose(t, cp)
        p = q0 + v0 * (1 - np.exp(-1.9 * t)) / 1.9
        p[:, 2] += (.5 + 14 * rad) * t * (1 + .3 * t)
        p[:, :2] += .07 * np.sin((q0[:, :2] - [0, y0]) * 9 + t * 6) * min(t, 1)
        s = rad * (p[:, 2] < -.25 - 1.0 * (ice.light(p[:, 0], p[:, 1]) < .5)) * smooth(.28, .7, np.linalg.norm(p - cp, axis=1))
        bub.pose(p[:K], s[:K]); bub2.pose(p[K:], s[K:])
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.60, k=.036, color=(.80, .97, 1.0)), sun=LOW_SUN)


BUILD = dict(eye=eye, swim=swim, breach=breach, plunge=plunge)

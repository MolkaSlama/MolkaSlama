"""The seven shots. Every builder returns update(frame) and render settings."""
import numpy as np
from common import *
import ocean as oc
from ocean import (SUN, Gobo, Waves, Snow, Blobs, water_groups, under_world,
                   surface_from_below, sun_light, bubble_material, world)
from orca import Orca, orca_material
import creatures as cr
import spray
from scipy.interpolate import PchipInterpolator

BLUE = dict(down=(.0020, .013, .026), mid=(.012, .075, .115), up=(.050, .20, .26), glow=(.26, .38, .37))
NORTH = dict(down=(.0025, .016, .024), mid=(.014, .080, .098), up=(.060, .21, .23), glow=(.26, .36, .33))
GREEN = dict(down=(.004, .018, .018), mid=(.020, .105, .105), up=(.075, .26, .22), glow=(.46, .54, .36))
RISE = dict(down=(.0015, .010, .024), mid=(.006, .055, .105), up=(.014, .110, .180), glow=(.20, .32, .32))
POLAR = dict(down=(.0012, .009, .017), mid=(.007, .047, .070), up=(.030, .125, .160), glow=(.13, .24, .25))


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
    fog, tint, sea, gobo = open_water(NORTH, .085, sun_e=13, seed=3, fill=1.5, sun=sun)
    skin = orca_material(fog, tint)
    snow = Snow(fog, n=7000, box=7.0, seed=4)
    L = 6.6
    a = Orca("hero", skin, L, False, .6, .42, .040, eye=True, fog=fog)
    V = 1.5
    T = n / FPS

    def om(f):
        t = f / FPS
        return body_matrix((0, V * t, -4.4 + .10 * np.sin(t * 1.1)), (0, 1, .02 * np.cos(t * 1.1)), .05 * np.sin(t * .9))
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


# ================================================================== 2  THE POD
def pod(n):
    fog, tint, sea, gobo = open_water(BLUE, .058, sun_e=13)
    skin = orca_material(fog, tint)
    snow = Snow(fog)
    V = 2.6

    def cam(f):
        t = f / FPS
        b, p, r = swim_bob(t)
        # orca eyes look sideways: start on mother and calf (left), sweep across
        # the sun to meet the bull (right), then settle ahead
        yaw = lerp(-1.02, .80, smooth(1.5, 3.7, t)) - .55 * smooth(4.0, 5.9, t)
        pit = .02 + .17 * np.sin(np.pi * smooth(1.5, 3.9, t)) + .05 * smooth(4.2, 5.7, t)
        return look_matrix((0, V * t, -5.6 + b), rel_dir(yaw, pit + p), r + .10 * np.sin(np.pi * smooth(1.6, 3.8, t)))
    c = camera(cam, n, 20)
    pal = []

    def add(name, L, male, phase, path, rate=.5, amp=.055, roll=lambda t: 0.0, lod=0):
        a = Orca(name, skin, L, male, phase, rate, amp, lod, fog=fog)

        def fn(f):
            t = f / FPS
            p = np.array(path(t)); d = np.array(path(t + .06)) - np.array(path(t - .06))
            return body_matrix(p, d, roll(t))
        bake(a.o, fn, n)
        pal.append(a)
    add("mother", 6.4, False, 1.7, lambda t: (-6.6 + .10 * t, V * t + 4.3 + .30 * t, -5.2 + .25 * np.sin(t * .7 + 1)), .55)
    # the calf peels away from her and rolls to look at us
    add("calf", 2.9, False, .5, lambda t: (-4.3 + .9 * smooth(.3, 2.4, t) + .15 * np.sin(t * 1.3), V * t + 2.0 + .55 * t, -6.5 + .55 * smooth(.2, 2.4, t) + .12 * np.sin(t * 1.9)),
        .85, .065, lambda t: .75 * np.sin(np.clip((t - .5) / 2.6, 0, 1) * np.pi))
    # the bull surges past on the right, close enough to touch
    add("bull", 7.8, True, 0, lambda t: (4.6 + .06 * t, V * t - 5.2 + 2.15 * t, -5.5 + .22 * np.sin(t * .9)), .48)
    add("far1", 6.4, False, 3.1, lambda t: (-10.0 + .2 * t, V * t + 22.0, -4.8 + .3 * np.sin(t * .6)), .5, lod=1)
    add("far2", 6.6, False, 4.4, lambda t: (7.5 - .1 * t, V * t + 17, -3.9 + .3 * np.sin(t * .8 + 2)), .5, lod=1)
    add("far3", 6.2, False, 5.4, lambda t: (1.0 + .2 * t, V * t + 21, -6.4 + .3 * np.sin(t * .7 + 1)), .5, lod=1)

    def update(f):
        t = f / FPS
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        for a in pal:
            a.pose(t)
        snow.pose(t, np.array(c.matrix_world.translation))
    return update, dict(samples=20, rays=dict(gain=.36, k=.034))


# ================================================================== 3  THE HUNT THROUGH THE KELP
def kelp(n):
    fog, tint, sea, gobo = open_water(GREEN, .043, sun_e=7, seed=4)
    skin = orca_material(fog, tint)
    snow = Snow(fog, n=6000, seed=8)
    r = np.random.default_rng(12)
    V = 4.6
    # floor
    g = np.linspace(-1, 1, 260)
    N0 = cr.fbm(512, 2.6, 5)
    gx, gy = np.meshgrid(g * 60, g * 60 + 30, indexing="ij")
    nz = cr.map_coordinates(N0, [(gx * 3) % 512, (gy * 3) % 512], order=1, mode="wrap")
    zf = -15.2 + 1.0 * nz + .020 * gx ** 2 * (np.abs(gx) < 30) + 18 * (np.abs(gx) >= 30)
    rock = cr.rock_material(fog, tint)
    mesh_obj("floor", np.stack([gx, gy, zf], -1).reshape(-1, 3), grid_faces(260, 260), rock)
    pl = [(x, y, -15 + .02 * x * x, R, zs) for x, y, R, zs in
          [(-7, 14, 4.2, 1.1), (8.5, 20, 5.0, 1.3), (-12, 30, 6.5, 1.4), (6, 36, 4.0, .9), (15, 34, 7, 1.6), (-4, 44, 5, 1.0)]]
    cr.rocks("rocks", pl, rock, 3)
    # kelp: leave a winding lane for the swimmer
    lane = lambda y: 1.6 * np.sin(y * .16)
    roots = []
    while len(roots) < 66:
        x, y = r.normal(0, 7.5), r.uniform(1, 42)
        if abs(x - lane(y)) < 1.7 or any((x - a) ** 2 + (y - b) ** 2 < 1.6 for a, b, _ in roots):
            continue
        roots.append((x, y, -15.0 + .02 * x * x))
    kp = cr.Kelp(roots, r.uniform(-1.8, -.4, len(roots)), cr.kelp_material(fog, tint), 2)

    def path(t):
        y = V * t + .35 * t * t
        return np.array([lane(y) * .95, y, -8.6 + .9 * np.sin(t * .9 + .3)])

    def cam(f):
        t = f / FPS
        b, p, r_ = swim_bob(t, .8, .05)
        d = path(t + .45) - path(t)
        bank = -.32 * np.cos((V * t + 1) * .16 + .6) * smooth(0, .4, t + .3)
        return look_matrix(path(t) + [0, 0, b], d + np.array([0, 0, .10 + p * d[1]]), bank + r_)
    c = camera(cam, n, 18)
    # herring ball that splits open around us
    M = 1300
    sch = cr.School(M, cr.fish_material(fog, tint), .46, 4)
    e = r.normal(size=(M, 3)); e /= np.linalg.norm(e, axis=1, keepdims=True)
    e *= (r.uniform(.12, 1, M) ** .45)[:, None]
    jit = r.uniform(0, 6.28, (M, 3))

    def fishpos(t):
        w = .75 * t * (1.15 - .4 * np.linalg.norm(e[:, :2], axis=1))
        cs, sn = np.cos(w), np.sin(w)
        x, y, z = e.T
        P = np.stack([(x * cs - y * sn) * 2.9, (x * sn + y * cs) * 4.4, z * 2.2], 1)
        P += .16 * np.sin(jit + t * np.array([2.1, 1.7, 2.6]))
        P += np.array([lane(9.0 + 1.5 * t) * .95, 9.0 + 1.5 * t, -8.3])
        cp = path(t) + (path(t + .1) - path(t)) * 4          # flee from a point ahead of us
        d = P - cp
        d[:, 1] *= .62
        q = np.linalg.norm(d, axis=1, keepdims=True)
        push = np.sqrt(q ** 2 + 2.5 ** 2 * np.exp(-(q / 4.5) ** 2)) / (q + 1e-6)
        d *= push
        d[:, 1] /= .62
        out = cp + d
        out[:, 1] += 0
        return out
    # a sister cuts across the lane, chasing
    s = Orca("sister", skin, 6.0, False, 0, .95, .056)

    def sp(t):
        return np.array([4.6 - 2.1 * t + .10 * t * t, 6.6 + 5.5 * t, -9.2 + 1.0 * np.sin(t * .9) + .1 * t])
    bake(s.o, lambda f: body_matrix(sp(f / FPS), sp(f / FPS + .05) - sp(f / FPS - .05), -.55 + .16 * f / FPS), n)

    def update(f):
        t = f / FPS
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        kp.pose(t * 1.3 + 3)
        s.pose(t, yaw=.10)
        P = fishpos(t)
        sch.pose(t, P, (fishpos(t + .04) - P) / .04 + np.array([0, .8, 0]))
        snow.pose(t, np.array(c.matrix_world.translation))
    return update, dict(samples=20, rays=dict(gain=.42, k=.050))


# ================================================================== 4  UNDER THE ICE
def ice(n):
    """The pod crosses beneath the pack ice; sunlight falls through the leads."""
    sun = np.array([.30, .52, .80]); sun /= np.linalg.norm(sun)
    fog, tint, wcol = water_groups(POLAR, .040, sun)
    under_world(wcol, sky=(.55, .85, .95), sun_gain=40, sun=sun)
    sun_light(26, sun=sun)
    for e, d in ((.55, (0, 0, 1)), (.18, (-1, -.4, .1)), (.18, (1, -.4, .1)), (.10, (0, 0, -1))):
        sun_light(e, (.50, .90, 1), 1.4, d)
    gobo = Gobo(z=-.05, tile=2.4, ice=True)
    sea = Waves(surface_from_below(fog, .35), amp=.03, seed=5, lmax=6)
    sheet = cr.ice_sheet(fog)
    skin = orca_material(fog, tint)
    snow = Snow(fog, n=6000, box=8.0, seed=6, s=.35)
    V = 2.3

    def path(t):
        return np.array([.5 * np.sin(t * .5), V * t, -7.6 + .30 * np.sin(t * .7)])

    def cam(f):
        t = f / FPS
        b, p, r_ = swim_bob(t, .45, .06)
        return look_matrix(path(t) + [0, 0, b], rel_dir(-.30 + .52 * smooth(.4, 4.4, t), .20 + p + .06 * np.sin(t * .6)), r_ + .07 * np.sin(t * .6))
    c = camera(cam, n, 19)
    pods = []
    for i, (L, male, x0, y0, z0, vy, vx) in enumerate([(7.6, True, 3.6, 7.2, -5.8, 2.75, -.10), (6.2, False, -4.4, 7.6, -5.4, 2.45, .16),
                                                         (3.0, False, -3.0, 6.6, -6.7, 2.55, .12), (6.4, False, -.6, 16.5, -4.6, 2.2, .1),
                                                         (6.0, False, 6.8, 20.0, -6.2, 2.2, -.1)]):
        a = Orca(f"p{i}", skin, L, male, i * 1.4, .45 if L > 4 else .75, lod=int(y0 > 12), fog=fog)
        p0, v = np.array([x0, y0, z0]), np.array([vx, vy, .03])
        bake(a.o, lambda f, p0=p0, v=v, i=i: body_matrix(p0 + v * f / FPS + [0, 0, .25 * np.sin(f / FPS * .8 + i)], v + [0, 0, .2 * np.cos(f / FPS * .8 + i)], .10 * np.sin(f / FPS * .7 + i * 2)), n)
        pods.append(a)

    def update(f):
        t = f / FPS
        cp = np.array(c.matrix_world.translation)
        sea.pose(t, *cp[:2])
        gobo.pose(f)
        set_value("time", t * .6)
        for a in pods:
            a.pose(t)
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.55, k=.045, field="ice"), sun=sun)


# ================================================================== 5  THE RISE
def rise(n):
    fog, tint, sea, gobo = open_water(RISE, .050, sun_e=9, skyl=.55, amp=.40, seed=2)

    def path(t):
        k = t / (n / FPS)
        z = -17.5 + 17.2 * k ** 1.45
        return np.array([.9 * np.sin(k * 1.6), 11.0 * k, z])

    def cam(f):
        t = max(f / FPS, 0.0)
        k = t / (n / FPS)
        pit = lerp(.72, .98, smooth(0, 1, k))
        return look_matrix(path(t), rel_dir(.34 - .20 * k, pit), .55 * (1 - k) ** 1.5 + .04 * np.sin(t * 9))
    c = camera(cam, n, 18)

    def ap(t):                                             # the plume of our own last breath
        k = t / (n / FPS)
        return np.array([1.6 + .8 * k, 4.6 + 6.6 * k, -11.0 + 11.0 * k ** 1.1])
    r = np.random.default_rng(4)
    M = 5200
    bub = Blobs("bub", M, bubble_material(fog), 2)
    p0 = np.stack([r.normal(0, 2.6, M), r.uniform(0, 13, M), r.uniform(-17, 0, M)], 1)
    tr = r.uniform(-.8, 1.8, M // 2)
    off = r.normal(0, .85, (M // 2, 3))
    rad = .003 + .022 * r.power(.30, M)

    # a school of herring crosses the light and opens to let him through
    M2 = 1100
    sch = cr.School(M2, cr.fish_material(fog, tint), .34, 6)
    e = r.normal(size=(M2, 3)); e /= np.linalg.norm(e, axis=1, keepdims=True)
    e *= (r.uniform(.05, 1, M2) ** .5)[:, None]
    ph = r.uniform(0, 6.28, (M2, 3))

    def fishpos(t):
        P = e * [4.6, 3.4, 1.0] + [-2.6 + 1.9 * t, 8.4, -4.4] + .14 * np.sin(ph + t * np.array([2.1, 1.7, 2.6]))
        P[:, 2] += .5 * np.sin(P[:, 0] * .8 + t)
        a_ = path(t); d_ = path(t + .05) - a_; d_ /= np.linalg.norm(d_)
        q_ = P - a_; al = q_ @ d_; q_ = q_ - al[:, None] * d_                 # flee sideways from his line
        m_ = np.linalg.norm(q_, axis=1, keepdims=True) + 1e-6
        near = np.exp(-(np.maximum(al - .5, 0) / 4.0) ** 2)[:, None]
        return P + q_ / m_ * near * 2.1 * np.exp(-(m_ / 1.8) ** 2)

    def update(f):
        t = f / FPS
        P = fishpos(t); sch.pose(t, P, fishpos(t + .04) - fishpos(t - .04) + [.02, 0, 0])
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        p = p0.copy()
        p[:, 2] = -17 + (p[:, 2] + 17 + 1.6 * t) % 17
        age = t - tr
        q = np.array([ap(max(x, 0)) for x in tr]) + off * (1 + .5 * np.clip(age, 0, 3))[:, None] + np.stack([0 * age, 0 * age, 1.1 * np.clip(age, 0, 3)], 1) - np.array([.2, 1.6, 1.8])
        p[: M // 2] = q
        rr = rad.copy()
        rr[: M // 2] *= (age > 0)
        p[:, :2] += .05 * np.sin(p0[:, :2] * 7 + t * 5)
        rr *= (p[:, 2] < -.35)
        cp = np.array(c.matrix_world.translation)
        rr *= smooth(.4, 1.1, np.linalg.norm(p - cp, axis=1))
        bub.pose(p, rr)
    return update, dict(samples=20, rays=dict(gain=.34, k=.034))


# ================================================================== 6  THE BREACH
AIR_SUN = np.array([.10, .985, .135]); AIR_SUN = AIR_SUN / np.linalg.norm(AIR_SUN)


def sky_color(N, d):
    """Golden-hour sky."""
    x, y, z = N.xyz(d)
    dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(AIR_SUN)), 0)
    c = N.mix(N.step(-.02, .16, z), (1.15, .46, .16), (.62, .40, .36))
    c = N.mix(N.step(.08, .60, z), c, (.075, .16, .36))
    c = N.mix(N.m("MULTIPLY", N.step(.45, -.4, y), .85), c, (.115, .15, .24))
    zz = N.m("ADD", N.m("MAXIMUM", z, 0.0), .13)
    p = N.n("ShaderNodeCombineXYZ", {0: N.m("DIVIDE", x, zz), 1: N.m("DIVIDE", y, zz), 2: 0.0})
    p2 = N.v("MULTIPLY", p, (.55, 1.25, 1))
    cl = N.noise(p2, .62, 9, .60)
    cm = N.m("MULTIPLY", N.step(.47, .70, cl), N.step(.015, .10, z))
    lit = N.mix(N.m("POWER", dt, 5), (.34, .25, .33), (2.2, 1.05, .46))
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
    sun_light(5.0, (1.0, .60, .30), .012, AIR_SUN)
    sun_light(.55, (.74, .82, 1.0), 1.6, np.array([-.45, -.75, .48]))        # broad cool skylight from behind us

    def haze(N, sh, k=.00020):
        ln = N.n("ShaderNodeLightPath", out="Ray Length")
        f = N.m("SUBTRACT", 1, N.m("EXPONENT", N.m("MULTIPLY", ln, -k)))
        d = N.v("SCALE", N.n("ShaderNodeNewGeometry", out="Incoming"), scale=-1)
        x, y, z = N.xyz(d)
        flat = N.n("ShaderNodeCombineXYZ", {0: x, 1: y, 2: .03})
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", flat, tuple(AIR_SUN)), 0)
        hc = N.mix(N.m("POWER", dt, 6), (.36, .27, .33), (1.25, .60, .26))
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
    w = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.004, .030, .040, 1), "Roughness": N.m("ADD", .045, N.m("MULTIPLY", N.m("DIVIDE", ln, 900, clamp=True), .16)),
                                         "IOR": 1.333, "Normal": bm})
    crest = N.step(.15, .95, N.m("ADD", N.xyz(pos)[2], N.m("MULTIPLY", foam, .3)))
    w = N.n("ShaderNodeAddShader", {0: w, 1: N.emit((.02, .16, .15), N.m("MULTIPLY", crest, .30))})
    fo = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.62, .67, .70, 1), "Roughness": .8, "Normal": N.bump(fn_, .8, .2)})
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: fm, 1: w, 2: fo})))
    sea = Waves(m, amp=.30, seed=7, far=9000, lmin=.5, lmax=34, segs=720, rings=360, dirn=-1.2, near=.25)
    sea.o.visible_diffuse = True
    # ---- mountains
    g1, g2 = np.linspace(-1, 1, 1100), np.linspace(0, 1, 240)
    A, B = cr.fbm(1024, 3.3, 14), cr.fbm(1024, 3.0, 15)
    gx, gy = np.meshgrid(g1 * 13500, 2600 + g2 * 5200, indexing="ij")
    big = cr.map_coordinates(A, [(gx * .10) % 1024, (gy * .10) % 1024], order=3, mode="wrap")
    rid = 1 - np.abs(cr.map_coordinates(cr.gaussian_filter(B, 2.2, mode="wrap"), [(gx * .085 + 77) % 1024, (gy * .085) % 1024], order=3, mode="wrap"))
    gap = 1 - .93 * np.exp(-((gx - 420) / 1150) ** 2)
    hz = (250 + 200 * big + 230 * rid) * smooth(0, .30, g2)[None] * (1 - .55 * g2[None]) * gap - 25
    hz += 60 * np.abs(big * rid) * smooth(.05, .3, g2)[None] * gap
    m, N = material("mountain")
    p = N.n("ShaderNodeNewGeometry", out="Position")
    nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
    nn_ = N.noise(p, .006, 9, .65)
    sn = N.m("MULTIPLY", N.step(.42, .62, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", nn_, .5), .5))), N.step(120, 300, N.m("ADD", N.xyz(p)[2], N.m("MULTIPLY", N.m("SUBTRACT", nn_, .5), 260))))
    col = N.mix(sn, N.mix(nn_, (.018, .022, .026), (.075, .070, .070)), (.50, .52, .58))
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .9, "Normal": N.bump(nn_, .9, 45)}), .00030))
    mo = mesh_obj("mountains", np.stack([gx, gy, hz], -1).reshape(-1, 3), grid_faces(1100, 240), m)
    # ---- nearer, wooded headlands left and right give the fjord its depth
    hx, hy = np.meshgrid(np.linspace(-1, 1, 900) * 4600, 1150 + np.linspace(0, 1, 90) * 1300, indexing="ij")
    C, D = cr.fbm(1024, 3.1, 21), cr.fbm(1024, 2.4, 22)
    low = cr.map_coordinates(C, [(hx * .12 + 300) % 1024, (hy * .12) % 1024], order=3, mode="wrap")
    fine = cr.map_coordinates(D, [(hx * .55) % 1024, (hy * .55) % 1024], order=1, mode="wrap")
    open_ = np.clip(np.abs(hx - 60) / 1500 - .30, 0, 1.3)
    e_ = np.clip((hy - 1150) / 1300, 0, 1)
    hh = (150 * open_ + 70 * low * np.minimum(open_ * 2, 1)) * np.sin(np.pi * np.clip(e_, 0, 1)) ** .7 + 5 * fine * np.minimum(open_ * 3, 1) - 14
    m, N = material("headland")
    p = N.n("ShaderNodeNewGeometry", out="Position")
    t1_ = N.noise(p, .05, 7, .7)
    shore = N.step(9, 2, N.xyz(p)[2])
    col = N.mix(shore, N.mix(N.step(.35, .7, t1_), (.010, .016, .012), (.040, .046, .026)), (.09, .085, .08))
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .95, "Normal": N.bump(t1_, 1.0, 9)}), .00034))
    mesh_obj("headlands", np.stack([hx, hy, hh], -1).reshape(-1, 3), grid_faces(900, 90), m)
    # ---- the leap, through the eyes of the only orca here: up, a held breath, and back
    T = n / FPS
    G = spray.G

    def eye_at(t):
        k = np.asarray(t, float) / T
        return np.stack([-.5 * k, 2.3 * np.asarray(t, float), .42 + .5 * G * T * T * k * (1 - k)], -1)

    def cam(f):
        t = f / FPS; k = np.clip(t / T, 0, 1)
        pit = lerp(.40, .02, smooth(0, .42, k)) - .10 * smooth(.35, .62, k) - .62 * smooth(.66, 1.03, k)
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
    # ---- a small sailing boat far out on the path of the sun
    m, N = material("sail")
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: .55, 1: N.n("ShaderNodeBsdfDiffuse", {"Color": (.62, .50, .38, 1)}), 2: N.n("ShaderNodeBsdfTranslucent", {"Color": (.80, .58, .38, 1)})})))
    m2, N = material("hull")
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.045, .022, .014, 1), "Roughness": .5})))
    q = np.linspace(0, 1, 24); a_ = np.linspace(0, np.pi, 12)
    wd_ = 1.35 * np.sin(np.pi * np.clip(q * .93 + .05, 0, 1)) ** .7
    sheer = .75 + .9 * (2 * q - 1) ** 2 + .25 * q
    H_ = np.stack([np.repeat((q * 9 - 4.5)[:, None], 12, 1), wd_[:, None] * np.cos(a_), np.where(np.isin(np.arange(12), (0, 11)), sheer[:, None], sheer[:, None] - (sheer + .35)[:, None] * np.sin(a_) ** .8)], -1)
    hull = mesh_obj("hull", H_.reshape(-1, 3), grid_faces(24, 12), m2)

    def pole(p, q_, w):
        p, q_ = np.array(p, float), np.array(q_, float); d = (q_ - p) / np.linalg.norm(q_ - p)
        u_ = np.cross(d, [0, 1, 0]); u_ /= np.linalg.norm(u_); v_ = np.cross(d, u_); an = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ring = w * (np.outer(np.cos(an), u_) + np.outer(np.sin(an), v_))
        return mesh_obj("pole", np.concatenate([p + ring, q_ + ring * .6]), grid_faces(2, 8, True), m2)

    def sail(a0, b0, c0, belly):
        U, V_ = np.meshgrid(np.linspace(0, 1, 14), np.linspace(0, 1, 14), indexing="ij")
        a0, b0, c0 = (np.array(x_, float) for x_ in (a0, b0, c0))
        P = a0 + (b0 - a0) * V_[..., None] + (c0 - a0) * (U * (1 - V_))[..., None]
        P[..., 1] += belly * np.sin(np.pi * U) * np.sin(np.pi * V_ ** .8)
        return mesh_obj("sail", P.reshape(-1, 3), grid_faces(14, 14), m)
    boat = [hull, pole((.6, 0, .3), (.4, 0, 11.0), .11), pole((.6, 0, 1.9), (-4.2, .5, 2.0), .07), sail((.45, 0, 2.0), (.40, 0, 10.7), (-4.1, .5, 2.1), .9), sail((4.6, 0, 1.6), (.5, 0, 9.4), (.9, .5, 1.9), .8)]
    root = link(bpy.data.objects.new("boat", None))
    for o in boat:
        o.parent = root
        if o.data.polygons: o.data.shade_smooth()
    # ---- gulls, wheeling over the water
    m, N = material("gull")
    tone = N.attr("tone")
    col = N.mix(N.step(.45, .55, tone), (.78, .78, .77), (.30, .32, .35))
    col = N.mix(N.step(1.4, 1.6, tone), col, (.025, .025, .028)); col = N.mix(N.step(2.4, 2.6, tone), col, (.70, .36, .05))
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
        root.matrix_world = body_matrix((6.0 - .5 * t, 175, -.12 + .10 * np.sin(t * 1.4)), (-.93, .28, .03 * np.sin(t * 1.2)), .10 + .03 * np.sin(t * 1.0 + 1))
        gpose(t)
    return update, dict(samples=24, rays=None, sun=AIR_SUN, spray=True)


# ================================================================== 7  THE PLUNGE
def plunge(n):
    pal = dict(down=(.0015, .009, .022), mid=(.014, .075, .125), up=(.12, .27, .32), glow=(.70, .52, .32))
    fog, tint, sea, gobo = open_water(pal, .040, sun_e=6, amp=.33, seed=2)
    skin = orca_material(fog, tint)

    def cam(f):
        t = f / FPS
        z = -1.0 - 4.4 * (1 - np.exp(-t * 1.5))
        b, p, r_ = swim_bob(t, .45, .05)
        return look_matrix((0, 2.4 * t, z + b), rel_dir(lerp(-.05, .05, smooth(0, 2, t)), lerp(-.35, .17, smooth(0, 1.5, t)) + p), .30 * np.exp(-t * 1.7) + r_)
    c = camera(cam, n, 20)
    pods = []
    for i, (L, male, x, y, z) in enumerate([(7.6, True, 3.7, 9.5, -4.2), (6.2, False, -3.4, 10.5, -4.6), (2.9, False, -1.6, 9.0, -4.9), (6.4, False, .8, 19, -3.0), (6.2, False, -8.5, 18, -5.4)]):
        a = Orca(f"p{i}", skin, L, male, 1.3 * i, .5 if L > 4 else .8, lod=int(y > 15 or L < 4))
        bake(a.o, lambda f, x=x, y=y, z=z, i=i: body_matrix((x * (1 - .03 * f / FPS), y + 2.75 * f / FPS, z + .2 * np.sin(f / FPS + i)), (-.03 * x, 2.7, .25 * np.cos(f / FPS + i)), 0), n)
        pods.append(a)
    r = np.random.default_rng(9)
    M, K = 15000, 1500                                     # the K largest are finely tessellated
    bm = bubble_material(fog)
    bub, bub2 = Blobs("bub", K, bm, 3), Blobs("bub2", M - K, bm, 2)
    e = r.normal(size=(M, 3)) * [1.8, 1.5, 1.0]
    q0 = np.array([0, 2.4, -1.6]) + e
    v0 = e * r.uniform(.4, 1.4, (M, 1)) + np.array([0, 2.4, -1.4])
    rad = np.sort(.0018 + .017 * r.power(.17, M))[::-1]
    snow = Snow(fog, n=5000)

    def update(f):
        t = f / FPS + .12
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        for a in pods:
            a.pose(t)
        p = q0 + v0 * (1 - np.exp(-1.9 * t)) / 1.9
        p[:, 2] += (.5 + 14 * rad) * t * (1 + .3 * t)
        p[:, :2] += .07 * np.sin(q0[:, :2] * 9 + t * 6) * min(t, 1)
        cp = np.array(c.matrix_world.translation)
        s = rad * (p[:, 2] < -.25) * smooth(.28, .7, np.linalg.norm(p - cp, axis=1))
        bub.pose(p[:K], s[:K]); bub2.pose(p[K:], s[K:])
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.60, k=.040, color=(1.0, .82, .62)))


BUILD = dict(eye=eye, pod=pod, kelp=kelp, ice=ice, rise=rise, breach=breach, plunge=plunge)

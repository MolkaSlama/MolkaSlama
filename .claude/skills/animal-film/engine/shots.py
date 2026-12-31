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

BLUE = dict(down=(.0020, .013, .026), mid=(.012, .075, .115), up=(.050, .20, .26), glow=(.26, .38, .37))
NORTH = dict(down=(.0025, .016, .024), mid=(.014, .080, .098), up=(.060, .21, .23), glow=(.26, .36, .33))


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


# ------------------------------------------------------------------ helper: the kelp forest
def forest(fog, tint, path, tracks, times, span, shore, count, spread=9.5, seed=3, view=0):
    """Sea floor rising from the deep at y = shore, with giant kelp standing everywhere
    in `span` except where the swimmer (path) or his family (tracks: length, path) pass; `view` keeps
    a wedge of open water in front of him."""
    r = np.random.default_rng(seed)
    fx, fy = np.meshgrid(np.linspace(-60, 60, 300), np.linspace(-10, 95, 300), indexing="ij")
    A = cr.fbm(512, 2.7, 5)

    def floor(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        rough = cr.map_coordinates(A, [x * 4 % 512, y * 4 % 512], order=1, mode="wrap")
        return -36 + 20.2 * smooth(shore, shore + 20, y) + .75 * rough + .010 * x ** 2
    mesh_obj("floor", np.stack([fx, fy, floor(fx, fy)], -1).reshape(-1, 3), grid_faces(300, 300), cr.rock_material(fog, tint))
    way = [(*path(t), t, 1.35) for t in times]
    for L, pa in tracks:
        for t in times:
            d = np.array(pa(t + .05)) - np.array(pa(t - .05)); d /= np.linalg.norm(d)
            way += [(*(np.array(pa(t)) + d * L * k), t, .75 + .10 * L) for k in (-.42, 0, .36)]
    way = np.array(way)
    roots, phase = [], []
    for _ in range(9000):
        x, y = r.normal(0, spread), r.uniform(*span)
        if len(roots) == count:
            break
        if abs(x) < view * y and y < 17 or any((x - a) ** 2 + (y - b) ** 2 < 2.9 for a, b, _ in roots):
            continue
        R = np.array([x, y, floor([x], [y])[0] - .1]); ph = r.uniform(0, 6.28, 2); h = -1 - R[2]
        p = cr.kelp_line(R, h, ph, np.zeros(2), np.clip((way[:, 2] - R[2]) / h, 0, 1), way[:, 3])
        if (np.hypot(p[:, 0] - way[:, 0], p[:, 1] - way[:, 1]) < way[:, 4]).any():
            continue
        roots.append(R); phase.append(ph)
    return cr.Kelp(roots, phase, cr.kelp_material(fog, tint), 2)


# ================================================================== 2  THE SWIM
def swim(n):
    """One unbroken take, one place: beside the family, into the kelp forest,
    down between the stalks, then straight up to the light."""
    fog, tint, sea, gobo = open_water(BLUE, .055, sun_e=13)
    skin = orca_material(fog, tint)
    snow = Snow(fog)
    T = n / FPS
    V = 2.6
    tq = np.linspace(-1, T + 2, 1200)
    sp_ = PchipInterpolator([-1, 6, 8, 9.6, 12, 13, 14.5, T + 2], [V, V, 2.9, 2.7, 1.8, 2.0, 2.9, 3.5])(tq)
    yq = np.concatenate([[0], np.cumsum((sp_[1:] + sp_[:-1]) / 2 * np.diff(tq))]); yq -= np.interp(0, tq, yq)
    zq = PchipInterpolator([-1, 6.2, 8.6, 10.5, 12, 13.1, 14.3, 15.3, T, T + 2], [-5.6, -5.6, -6.3, -9.8, -12.6, -12.9, -10.3, -5.7, -.35, 6])
    tilt = PchipInterpolator([-1, 6.2, 8.6, 10.1, 11.5, 12.7, 14.0, T + 1], [0, 0, -.04, -.27, .06, .54, .80, .94])
    turn = PchipInterpolator([-1, 6.2, 8.4, 11, 13, T + 1], [0, 0, -.27, -.27, -.17, -.17])
    lean = PchipInterpolator([-1, 7.4, 9.6, 11.2, 13.2, 15.6, T + 1], [0, 0, .20, -.12, .26, 0, 0])
    Y = lambda t: np.interp(t, tq, yq)

    def path(t):
        return np.array([0, Y(t), float(zq(t))])

    def cam(f):
        t = f / FPS
        b, p, r = swim_bob(t)
        # orca eyes look sideways: start on mother and calf (left), sweep across
        # the sun to meet the bull (right), then ahead for the hunt, down, and up
        yaw = lerp(-1.02, .80, smooth(1.5, 3.7, t)) - .55 * smooth(4.0, 5.9, t) + float(turn(t))
        pit = .02 + .17 * np.sin(np.pi * smooth(1.5, 3.9, t)) + .05 * smooth(4.2, 5.7, t) + float(tilt(t))
        up = smooth(14.2, T, t)
        roll = r + .10 * np.sin(np.pi * smooth(1.6, 3.8, t)) + float(lean(t)) + .025 * up * np.sin(t * 9)
        return look_matrix(path(t) + [0, 0, b * (1 - up)], rel_dir(yaw, pit + p * (1 + .5 * up)), roll)
    c = camera(cam, n, 20)
    pal, tracks = [], []

    def add(name, L, male, phase, path, rate=.5, amp=.055, roll=lambda t: 0.0, lod=0):
        a = Orca(name, skin, L, male, phase, rate, amp, lod, fog=fog)

        def fn(f):
            t = f / FPS
            p = np.array(path(t)); d = np.array(path(t + .06)) - np.array(path(t - .06))
            return body_matrix(p, d, roll(t))
        bake(a.o, fn, n)
        pal.append(a)
        tracks.append((L, path))

    def yf(t, v):
        """They overtake him slowly, then hold their distance while he dives below them."""
        return V * t + v * (t if t < 5 else 5 + 1.1 * (1 - np.exp(-(t - 5) / 1.1)))
    add("mother", 6.4, False, 1.7, lambda t: (-6.6 + .10 * t + 2.9 * smooth(8.5, 13, t), yf(t, .30) + 4.3, -5.2 + .25 * np.sin(t * .7 + 1) + .5 * smooth(8, 12, t)), .55)
    # the calf peels away from her and rolls to look at us
    add("calf", 2.9, False, .5, lambda t: (-4.3 + .9 * smooth(.3, 2.4, t) - 1.5 * smooth(4, 6.5, t) + .15 * np.sin(t * 1.3) + 2.6 * smooth(8.5, 13, t), yf(t, .55) + 2.0, -6.5 + .55 * smooth(.2, 2.4, t) - .9 * smooth(4, 6, t) + .12 * np.sin(t * 1.9) + .5 * smooth(8, 12, t)),
        .85, .065, lambda t: .75 * np.sin(np.clip((t - .5) / 2.6, 0, 1) * np.pi))
    # the bull surges past on the right, close enough to touch
    add("bull", 7.8, True, 0, lambda t: (4.6 + .06 * t + .6 * smooth(7, 9, t) - 1.0 * smooth(9.5, 13, t), yf(t, 2.15) - 5.2, -5.5 + .22 * np.sin(t * .9) + 1.1 * smooth(8, 12, t)), .48)
    add("far1", 6.4, False, 3.1, lambda t: (-10.0 + 3.6 * smooth(1, 7, t), yf(t, 0) + 22.0, -4.8 + .3 * np.sin(t * .6)), .5, lod=1)
    add("far2", 6.6, False, 4.4, lambda t: (7.5 - 2.2 * smooth(1, 7, t), yf(t, 0) + 17, -3.9 + .3 * np.sin(t * .8 + 2)), .5, lod=1)
    add("far3", 6.2, False, 5.4, lambda t: (1.0 - .06 * t, yf(t, 0) + 21, -6.4 + .3 * np.sin(t * .7 + 1)), .5, lod=1)
    # ---- the sea floor climbs out of the deep and carries a kelp forest
    kp = forest(fog, tint, path, tracks, np.arange(4, T + .8, .06), (16, 58), 0, 100)
    r = np.random.default_rng(3)
    # ---- bubbles hanging in the column he climbs
    B = 5200
    bub = Blobs("bub", B, bubble_material(fog), 2)
    p0 = np.stack([r.normal(0, 2.4, B), Y(r.uniform(13.2, T + 1.5, B)) + r.normal(0, 1.6, B), r.uniform(-14, 0, B)], 1)
    rad = .003 + .020 * r.power(.30, B)

    def update(f):
        t = f / FPS
        cp = np.array(c.matrix_world.translation)
        sea.pose(t, *cp[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        set_value("skyl", 1 - .5 * float(smooth(11.2, 14.5, t)))
        set_value("fogk", .055 - .010 * float(smooth(11, T, t)))
        for a in pal:
            a.pose(t)
        kp.pose(t)
        p = p0.copy()
        p[:, 2] = -14 + (p[:, 2] + 14 + 1.2 * t) % 14
        p[:, :2] += .05 * np.sin(p0[:, :2] * 7 + t * 5)
        bub.pose(p, rad * (p[:, 2] < -.35) * smooth(.4, 1.1, np.linalg.norm(p - cp, axis=1)) * float(smooth(9.5, 12, t)))
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.40, k=.048))


# ================================================================== 3  THE BREACH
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


# ================================================================== 4  THE PLUNGE
def plunge(n):
    pal = dict(down=(.0015, .009, .022), mid=(.014, .075, .125), up=(.12, .27, .32), glow=(.70, .52, .32))
    fog, tint, sea, gobo = open_water(pal, .040, sun_e=6, amp=.33, seed=2)
    skin = orca_material(fog, tint)

    path = lambda t: np.array([0, 2.4 * t, -1.0 - 4.4 * (1 - np.exp(-t * 1.5))])

    def cam(f):
        t = f / FPS
        z = -1.0 - 4.4 * (1 - np.exp(-t * 1.5))
        b, p, r_ = swim_bob(t, .45, .05)
        return look_matrix((0, 2.4 * t, z + b), rel_dir(lerp(-.05, .05, smooth(0, 2, t)), lerp(-.35, .17, smooth(0, 1.5, t)) + p), .30 * np.exp(-t * 1.7) + r_)
    c = camera(cam, n, 20)
    pods, tracks = [], []
    for i, (L, male, x, y, z) in enumerate([(7.6, True, 3.7, 9.5, -4.2), (6.2, False, -3.4, 10.5, -4.6), (2.9, False, -1.6, 9.0, -4.9), (6.4, False, .8, 19, -3.0), (6.2, False, -8.5, 18, -5.4)]):
        a = Orca(f"p{i}", skin, L, male, 1.3 * i, .5 if L > 4 else .8, lod=int(y > 15 or L < 4))
        bake(a.o, lambda f, x=x, y=y, z=z, i=i: body_matrix((x * (1 - .03 * f / FPS), y + 2.75 * f / FPS, z + .2 * np.sin(f / FPS + i)), (-.03 * x, 2.7, .25 * np.cos(f / FPS + i)), 0), n)
        pods.append(a)
        tracks.append((L, lambda t, x=x, y=y, z=z: np.array([x * (1 - .03 * t), y + 2.75 * t, z])))
    kp = forest(fog, tint, path, tracks, np.arange(0, 2.2, .06), (5, 44), -20, 80, seed=5, view=.62)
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
        kp.pose(t)
        p = q0 + v0 * (1 - np.exp(-1.9 * t)) / 1.9
        p[:, 2] += (.5 + 14 * rad) * t * (1 + .3 * t)
        p[:, :2] += .07 * np.sin(q0[:, :2] * 9 + t * 6) * min(t, 1)
        cp = np.array(c.matrix_world.translation)
        s = rad * (p[:, 2] < -.25) * smooth(.28, .7, np.linalg.norm(p - cp, axis=1))
        bub.pose(p[:K], s[:K]); bub2.pose(p[K:], s[K:])
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.60, k=.040, color=(1.0, .82, .62)))


BUILD = dict(eye=eye, swim=swim, breach=breach, plunge=plunge)

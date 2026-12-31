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

REEF = dict(down=(.004, .040, .075), mid=(.014, .155, .235), up=(.11, .40, .48), glow=(.42, .50, .42))
import mantaray, turtle, whaleshark                                       # noqa: E402
from creature import Creature                                             # noqa: E402
import reef as rf                                                         # noqa: E402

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
    Y0 = -9.0                                                             # just before the place where the next shot starts
    fog, tint, sea, gobo = open_water(REEF, .050, sun_e=26, seed=3, fill=1.7, sun=sun)
    skin = orca_material(fog, tint)
    snow = Snow(fog, n=7000, box=7.0, seed=4)
    L = 6.6
    a = Orca("hero", skin, L, False, .6, .42, .040, eye=True, fog=fog)
    V = 1.5
    T = n / FPS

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
    fish = place(fog, tint, [np.array(cam(f))[:3, 3] for f in range(0, n, 4)], [(np.array([0, Y0 + q, -4.4]), 3.0, 1.9) for q in np.arange(-4, 14, .5)], near=(3.0, -4, 12, Y0), seed=8)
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
        a.pose(t, stiff=1); fish.pose(t)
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


# ------------------------------------------------------------------ helper: the one place of this film
def place(fog, tint, eyes, way, near=(2.2, 0, 34, 0), seed=5, extra=()):
    """Ground, corals and reef fish. eyes = camera positions; way = [(point, radius, free height below it)]: what must stay open water."""
    g = rf.Ground(); g.mesh(rf.ground_material(fog, tint))
    W = np.array([[*p, r_, h] for p, r_, h in way])

    def clear(x, y):
        d = np.hypot(W[:, 0] - x, W[:, 1] - y); k = d < W[:, 3]
        return min(-2.9, (W[k, 2] - W[k, 4]).min()) if k.any() else -2.9
    C_ = np.array(eyes)[:, :2]
    tops = rf.reef(g, fog, tint, clear, lambda x, y: np.hypot(*(C_ - [x, y]).T).min(), count=3400)
    r = np.random.default_rng(seed); homes = []
    d = np.abs(tops[:, 0] - g.lane(tops[:, 1])); pick = np.where((d > near[0]) & (d < 7) & (tops[:, 1] > near[1] + near[3]) & (tops[:, 1] < near[2] + near[3]))[0]
    for i in r.permutation(pick)[:70]:
        x, y, z = tops[i]; k = int(r.choice(5, p=(.22, .28, .28, .14, .08)))
        homes.append((x, y, z + r.uniform(.25, .7), k, (4, 16, 14, 3, 2)[k], (.8, .6, .7, .5, 1.0)[k]))
    return rf.ReefFish(fog, tint, homes + list(extra), seed)


def swimmer(name, spec, fog, tint, path, n, rate=None, roll=lambda t: 0.0, lod=0, scale=1.0, phase=0.0):
    """Bake a creature along path(t); .go(t) moves its fins."""
    skin, _, eye_ = spec.materials(fog, tint)
    c = Creature(name, spec, skin, eye_mat=eye_, lod=lod, scale=scale)
    bake(c.o, lambda f: body_matrix(path(f / FPS), np.array(path(f / FPS + .06)) - np.array(path(f / FPS - .06)), roll(f / FPS)), n)
    c.go = lambda t: c.pose(*(spec.gait(t + phase, rate) if rate else spec.gait(t + phase))[:2])
    return c


# ================================================================== 2  THE REEF
def swim(n):
    """One unbroken take, one place: a turtle at his side, the mantas overhead against the sun,
    down between the corals, over the edge where a whale shark comes out of the blue, and up to the light."""
    fog, tint, sea, gobo = open_water(REEF, .036, sun_e=27, fill=1.35)
    snow = Snow(fog, n=4500)
    T = n / FPS
    g = rf.Ground()
    tq = np.linspace(-1, T + 2, 1200)
    sp_ = PchipInterpolator([-1, 4.5, 6.5, 9, 12, 13.2, 14.5, T + 2], [2.6, 2.6, 2.2, 2.7, 2.7, 1.9, 2.4, 3.2])(tq)
    yq = np.concatenate([[0], np.cumsum((sp_[1:] + sp_[:-1]) / 2 * np.diff(tq))]); yq -= np.interp(0, tq, yq)
    zq = PchipInterpolator([-1, 0, 4.6, 6.6, 9.4, 11.2, 12.6, 13.7, 14.8, T, T + 2], [-5.3, -5.3, -5.4, -5.7, -7.1, -6.9, -6.3, -5.8, -4.2, -.35, 6])
    tilt = PchipInterpolator([-1, 0, 2.6, 4.2, 5.6, 6.35, 7.0, 8.4, 9.8, 11.4, 13.0, 14.6, T + 1], [-.10, -.10, -.06, .13, .55, 1.02, .82, -.10, -.07, -.10, -.16, .66, .95])
    turn = PchipInterpolator([-1, 0, 1.4, 2.6, 4.0, 5.6, 7.2, 8.6, 10.0, 11.2, 12.4, 13.3, 14.6, T + 1], [-.62, -.62, -.72, -.86, .06, .12, -.12, -.34, .20, .34, .30, .12, .02, 0])
    lean = PchipInterpolator([-1, 0, 3.2, 5.0, 6.4, 8.4, 9.8, 11.4, 13.0, 15.0, T + 1], [-.05, -.05, -.12, .04, .10, -.17, .15, -.02, .12, 0, 0])
    Y = lambda t: np.interp(t, tq, yq)

    def path(t):
        y = Y(t)
        return np.array([.75 * float(g.lane(y)) * float(smooth(37, 30, y)), y, float(zq(t))])

    def cam(f):
        t = f / FPS
        b, p, r = swim_bob(t, .5, .07)
        h = path(t + .15) - path(t - .15); hd = np.arctan2(h[0], h[1]); up = smooth(13.8, T, t)
        return look_matrix(path(t) + [0, 0, b * (1 - up)], rel_dir(.75 * hd + float(turn(t)), float(tilt(t)) + p), r + float(lean(t)) + .02 * up * np.sin(t * 9))
    c = camera(cam, n, 19)
    # ---- company
    tu = lambda t: np.array([-2.25 + .10 * t - .5 * smooth(2, 6, t), 3.9 + 1.25 * t, -6.35 + .34 * t])
    M0 = path(6.3)
    ma = [lambda t: np.array([M0[0] + .15 + .42 * (6.3 - t), M0[1] + .3 + 1.75 * (6.3 - t), M0[2] + 2.45 - .16 * (6.3 - t)]),
          lambda t: np.array([M0[0] + 3.7 + .30 * (6.3 - t), M0[1] + 6.4 + 1.7 * (6.3 - t), M0[2] + 2.9 - .05 * (6.3 - t)]),
          lambda t: np.array([M0[0] - 4.4 + .20 * (6.3 - t), M0[1] + 10.5 + 1.65 * (6.3 - t), M0[2] + 3.3])]
    W0 = path(13.0)
    ws = lambda t: np.array([W0[0] + .9 - 1.22 * (t - 13), W0[1] + 6.6 - .42 * (t - 13), W0[2] - 1.75 + .06 * (t - 13)])
    pal = [swimmer("turtle", turtle, fog, tint, tu, n, rate=.40, roll=lambda t: .20 * smooth(1, 3, t)),
           swimmer("manta1", mantaray, fog, tint, ma[0], n, roll=lambda t: .16 * np.sin(1.1 * (t - 6.3))),
           swimmer("manta2", mantaray, fog, tint, ma[1], n, roll=lambda t: -.10, phase=1.3, scale=.9),
           swimmer("manta3", mantaray, fog, tint, ma[2], n, phase=2.2, lod=1),
           swimmer("whaleshark", whaleshark, fog, tint, ws, n, roll=lambda t: -.10)]
    ts = np.arange(-.5, T, .12)
    way = [(path(t), 1.9, 1.25) for t in ts] + [(tu(t), 1.2, .55) for t in ts if t < 6] + [(ma[k](t), 2.4, 1.0) for t in ts for k in (0, 1, 2)] + [(ws(t) + d * np.array([.95, .33, 0]), 2.4, 1.6) for t in ts if t > 7 for d in (-4, -2, 0, 2, 4)]
    r = np.random.default_rng(3)
    side = []                                                             # and company close to the way
    for t, sd, k, m_ in ((.9, 1, 1, 16), (1.6, -1, 2, 18), (2.4, 1, 0, 6), (3.4, -1, 2, 16), (3.9, 1, 3, 4), (4.8, 1, 2, 16), (7.7, -1, 0, 7), (8.4, 1, 2, 22), (8.9, -1, 1, 20), (9.5, -1, 3, 5), (10.0, 1, 0, 8), (10.6, -1, 2, 20), (11.2, 1, 4, 3)):
        p = path(t); side.append((p[0] + sd * r.uniform(1.7, 2.6), p[1] + 1.0, p[2] - r.uniform(.3, 1.0), k, m_, .62))
    fish = place(fog, tint, [path(t) for t in ts], way, extra=side)
    # ---- moon jellies hanging in the column he climbs
    at = []
    while len(at) < 17:
        t = r.uniform(13.9, T + .5); a = r.uniform(0, 6.28); d = r.uniform(1.25, 4.6); p = path(min(t, T)) + [d * np.cos(a), 1.2 + .8 * d * np.sin(a), r.uniform(-.6, 1.6)]
        if p[2] < -.8 and all(np.linalg.norm(p - q[:3]) > .8 for q in at) and min(np.linalg.norm(p - path(q)) for q in np.arange(12, T, .1)) > 1.0:
            at.append((*p, r.uniform(.13, .27)))
    jel = rf.Jellies(fog, at)
    # ---- bubbles hanging in the column
    B = 3000
    bub = Blobs("bub", B, bubble_material(fog), 2)
    p0 = np.stack([r.normal(0, 2.4, B), Y(r.uniform(13.8, T + 1.5, B)) + r.normal(0, 1.6, B), r.uniform(-9, 0, B)], 1)
    rad = .003 + .016 * r.power(.30, B)

    def update(f):
        t = f / FPS
        cp = np.array(c.matrix_world.translation)
        sea.pose(t, *cp[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        set_value("skyl", 1 - .62 * float(smooth(4.2, 5.8, t) * smooth(8.4, 7.2, t)) - .62 * float(smooth(12.8, 14.6, t)))
        for a in pal:
            a.go(t)
        fish.pose(t, cp); jel.pose(t)
        p = p0.copy()
        p[:, 2] = -9 + (p[:, 2] + 9 + 1.2 * t) % 9
        p[:, :2] += .05 * np.sin(p0[:, :2] * 7 + t * 5)
        bub.pose(p, rad * (p[:, 2] < -.35) * smooth(.4, 1.1, np.linalg.norm(p - cp, axis=1)) * float(smooth(12.5, 14, t)))
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.34, k=.036))


# ================================================================== 3  THE BREACH
AIR_SUN = np.array([.10, .965, .25]); AIR_SUN = AIR_SUN / np.linalg.norm(AIR_SUN)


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


def motu(haze, cx, cy, R, seed):
    """A low sand islet crowned with coconut palms."""
    r = np.random.default_rng(seed)
    F_ = cr.gaussian_filter(cr.fbm(512, 2.8, seed), 1.5, mode="wrap")
    u = np.linspace(-1.15, 1.15, 160); X, Y_ = np.meshgrid(u, u, indexing="ij")
    hh = lambda x, y: 2.3 * smooth(1.04, .55, np.hypot(x, y) * (1 + .10 * cr.map_coordinates(F_, [np.ravel(x * 40 + 99), np.ravel(y * 40 + 99)], order=1, mode="wrap").reshape(np.shape(x)))) - .75
    m, N = material("motu"); p = N.n("ShaderNodeNewGeometry", out="Position"); q = N.noise(p, .8, 6, .65)
    veg = N.step(.75, 1.15, N.m("ADD", N.xyz(p)[2], N.m("MULTIPLY", N.m("SUBTRACT", q, .5), 1.4)))
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": N.mix(veg, (.62, .54, .40), N.mix(q, (.020, .038, .010), (.09, .12, .03))), "Roughness": .95, "Normal": N.bump(q, .8, .35)})))
    mesh_obj("motu", np.stack([cx + X * R, cy + Y_ * R * .6, hh(X, Y_)], -1).reshape(-1, 3), grid_faces(160, 160), m)
    m1, N = material("trunk"); output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.16, .12, .085, 1), "Roughness": .9})))
    m2, N = material("frond"); k = N.n("ShaderNodeObjectInfo", out="Random"); col = N.mix(k, (.035, .075, .012), (.11, .15, .030))
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: .45, 1: N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .45}), 2: N.n("ShaderNodeBsdfTranslucent", {"Color": N.mix(1, col, (1.6, 1.7, .8), "MULTIPLY")})})))
    protos = []
    for _ in range(4):
        h, lean, a = r.uniform(9, 14), r.uniform(1.0, 4.0), r.uniform(0, 6.28); s_ = np.linspace(0, 1, 14)
        C = np.stack([lean * s_ ** 1.7 * np.cos(a), lean * s_ ** 1.7 * np.sin(a), h * s_], 1); an = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        w = .20 - .09 * s_ + .10 * np.exp(-s_ * 14)
        V = [(C[:, None] + np.stack([np.cos(an), np.sin(an), 0 * an], 1)[None] * w[:, None, None]).reshape(-1, 3)]; F = [grid_faces(14, 8, True)]; off = 112
        nf = len(F[0]); top = C[-1]
        for i in range(24):                                                     # fronds: a drooping rib with hanging leaflets
            b = i * 2.4 + r.uniform(-.2, .2); el = 1.25 - 1.75 * (i / 24) + r.uniform(-.1, .1); L = r.uniform(3.6, 4.8); q = np.linspace(0, 1, 30)
            e = np.array([np.cos(b), np.sin(b), 0]); ang = el - 1.5 * q ** 1.3
            rib = top + np.cumsum(np.stack([np.cos(ang) * e[0], np.cos(ang) * e[1], np.sin(ang)], 1), 0) / 30 * L
            sd = np.array([-e[1], e[0], 0]); ll = .85 * np.sin(np.pi * np.clip(q * .9 + .08, 0, 1)) ** .7
            for sg in (1, -1):
                tip = rib + sg * sd * (ll * .72)[:, None] + e * (ll * .40)[:, None] - np.array([0, 0, 1]) * (ll * .50)[:, None]
                d = np.array([0, 0, .0]) + e * .055
                V.append(np.stack([rib - d, rib + d, tip + d * .3, tip - d * .3], 1).reshape(-1, 3)); F.append(np.arange(120).reshape(-1, 4) + off); off += 120
        o = mesh_obj("palm", np.concatenate(V), np.concatenate(F), m1); o.data.materials.append(m2)
        o.data.polygons.foreach_set("material_index", np.r_[np.zeros(nf, int), np.ones(len(o.data.polygons) - nf, int)].astype(np.int32))
        protos.append(o.data); bpy.data.objects.remove(o)
    k = 0
    while k < 64:
        x, y = r.uniform(-.8, .8, 2)
        if np.hypot(x, y) > .74:
            continue
        o = link(bpy.data.objects.new("palm", protos[k % 4])); s_ = r.uniform(.75, 1.15)
        o.matrix_world = Matrix.Translation((cx + x * R, cy + y * R * .6, float(hh(x, y)) - .2)) @ Matrix.Rotation(r.uniform(0, 6.28), 4, "Z") @ Matrix.Scale(s_, 4); k += 1


def breach(n):
    def wd(N, d):
        c = sky_color(N, d)
        dt = N.v("DOT_PRODUCT", d, tuple(AIR_SUN))
        disc = N.m("MULTIPLY", N.step(.99965, .99982, dt), 55)
        cam_or_gl = N.m("SUBTRACT", 1, N.n("ShaderNodeLightPath", out="Is Diffuse Ray"))
        return N.v("ADD", c, N.v("SCALE", (1.0, .74, .42), scale=N.m("MULTIPLY", disc, cam_or_gl)))
    world(wd)
    sun_light(6.5, (1.0, .74, .46), .012, AIR_SUN)
    sun_light(2.6, (.80, .92, 1.0), 1.6, np.array([-.45, -.75, .48]))        # broad cool skylight from behind us

    def haze(N, sh, k=.00020):
        ln = N.n("ShaderNodeLightPath", out="Ray Length")
        f = N.m("SUBTRACT", 1, N.m("EXPONENT", N.m("MULTIPLY", ln, -k)))
        d = N.v("SCALE", N.n("ShaderNodeNewGeometry", out="Incoming"), scale=-1)
        x, y, z = N.xyz(d)
        flat = N.n("ShaderNodeCombineXYZ", {0: x, 1: y, 2: .03})
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", flat, tuple(AIR_SUN)), 0)
        hc = N.mix(N.m("POWER", dt, 6), (.36, .33, .38), (1.10, .68, .38))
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
    w = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.004, .16, .18, 1), "Roughness": N.m("ADD", .045, N.m("MULTIPLY", N.m("DIVIDE", ln, 900, clamp=True), .16)),
                                         "IOR": 1.333, "Normal": bm})
    crest = N.step(.15, .95, N.m("ADD", N.xyz(pos)[2], N.m("MULTIPLY", foam, .3)))
    w = N.n("ShaderNodeAddShader", {0: w, 1: N.emit((.006, .22, .23), N.m("ADD", .34, N.m("MULTIPLY", crest, .50)))})
    fo = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.62, .67, .70, 1), "Roughness": .8, "Normal": N.bump(fn_, .8, .2)})
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: fm, 1: w, 2: fo})))
    sea = Waves(m, amp=.30, seed=7, far=9000, lmin=.5, lmax=34, segs=720, rings=360, dirn=-1.2, near=.25)
    sea.o.visible_diffuse = True
    # ---- high green islands, old volcanoes worn into spires
    def island(name, cx, cy, R, H, seed, k=.000055, nu=520):
        A, B = cr.fbm(1024, 3.2, seed), cr.gaussian_filter(cr.fbm(1024, 2.7, seed + 1), 1.2, mode="wrap")
        u = np.linspace(-1, 1, nu); X, Y_ = np.meshgrid(u, u, indexing="ij"); d = np.hypot(X, Y_); an = np.arctan2(Y_, X)
        smp = lambda F, q, o: cr.map_coordinates(F, [(X * q + o) % 1024, (Y_ * q + o) % 1024], order=1, mode="wrap")
        shape = np.clip(1.02 - d * (1 + .16 * smp(A, 60, 9)), 0, 1) * smooth(.98, .80, np.maximum(np.abs(X), np.abs(Y_)))
        ridge = 1 - np.abs(smp(B, 130, 300)); rad_ = .5 + .5 * np.cos(an * 9 + 2.5 * smp(A, 70, 40))                      # gullies run down from the top
        pk = sum(h_ * np.exp(-(((X - x_) / w_) ** 2 + ((Y_ - y_) / w_) ** 2)) for x_, y_, w_, h_ in ((-.12, 0, .16, .75), (.16, .05, .11, 1.0), (.02, -.12, .22, .45), (.42, .10, .16, .42), (-.45, .05, .20, .36)))
        z = H * (.24 * shape ** .8 + pk * (.72 + .28 * ridge) * shape ** .5) * (.80 + .20 * rad_ * smooth(.1, .5, d)) + H * .05 * smp(B, 260, 11) * shape ** .5
        z = np.where(shape > 0, z * smooth(0, .10, shape), 0) - 40 * smooth(.09, .0, shape) - 1.5
        m, N = material(name)
        p = N.n("ShaderNodeNewGeometry", out="Position"); nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
        q1, q2 = N.noise(p, 14 / R, 8, .68), N.noise(p, 90 / R, 6, .7)
        green = N.mix(N.step(.32, .68, N.m("ADD", N.m("MULTIPLY", q1, .5), N.m("MULTIPLY", q2, .5))), (.022, .085, .012), (.13, .32, .045))
        cliff = N.step(.52, .30, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", q1, .5), .5)))
        col = N.mix(N.m("MULTIPLY", cliff, .45), green, N.mix(q2, (.040, .032, .024), (.14, .11, .08)))
        col = N.mix(N.step(3.2, 1.8, N.xyz(p)[2]), col, (.52, .45, .33))                                        # beach
        output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .95, "Specular IOR Level": .1, "Normal": N.bump(q2, 1.0, R * .012)}), k))
        mesh_obj(name, np.stack([cx + X * R, cy + Y_ * R * .8, z], -1).reshape(-1, 3), grid_faces(nu, nu), m)
    island("isle1", -1250, 3300, 1500, 760, 31)
    island("isle2", 2100, 4700, 1500, 620, 41)
    island("isle3", 330, 8200, 1700, 520, 51, nu=300)
    motu(haze, -88, 215, 58, 17)
    motu(haze, 150, 390, 70, 23)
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


# ================================================================== 4  BACK UNDER, WITH THE MANTA
def plunge(n):
    """Bubbles, and as they clear the manta is there: they swim on side by side over the reef."""
    fog, tint, sea, gobo = open_water(REEF, .036, sun_e=26, amp=.33, seed=2, fill=1.4)
    y0 = 9.0
    zz = lambda t: -1.0 - 3.9 * (1 - np.exp(-t * 1.4))
    path = lambda t: np.array([-.6, y0 + 2.3 * t, zz(t)])

    def cam(f):
        t = f / FPS
        b, p, r_ = swim_bob(t, .45, .05)
        return look_matrix(path(t) + [0, 0, b], rel_dir(lerp(.02, .27, smooth(.4, 2.2, t)), lerp(-.42, -.13, smooth(0, 1.6, t)) + .10 * smooth(2.6, 4.0, t) + p), .30 * np.exp(-t * 1.7) + r_)
    c = camera(cam, n, 19)
    ma = [lambda t: np.array([1.75 - .12 * t, y0 + 4.3 + 2.36 * t, -5.95 + .10 * t]), lambda t: np.array([-4.6 + .1 * t, y0 + 11.5 + 2.4 * t, -4.0 + .1 * t])]
    pal = [swimmer("manta1", mantaray, fog, tint, ma[0], n, rate=.34, roll=lambda t: .16 - .05 * t, phase=.5), swimmer("manta2", mantaray, fog, tint, ma[1], n, phase=1.7, scale=.9),
           swimmer("turtle", turtle, fog, tint, lambda t: np.array([-3.4, y0 + 7.5 + .9 * t, -5.0 + .15 * t]), n)]
    ts = np.arange(-.3, n / FPS, .1)
    fish = place(fog, tint, [path(t) for t in ts], [(path(t), 1.8, 1.4) for t in ts] + [(m_(t), 2.4, .75) for t in ts for m_ in ma] + [(np.array([-3.4, y0 + 7.5 + .9 * t, -5.0]), 1.2, .7) for t in ts])
    r = np.random.default_rng(9)
    M, K = 15000, 1500                                     # the K largest are finely tessellated
    bm = bubble_material(fog)
    bub, bub2 = Blobs("bub", K, bm, 3), Blobs("bub2", M - K, bm, 2)
    e = r.normal(size=(M, 3)) * [1.8, 1.5, 1.0]
    q0 = np.array([-.6, y0 + 2.4, -1.6]) + e
    v0 = e * r.uniform(.4, 1.4, (M, 1)) + np.array([0, 2.3, -1.4])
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
        fish.pose(t, cp)
        p = q0 + v0 * (1 - np.exp(-1.9 * t)) / 1.9
        p[:, 2] += (.5 + 14 * rad) * t * (1 + .3 * t)
        p[:, :2] += .07 * np.sin((q0[:, :2] - [0, y0]) * 9 + t * 6) * min(t, 1)
        s = rad * (p[:, 2] < -.25) * smooth(.28, .7, np.linalg.norm(p - cp, axis=1))
        bub.pose(p[:K], s[:K]); bub2.pose(p[K:], s[K:])
        snow.pose(t, cp)
    return update, dict(samples=20, rays=dict(gain=.45, k=.036, color=(1.0, .92, .78)))


BUILD = dict(eye=eye, swim=swim, breach=breach, plunge=plunge)

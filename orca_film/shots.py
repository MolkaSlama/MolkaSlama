"""The seven shots. Every builder returns update(frame) and render settings."""
import numpy as np
from common import *
import ocean as oc
from ocean import (SUN, Gobo, Waves, Snow, Blobs, water_groups, under_world,
                   surface_from_below, sun_light, bubble_material, world)
from orca import Orca, orca_material
import creatures as cr

BLUE = dict(down=(.0015, .010, .024), mid=(.008, .070, .125), up=(.040, .22, .30), glow=(.34, .48, .46))
GREEN = dict(down=(.004, .018, .018), mid=(.020, .105, .105), up=(.075, .26, .22), glow=(.46, .54, .36))
RISE = dict(down=(.0015, .010, .024), mid=(.006, .055, .105), up=(.014, .110, .180), glow=(.20, .32, .32))
DEEP = dict(down=(.0002, .0010, .0022), mid=(.0006, .0042, .0085), up=(.0018, .012, .021), glow=(.0, .0, .0))


def rel_dir(yaw, pitch):
    """Direction from yaw (0 = +Y, positive = right) and pitch, radians."""
    return np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])


def swim_bob(t, rate=.55, a=.09):
    """The head of a swimming orca nods against its tail beat."""
    w = 2 * np.pi * rate * t
    return a * np.sin(w), .022 * np.cos(w), .018 * np.sin(w * .5 + 1)


# ================================================================== 1  THE EYE
def eye(n):
    sun = np.array([-.35, -.55, .76]); sun /= np.linalg.norm(sun)
    fog, tint, wcol = water_groups(dict(down=(.002, .012, .022), mid=(.012, .075, .11), up=(.10, .36, .42), glow=(.3, .4, .4)), k=.012, sun=sun)

    def env(N, d):
        """Water ambience, plus the rippling bright surface as seen by reflections."""
        w = wcol(N, d)
        x, y, z = N.xyz(d)
        p = N.n("ShaderNodeCombineXYZ", {0: N.m("DIVIDE", x, N.m("MAXIMUM", z, .08)), 1: N.m("DIVIDE", y, N.m("MAXIMUM", z, .08)), 2: 0.0})
        rp = N.noise(p, 1.5, 3, .5, w=N.value("time"))
        ring = N.m("ADD", z, N.m("MULTIPLY", N.m("SUBTRACT", rp, .5), .55))
        win = N.step(.52, .66, ring)
        web = N.m("POWER", N.m("SUBTRACT", 1, N.m("ABSOLUTE", N.m("MULTIPLY", N.m("SUBTRACT", rp, .5), 5)), clamp=True), 4)
        s = N.v("SCALE", (.75, 1.25, 1.35), scale=N.m("ADD", N.m("MULTIPLY", win, 2.4), N.m("MULTIPLY", N.m("MULTIPLY", web, N.step(.05, .5, z)), .9)))
        gl = N.n("ShaderNodeLightPath", out="Is Glossy Ray")
        return N.mix(gl, w, N.v("ADD", w, s))
    world(env)
    sl = sun_light(9, sun=sun)
    gobo = Gobo(z=16, size=60, tile=9)
    # ---- eyeball
    m, N = material("eyeball")
    o = N.n("ShaderNodeTexCoord", out="Object")
    x, y, z = N.xyz(o)
    r = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", z, z)))
    ang = N.m("ARCTAN2", z, x)
    pol = N.n("ShaderNodeCombineXYZ", {0: N.m("MULTIPLY", N.m("COSINE", ang), 1), 1: N.m("MULTIPLY", N.m("SINE", ang), 1), 2: N.m("MULTIPLY", r, .35)})
    fib = N.noise(pol, 11, 5, .65)
    fib2 = N.noise(pol, 30, 3, .6)
    ir = N.mix(N.step(.32, .68, fib), (.022, .007, .004), (.27, .085, .022))
    ir = N.mix(N.m("MULTIPLY", N.step(.52, .70, fib2), .7), ir, (.50, .22, .07))
    ir = N.mix(N.step(.30, .50, r), N.mix(.55, ir, (.50, .21, .05)), ir)
    ir = N.mix(N.step(.52, .68, r), ir, (.008, .010, .016))
    scl = N.mix(N.noise(o, 7, 5), (.030, .012, .012), (.085, .040, .038))
    c = N.mix(N.step(.66, .74, r), ir, scl)
    dil = N.value("pupil", 1.0)
    # cetacean pupil: wide oval with the operculum dipping in from above
    flap = N.m("MULTIPLY", N.m("EXPONENT", N.m("MULTIPLY", N.m("MULTIPLY", x, x), -22)), .045)
    zz = N.m("ADD", N.m("DIVIDE", N.m("ADD", z, .01), .72), 0)
    pr = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", zz, zz)))
    pr = N.m("ADD", N.m("ADD", pr, N.m("MULTIPLY", flap, N.m("GREATER_THAN", z, 0.0))), N.m("MULTIPLY", N.m("SUBTRACT", fib, .5), .03))
    pm = N.step(N.m("MULTIPLY", dil, .255), N.m("MULTIPLY", dil, .285), pr)
    c = N.mix(pm, (.0004, .0006, .0009), c)
    hb = N.bump(N.m("MULTIPLY", fib, pm), .5, .05)
    output(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .5, "Normal": hb, "Specular IOR Level": .2,
                                                 "Coat Weight": N.m("MULTIPLY", N.value("coat", 1.0), 1.0), "Coat Roughness": .015, "Coat IOR": 1.5}))
    R, cy = 1.25, .70
    bpy.ops.mesh.primitive_uv_sphere_add(radius=R, segments=160, ring_count=100)
    ball = bpy.context.object; ball.location = (0, cy, 0)
    ball.data.materials.append(m); ball.data.shade_smooth()
    # ---- eyelids and surrounding skin: polar sheet around the aperture
    nt, nr = 480, 260
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    q = np.linspace(0, 1, nr)
    dist = 13 * (.10 * q + .90 * q ** 3.0)
    TH, D = np.meshgrid(th, dist)
    from ocean import Vector as _V
    nse = cr.fbm(1024, 2.4, 11)
    ct, st = np.cos(TH), np.sin(TH)

    def skin(o):
        bu, bl = .70 * o + .004, .50 * o + .004
        a = 1.06
        ex = a * np.sign(ct) * np.abs(ct) ** 1.05
        ez = np.where(st > 0, bu * np.abs(st) ** 1.25, -bl * np.abs(st) ** 1.25) - .06 * (1 - o) - .05 * ex
        X = ex + D * ct
        Z = ez + D * st * (1.0 + .0 * D)
        rr2 = np.clip(R ** 2 - ex ** 2 - ez ** 2, .02, None)
        lip = cy - np.sqrt(rr2) - .035
        base = .010 * (X ** 2 + 1.3 * Z ** 2) - .42 * np.exp(-(X ** 2 + 1.4 * Z ** 2) / 5.5) + .12
        y = lerp(lip, base, smooth(0, .95, D))
        wob = cr.map_coordinates(nse, [(X * 40) % 1024, (Z * 40) % 1024], order=1, mode="wrap")
        wob2 = cr.map_coordinates(nse, [(TH / 6.2832 * 1024) % 1024, (D * 60) % 1024], order=1, mode="wrap")
        up = .55 + .45 * smooth(-.4, .5, st)
        y -= .15 * np.exp(-((D - .20) / .17) ** 2)
        for d0, w, h in ((.50, .055, .085), (.80, .055, .040), (1.15, .06, .026), (1.60, .08, .016)):
            y += up * h * np.exp(-((D - d0 * (1 + .05 * wob2)) / w) ** 2) * (.6 + .4 * np.abs(ct))
        y += .008 * wob * smooth(.1, 1, D)
        # the lid always lies on top of the eyeball
        rr = X ** 2 + Z ** 2
        ball_y = cy - np.sqrt(np.clip(R ** 2 - rr, 0, None)) - .055
        y = np.where(rr < R ** 2 * .98, -np.logaddexp(-y * 30, -ball_y * 30) / 30, y)
        # rounded lid margin rolling in towards the eyeball
        y[0] += .16; y[1] += .05
        return np.stack([X, y, Z], -1).reshape(-1, 3)
    v1 = skin(1.0)
    m, N = material("eyeskin")
    sk = mesh_obj("lids", v1, grid_faces(nr, nt, True)[:, ::-1], m)
    X0, Z0 = v1[:, 0], v1[:, 2]
    set_attr(sk, "sx", X0); set_attr(sk, "sz", Z0); set_attr(sk, "sd", D.ravel()); set_attr(sk, "sa", TH.ravel())
    p = N.n("ShaderNodeCombineXYZ", {0: N.attr("sx"), 1: N.attr("sz"), 2: 0.0})
    w = N.m("MULTIPLY", N.m("SUBTRACT", N.noise(p, .8, 6, .6), .5), .9)
    # white eye patch, up and behind
    pc = N.xyz(N.v("SUBTRACT", p, (6.2, 3.9, 0)))
    e1 = N.m("ADD", N.m("MULTIPLY", pc[0], .95), N.m("MULTIPLY", pc[1], .30))
    e2 = N.m("SUBTRACT", N.m("MULTIPLY", pc[1], .95), N.m("MULTIPLY", pc[0], .30))
    e = N.m("SQRT", N.m("ADD", N.m("POWER", N.m("ABSOLUTE", N.m("DIVIDE", e1, 4.3)), 2.0), N.m("POWER", N.m("ABSOLUTE", N.m("DIVIDE", e2, 1.75)), 2.0)))
    wm = N.step(1.03, .95, N.m("ADD", e, N.m("MULTIPLY", w, .22)))
    blot = N.noise(p, 2.6, 7, .65)
    col = N.mix(blot, (.007, .008, .011), (.034, .038, .045))
    col = N.mix(N.m("MULTIPLY", N.step(.32, .0, N.attr("sd")), .7), col, (.075, .032, .030))
    # fine scratches
    s1 = N.v("MULTIPLY", N.v("ADD", p, N.v("SCALE", N.n("ShaderNodeCombineXYZ", {1: w}), scale=.5)), (.5, 7, 1))
    s2 = N.n("ShaderNodeMapping", {"Vector": p, "Rotation": (0, 0, .7), "Scale": (.35, 9, 1)})
    scr = N.m("MAXIMUM", N.step(.70, .74, N.noise(s1, 1.5, 3, .4)), N.step(.70, .735, N.noise(s2, 1.1, 3, .4)))
    col = N.mix(N.m("MULTIPLY", scr, .30), col, (.22, .23, .24))
    col = N.mix(wm, col, N.mix(blot, (.55, .60, .60), (.88, .90, .88)))
    rad = N.n("ShaderNodeCombineXYZ", {0: N.m("MULTIPLY", N.m("COSINE", N.attr("sa")), 2.2), 1: N.m("MULTIPLY", N.m("SINE", N.attr("sa")), 2.2), 2: N.m("MULTIPLY", N.attr("sd"), 5.5)})
    wr = N.m("MULTIPLY", N.noise(rad, 2.6, 5, .6), N.m("EXPONENT", N.m("MULTIPLY", N.attr("sd"), -.55)))
    h = N.m("ADD", N.m("MULTIPLY", wr, .62), N.m("ADD", N.m("MULTIPLY", N.noise(p, 3.5, 8, .55), .22), N.m("MULTIPLY", scr, -.05)))
    h = N.m("ADD", h, N.m("MULTIPLY", N.noise(p, 38, 3), .035))
    output(N, fog(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": N.m("ADD", .20, N.m("MULTIPLY", blot, .24)),
                                                        "Specular IOR Level": .6, "Normal": N.bump(h, .34, .13)})))
    r_ = np.random.default_rng(1)
    snow_p = r_.uniform([-6, -9, -3], [6, -1.2, 3], (260, 3)); snow_r = r_.uniform(.004, .013, 260)
    from ocean import snow_material
    sb = Blobs("snow", 260, snow_material(fog, s=.55))

    def cam(f):
        t = np.clip(f / (n - 1), 0, 1)
        k = smooth(.42, 1.0, t) ** 1.7
        d = lerp(10.2 - 1.6 * t, .22, k)
        x = lerp(1.15, .0, smooth(0, .8, t)); z = lerp(.55, -.015, smooth(0, .8, t))
        pos = np.array([x + .35 * np.sin(t * 2) * (1 - smooth(.45, .85, t)), cy - R - d, z])
        tgt = np.array([lerp(.75, 0, smooth(.1, .8, t)), cy - R, lerp(.35, -.015, smooth(.1, .8, t))])
        return look_matrix(pos, tgt - pos, roll=.05 * (1 - t))
    c = camera(cam, n, 35)
    c.data.dof.use_dof = True
    c.data.dof.aperture_fstop = .055

    def update(f):
        t = f / FPS
        o = float(smooth(6, 26, f))
        o *= 1 - float(np.exp(-((f - 48) / 2.6) ** 2)) * .97             # a blink
        o = max(o * (1 + .05 * float(smooth(60, 90, f))), .0)
        set_verts(sk, skin(o))
        gx = .17 * float(smooth(28, 33, f)) - .30 * float(smooth(39, 43, f)) + .13 * float(smooth(53, 58, f))
        gz = .05 * float(smooth(28, 33, f)) - .05 * float(smooth(53, 58, f))
        ball.rotation_euler = (-gz, 0, gx)
        set_value("pupil", 1.05 - .22 * float(smooth(18, 34, f)) + .75 * float(smooth(62, 96, f)))
        set_value("coat", 1 - float(smooth(74, 92, f)))
        set_value("time", t * .55)
        gobo.pose(f * .6)
        q = snow_p + np.array([.22, .05, -.10]) * t
        sb.pose(q, snow_r)
        c.data.dof.focus_distance = max(.15, cy - R - c.matrix_world.translation.y + .02)
    return update, dict(samples=36, rays=None, sun=sun)


# ------------------------------------------------------------------ helper: common open-water set
def open_water(pal, k, sun_e=5.5, skyl=1.0, amp=.30, seed=1, fill=1.1, tile=7.0, soft=1.0, bump=.55, **world_kw):
    fog, tint, wcol = water_groups(pal, k)
    under_world(wcol, **world_kw)
    set_value("skyl", skyl)
    sun_light(sun_e)
    sun_light(fill, (.80, .95, 1), .5, (-.25, -.85, -.30))      # soft bounce, keeps whites white
    sea = Waves(surface_from_below(fog, bump), amp=amp, seed=seed)
    return fog, tint, sea, Gobo(tile=tile, contrast=soft)


# ================================================================== 2  THE POD
def pod(n):
    fog, tint, sea, gobo = open_water(BLUE, .034)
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
        a = Orca(name, skin, L, male, phase, rate, amp, lod)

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
    snow = Snow(fog, n=3000, seed=8)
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
    s = Orca("sister", skin, 6.0, False, 0, .95, .075)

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


# ================================================================== 4  SEEING WITH SOUND
PULSES = (8, 42, 76)                       # frames at which a click train leaves the melon
C_SONAR = 21.0                             # slowed-down speed of sound, m/s


def sonar(n):
    fog, tint, wcol = water_groups(DEEP, .009)
    world(lambda N, d: wcol(N, d))
    sun_light(.16, (.35, .7, 1), .3)
    V = 2.2

    def path(t):
        return np.array([.5 * np.sin(t * .5), V * t, -60 + .35 * np.sin(t * .8)])

    def cam(f):
        t = f / FPS
        b, p, r_ = swim_bob(t, .45, .06)
        return look_matrix(path(t) + [0, 0, b], rel_dir(.13 * np.sin(t * .8 - .5), -.03 + p + .05 * np.sin(t * .7)), r_ + .05 * np.sin(t * .6))
    c = camera(cam, n, 18)
    org = [path(f / FPS) for f in PULSES]

    def echo(kind):
        def ex(N):
            pos = N.n("ShaderNodeNewGeometry", out="Position")
            nrm = N.n("ShaderNodeNewGeometry", out="Normal")
            tot = None
            x, y, z = N.xyz(pos)
            # relief lines: contour every 0.5 m, plus grain like a sonogram
            wob = N.m("MULTIPLY", N.noise(pos, 1.3, 4), .5)
            ln = N.m("ABSOLUTE", N.m("SUBTRACT", N.m("FRACT", N.m("ADD", N.m("MULTIPLY", z, 1.9), wob)), .5))
            ln = N.step(.13, .02, ln)
            grain = N.step(.44, .70, N.noise(pos, 13, 3, .7))
            face = N.m("POWER", N.m("SUBTRACT", 1, N.n("ShaderNodeLayerWeight", {"Blend": .5}, out="Facing")), 1.0)
            if kind == "rock":
                pat = N.m("ADD", N.m("ADD", N.m("MULTIPLY", ln, .55), N.m("MULTIPLY", grain, .40)), .05)
            elif kind == "orca":
                rim = N.m("POWER", N.n("ShaderNodeLayerWeight", {"Blend": .42}, out="Facing"), 1.6)
                ox = N.xyz(N.n("ShaderNodeTexCoord", out="Object"))[0]
                ribs = N.step(.16, .04, N.m("ABSOLUTE", N.m("SUBTRACT", N.m("FRACT", N.m("MULTIPLY", ox, 4.0)), .5)))
                pat = N.m("ADD", N.m("MULTIPLY", rim, 1.7), N.m("ADD", N.m("MULTIPLY", ribs, .22), N.m("MULTIPLY", N.step(-.001, .001, N.attr("white")), .16)))
            else:
                pat = N.m("ADD", .8, N.m("MULTIPLY", grain, .8))
            for i, o in enumerate(org):
                R = N.value(f"R{i}", -100.0)
                A = N.value(f"A{i}", 0.0)
                d = N.v("DISTANCE", pos, tuple(o))
                q = N.m("SUBTRACT", R, d)                               # >0 : wave has passed
                front = N.m("EXPONENT", N.m("MULTIPLY", N.m("POWER", N.m("DIVIDE", q, .32), 2), -1))
                train = N.m("MULTIPLY", N.m("POWER", N.m("ADD", .5, N.m("MULTIPLY", N.m("SINE", N.m("MULTIPLY", q, 5.2)), .5)), 5),
                            N.m("EXPONENT", N.m("MULTIPLY", N.m("MAXIMUM", q, 0), -.55)))
                tail = N.m("EXPONENT", N.m("MULTIPLY", N.m("MAXIMUM", q, 0), -.045))
                on = N.m("GREATER_THAN", q, -.6)
                g = N.m("ADD", N.m("MULTIPLY", front, 1.7), N.m("MULTIPLY", N.step(-.1, .3, q), N.m("ADD", N.m("MULTIPLY", train, .55), N.m("MULTIPLY", tail, pat))))
                g = N.m("MULTIPLY", N.m("MULTIPLY", g, on), N.m("MULTIPLY", A, N.m("SUBTRACT", 1.12, N.m("EXPONENT", N.m("MULTIPLY", d, -.13)))))
                if kind == "rock":
                    g = N.m("MULTIPLY", g, N.m("ADD", .35, N.m("MULTIPLY", face, .65)))
                tot = g if tot is None else N.m("ADD", tot, g)
            dn = N.m("DIVIDE", N.n("ShaderNodeLightPath", out="Ray Length"), 34, clamp=True)
            if kind == "rock":
                col = N.mix(dn, (.05, .85, 1.0), (.16, .16, 1.0))
            elif kind == "orca":
                col = N.mix(dn, (.35, 1.0, .92), (.30, .66, 1.0))
            else:
                col = N.mix(dn, (1.0, .52, .12), (1.0, .22, .20))
            return N.emit(col, N.m("MULTIPLY", tot, {"rock": 1.0, "orca": .62, "fish": 1.9}[kind]))
        return ex
    rock = cr.rock_material(fog, tint, extra=echo("rock"))
    # canyon
    nu = 420
    gx, gy = np.meshgrid(np.linspace(-26, 26, nu), np.linspace(-12, 62, nu), indexing="ij")
    A, B = cr.fbm(1024, 2.9, 21), cr.fbm(1024, 2.2, 33)
    s1 = cr.map_coordinates(A, [(gx * 7) % 1024, (gy * 7) % 1024], order=1, mode="wrap")
    s2 = cr.map_coordinates(B, [(gx * 13) % 1024, (gy * 13) % 1024], order=1, mode="wrap")
    axis = 3.0 * np.sin(gy * .10)
    wall = smooth(7.5, 18.5, np.abs(gx - axis) + 1.6 * s1)
    z = -67.0 + 21 * wall + .9 * s1 + .32 * s2 + 1.3 * np.round((s1 + s2 * .3) * 1.5) / 1.5 * wall
    x = gx + 1.0 * s2 * wall
    mesh_obj("canyon", np.stack([x, gy, z], -1).reshape(-1, 3), grid_faces(nu, nu), rock)
    # natural arch and boulders
    ar = []
    for a in np.linspace(0, np.pi, 11):
        ar.append((3.0 * np.sin(3.0) + 8.2 * np.cos(a), 31 + 1.2 * np.cos(a * 2), -67 + 13.5 * np.sin(a), 2.5 + .7 * np.cos(a) ** 2, 1.0))
    ar += [(-4.5, 13, -66.5, 2.6, .9), (5.5, 18, -66.3, 3.0, 1.0), (1.0, 22, -67, 2.0, .8)]
    cr.rocks("arch", ar, rock, 9)
    fm = cr.fish_material(fog, tint, echo("fish"))
    M = 420
    r = np.random.default_rng(6)
    sch = cr.School(M, fm, .42, 3)
    e = r.normal(size=(M, 3)); e /= np.linalg.norm(e, axis=1, keepdims=True); e *= (r.uniform(.1, 1, M) ** .5)[:, None]
    jit = r.uniform(0, 6.28, (M, 3))

    def fp(t):
        w = .55 * t
        x, y, zz = e.T
        P = np.stack([(x * np.cos(w) - y * np.sin(w)) * 3.0, (x * np.sin(w) + y * np.cos(w)) * 3.0, zz * 2.3], 1) + .12 * np.sin(jit + t * 2)
        return P + np.array([-2.6 + .35 * t, 17.5 + .9 * t, -58.6])
    om = orca_material(fog, tint, echo("orca"))
    pods = []
    for i, (L, male, x0, y0, z0, vy, vx) in enumerate([(7.6, True, 4.6, 13.0, -59.4, 1.9, -.25), (6.2, False, -5.2, 9.5, -61.6, 2.3, .25),
                                                         (3.0, False, -3.4, 10.0, -60.7, 2.3, .2), (6.4, False, 1.5, 25, -56.8, 1.7, 0)]):
        a = Orca(f"p{i}", om, L, male, i * 1.4, .5 if L > 4 else .8, lod=int(y0 > 15 or L < 4))
        p0, v = np.array([x0, y0, z0]), np.array([vx, vy, .05])
        bake(a.o, lambda f, p0=p0, v=v, i=i: body_matrix(p0 + v * f / FPS + [0, 0, .25 * np.sin(f / FPS * .8 + i)], v + [0, 0, .2 * np.cos(f / FPS * .8 + i)]), n)
        pods.append(a)
    snow = Snow(fog, n=1500, s=.05)

    def update(f):
        t = f / FPS
        for i, p in enumerate(PULSES):
            dt = (f - p) / FPS
            set_value(f"R{i}", C_SONAR * dt if dt >= 0 else -100.0)
            set_value(f"A{i}", 0.0 if dt < 0 else float(np.exp(-dt * .42)))
        for a in pods:
            a.pose(t)
        P = fp(t)
        sch.pose(t, P, (fp(t + .04) - P) / .04 + np.array([0, .4, 0]))
        snow.pose(t, np.array(c.matrix_world.translation))
    return update, dict(samples=16, rays=None)


# ================================================================== 5  THE RISE
def rise(n):
    fog, tint, sea, gobo = open_water(RISE, .026, sun_e=6, amp=.46, seed=2, tile=13, soft=.7, bump=.20, sky=(.07, .27, .42), sun_gain=170)
    skin = orca_material(fog, tint)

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
    a = Orca("racer", skin, 7.4, True, 0, 1.15, .085)

    def ap(t):
        k = t / (n / FPS)
        return np.array([2.9 + 1.3 * k, 5.4 + 6.2 * k, -11.0 + 11.0 * k ** 1.1])
    bake(a.o, lambda f: body_matrix(ap(max(f / FPS, .05)), ap(max(f / FPS, .05) + .05) - ap(max(f / FPS, .05) - .05), .6 - .5 * f / n), n)
    b2 = Orca("racer2", skin, 6.0, False, 2, 1.1, .08)

    def bp(t):
        k = t / (n / FPS)
        return np.array([-3.4 - .8 * k, 8.4 + 7.5 * k, -10.5 + 9.3 * k ** 1.3])
    bake(b2.o, lambda f: body_matrix(bp(max(f / FPS, .05)), bp(max(f / FPS, .05) + .05) - bp(max(f / FPS, .05) - .05), -.4), n)
    r = np.random.default_rng(4)
    M = 1500
    bub = Blobs("bub", M, bubble_material(fog), 2)
    p0 = np.stack([r.normal(0, 2.6, M), r.uniform(0, 13, M), r.uniform(-17, 0, M)], 1)
    # trail behind the racer
    tr = r.uniform(-.8, 1.8, M // 2)
    off = r.normal(0, .42, (M // 2, 3))
    rad = .010 + .055 * r.power(.35, M)

    def update(f):
        t = f / FPS
        sea.pose(t, *c.matrix_world.translation[:2])
        gobo.pose(f)
        set_value("time", t * .8)
        a.pose(t); b2.pose(t)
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
    c = N.mix(N.m("MULTIPLY", N.step(.25, -.7, y), .6), c, (.16, .17, .30))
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
    det = N.m("ADD", N.noise(pos, 2.4, 5, .6, w=tm), N.m("MULTIPLY", N.noise(pos, .35, 4, .6, w=tm), 3.4))
    bm = N.bump(det, .5, N.m("DIVIDE", .16, N.m("ADD", 1, N.m("MULTIPLY", ln, .012))))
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
    g1, g2 = np.linspace(-1, 1, 760), np.linspace(0, 1, 240)
    A, B = cr.fbm(1024, 3.3, 14), cr.fbm(1024, 3.0, 15)
    gx, gy = np.meshgrid(g1 * 9000, 2600 + g2 * 5200, indexing="ij")
    big = cr.map_coordinates(A, [(gx * .10) % 1024, (gy * .10) % 1024], order=3, mode="wrap")
    rid = 1 - np.abs(cr.map_coordinates(B, [(gx * .17 + 77) % 1024, (gy * .17) % 1024], order=3, mode="wrap"))
    gap = 1 - .93 * np.exp(-((gx - 420) / 1150) ** 2)
    hz = (330 + 270 * big + 260 * rid) * smooth(0, .30, g2)[None] * (1 - .55 * g2[None]) * gap - 25
    hz += 90 * np.abs(big * rid) * smooth(.05, .3, g2)[None] * gap
    m, N = material("mountain")
    p = N.n("ShaderNodeNewGeometry", out="Position")
    nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
    nn_ = N.noise(p, .006, 9, .65)
    sn = N.m("MULTIPLY", N.step(.42, .62, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", nn_, .5), .5))), N.step(120, 300, N.m("ADD", N.xyz(p)[2], N.m("MULTIPLY", N.m("SUBTRACT", nn_, .5), 260))))
    col = N.mix(sn, N.mix(nn_, (.018, .022, .026), (.075, .070, .070)), (.82, .84, .90))
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .9, "Normal": N.bump(nn_, .9, 45)}), .00016))
    mo = mesh_obj("mountains", np.stack([gx, gy, hz], -1).reshape(-1, 3), grid_faces(760, 240), m)
    # ---- animals
    skin = orca_material(None, None, spec=.55)
    T = n / FPS

    def height(t):
        k = t / T
        return .15 + 4.9 * 4 * k * (1 - k)

    def cam(f):
        t = f / FPS; k = np.clip(t / T, 0, 1)
        pit = lerp(.52, -.02, smooth(0, .50, k)) - .62 * smooth(.62, 1.02, k)
        yaw = lerp(.02, .17, smooth(0, .55, k))
        roll = -.20 * np.sin(k * np.pi * .95) + .015 * np.sin(t * 6) * (1 - k)
        return look_matrix((0, 1.9 * t, height(t)), rel_dir(yaw, pit), roll)
    c = camera(cam, n, 21)
    bull = Orca("bull", skin, 7.6, True, 0, .35, .02)
    T0, TB = .55, 3.05                                  # leap start and duration (slow motion)
    org = np.array([3.4, 14.5, 0])

    def leap(t):
        k = (t - T0) / TB
        z = -4.4 + 9.6 * 4 * np.clip(k, -.3, 1.3) * (1 - np.clip(k, -.3, 1.3)) * .93
        return org + np.array([-4.6 * k, 1.0 * k, z])

    def bf(f):
        t = f / FPS; k = np.clip((t - T0) / TB, 0, 1)
        an = lerp(1.22, -.62, k ** 1.15)                  # nose up -> crashing down
        d = np.array([-np.cos(an), .22 * np.cos(an), np.sin(an)])
        return body_matrix(leap(t), d, lerp(-.2, 1.9, smooth(.1, .95, k)))
    bake(bull.o, bf, n)
    sis = Orca("sis", skin, 5.8, False, 1, .5, .05)

    def sf(f):
        t = f / FPS
        return body_matrix((-9.5 + 2.6 * t, 24 + .5 * t, -.75 + .75 * np.sin(t * 1.15)), (1, .2, .32 * np.cos(t * 1.15)), 0)
    bake(sis.o, sf, n)
    # ---- spray: ballistic droplets shed by the leaping bodies
    r = np.random.default_rng(8)
    m, N = material("spray")
    fr = N.n("ShaderNodeLayerWeight", {"Blend": .5}, out="Facing")
    pr = N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.72, .76, .80, 1), "Roughness": .18, "Specular IOR Level": .8})
    tr = N.n("ShaderNodeBsdfTranslucent", {"Color": (1, .95, .9, 1)})
    sh = N.n("ShaderNodeMixShader", {0: .62, 1: pr, 2: tr})
    output(N, N.n("ShaderNodeMixShader", {0: N.m("ADD", .30, N.m("MULTIPLY", fr, .55)), 1: N.n("ShaderNodeBsdfTransparent"), 2: sh}))
    G = 3.6                                               # gravity in slow motion
    M = 34000
    sp = Blobs("spray", M, m, 1)
    t0 = np.empty(M); P0 = np.empty((M, 3)); V0 = np.empty((M, 3))
    a = slice(0, 15000)                                    # crown thrown up at take-off
    na = 15000
    ph = r.uniform(0, 6.28, na); q = r.uniform(.3, 1, na)
    t0[a] = T0 + r.uniform(-.15, .75, na)
    P0[a] = org + np.stack([1.3 * np.cos(ph) * q - .3, 1.0 * np.sin(ph) * q, 0 * q], 1)
    V0[a] = np.stack([1.7 * np.cos(ph) * q - .4, 1.4 * np.sin(ph) * q, r.gamma(3.2, 1.05, na)], 1)
    b = slice(15000, 22500); nb = 7500                     # water streaming off the body in flight
    t0[b] = T0 + r.uniform(.15, TB * .8, nb)
    lp = np.array([leap(x) for x in t0[b]])
    lv = np.array([(leap(x + .02) - leap(x - .02)) / .04 for x in t0[b]])
    P0[b] = lp + r.normal(0, 1, (nb, 3)) * [1.3, .8, 1.2]
    V0[b] = lv * r.uniform(.25, .8, (nb, 1)) + r.normal(0, .35, (nb, 3))
    cc = slice(22500, 32000); nc = 9500                    # the crash
    TC = T0 + TB * .84
    ph = r.uniform(0, 6.28, nc)
    t0[cc] = TC + r.uniform(0, .5, nc)
    P0[cc] = org + [-5.0, .8, 0] + np.stack([2.4 * np.cos(ph), 1.2 * np.sin(ph), 0 * ph], 1)
    V0[cc] = np.stack([2.6 * np.cos(ph), 1.9 * np.sin(ph), r.gamma(3.0, 1.45, nc)], 1)
    dd = slice(32000, M); nd = M - 32000                   # our own exit: drops around the lens
    ph = r.uniform(0, 6.28, nd)
    t0[dd] = r.uniform(-.25, .45, nd)
    P0[dd] = np.stack([.9 * np.cos(ph), .9 * np.sin(ph) + 1.0, .2 + 0 * ph], 1)
    V0[dd] = np.stack([1.0 * np.cos(ph), 1.9 + 1.0 * np.sin(ph) + .5, r.uniform(2.2, 6.0, nd)], 1)
    size = .005 + .036 * r.power(.22, M)
    size[dd] = .003 + .016 * r.power(.35, nd)
    # ---- gulls
    m, N = material("gull")
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.55, .55, .58, 1), "Roughness": .8})))
    NG = 13
    gp = np.stack([r.uniform(-26, 24, NG), r.uniform(38, 75, NG), r.uniform(9, 24, NG)], 1)
    gph, gv = r.uniform(0, 6.28, NG), r.uniform(.8, 1.2, NG)
    xs = np.array([-1, -.72, -.42, -.10, .10, .42, .72, 1.0])
    ch = np.array([.02, .13, .19, .17, .17, .19, .13, .02])
    gF = np.concatenate([grid_faces(8, 2) + i * 22 for i in range(NG)] + [np.array([[16, 17, 18, 19], [16, 19, 21, 20]]) + i * 22 for i in range(NG)])
    gulls = mesh_obj("gulls", np.zeros((NG * 22, 3)), gF, m)

    def gpose(t):
        V = []
        for i in range(NG):
            fl = np.sin(t * 5.2 * gv[i] + gph[i]) * (.35 + .65 * (np.sin(t * .8 + gph[i]) > -.2))
            z = np.abs(xs) * .55 * fl + .20 * np.sin(np.abs(xs) * 3.0) - .15 * xs ** 2
            sw = -.22 * np.abs(xs) ** 1.5
            wing = np.stack([np.stack([xs, sw + ch, z], 1), np.stack([xs, sw - ch * .8, z], 1)], 1).reshape(-1, 3)
            body = np.array([[-.07, .30, .02], [.07, .30, .02], [.10, -.05, -.03], [-.10, -.05, -.03], [-.09, -.42, 0], [.09, -.42, 0]])
            v = np.concatenate([wing, body]) * .85
            an = .9 + .35 * np.sin(gph[i])
            R_ = np.array([[np.cos(an), np.sin(an), 0], [-np.sin(an), np.cos(an), 0], [0, 0, 1]])
            V.append(v @ R_.T + gp[i] + np.array([np.sin(an), np.cos(an), .05]) * 2.2 * t * gv[i])
        set_verts(gulls, np.concatenate(V))

    def update(f):
        t = f / FPS
        X, Y = c.matrix_world.translation[:2]

        def ex(x, y):
            d = np.hypot(x - org[0], y - org[1]); d2 = np.hypot(x - org[0] + 5.0, y - org[1] - .8)
            up = .9 * np.exp(-((t - T0 - .1) / .30) ** 2) * np.exp(-(d / 1.7) ** 2)
            tt = max(t - T0, 0)
            up = up + .22 * np.exp(-((d - 2.3 * tt - .8) / .8) ** 2) * np.exp(-tt * .6) * (tt > 0)
            t2 = max(t - TC, 0)
            up = up + .55 * np.exp(-((d2 - 3.0 * t2 - 1.0) / .8) ** 2) * np.exp(-t2) * (t2 > 0) - .5 * np.exp(-(d2 / 1.6) ** 2) * smooth(0, .3, t2) * np.exp(-t2)
            return up
        z = sea.pose(t * .55, X, Y, ex)
        x, y = sea.xy
        d = np.hypot(x - org[0], y - org[1]); d2 = np.hypot(x - org[0] + 5.0, y - org[1] - .8)
        d3 = np.hypot(x, y - .5)
        fo = .85 * smooth(T0 - .2, T0 + .3, t) * np.exp(-(d / (1.8 + 1.0 * max(t - T0, 0))) ** 2)
        fo += 1.0 * smooth(TC - .05, TC + .3, t) * np.exp(-(d2 / (2.2 + 1.8 * max(t - TC, 0))) ** 2)
        fo += .8 * np.exp(-(d3 / (2.2 + .8 * t)) ** 2)
        fo += .10 * smooth(.35, .75, z)
        set_attr(sea.o, "foam", fo)
        set_value("time", t * .45)
        k = np.clip((t - T0) / TB, 0, 1)
        bull.pose(t, pitch=lerp(.55, -.55, k), amp=.018)
        sis.pose(t)
        age = t - t0
        A_ = np.clip(age, 0, None)[:, None]
        drag = (1 - np.exp(-.55 * A_)) / .55
        P = P0 + V0 * drag; P[:, 2] -= .5 * G * age.clip(0) ** 2 * .82
        vel = V0 * np.exp(-.55 * A_); vel[:, 2] -= G * age.clip(0) * .82
        s = size * (age > 0) * (P[:, 2] > -.1) * smooth(0, .12, age)
        cp = np.array(c.matrix_world.translation)
        s *= smooth(.25, .7, np.linalg.norm(P - cp, axis=1))
        sp.pose(P, s, vel * .016)
        gpose(t)
    return update, dict(samples=24, rays=None)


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
    M, K = 3600, 700                                     # the K largest are finely tessellated
    bm = bubble_material(fog)
    bub, bub2 = Blobs("bub", K, bm, 3), Blobs("bub2", M - K, bm, 2)
    e = r.normal(size=(M, 3)) * [1.8, 1.5, 1.0]
    q0 = np.array([0, 2.4, -1.6]) + e
    v0 = e * r.uniform(.4, 1.4, (M, 1)) + np.array([0, 2.4, -1.4])
    rad = np.sort(.008 + .048 * r.power(.28, M))[::-1]
    snow = Snow(fog, n=2000)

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


BUILD = dict(eye=eye, pod=pod, kelp=kelp, sonar=sonar, rise=rise, breach=breach, plunge=plunge)

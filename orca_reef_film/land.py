"""Open country in the light of a low or a high sun: sky, haze, ground, grass, trees, far hills."""
import bpy
from mathutils import Matrix
import numpy as np
from scipy.ndimage import map_coordinates
from common import *
from ocean import world, sun_light
from creatures import fbm
from creature import Strands

# sun direction, sun colour + strength, sky at the horizon / above / away from the sun, glow, haze colour away / towards the sun
GOLD = dict(sun=(.55, .80, .20), sunc=(1.0, .62, .33), power=5.5, hor=(1.05, .55, .25), up=(.10, .20, .42), away=(.20, .23, .34), glow=(1.0, .55, .22), haze=((.34, .32, .38), (1.15, .66, .32)))
DAY = dict(sun=(.45, .50, .74), sunc=(1.0, .94, .84), power=5.0, hor=(.60, .74, .90), up=(.10, .24, .60), away=(.30, .48, .78), glow=(1.0, .92, .78), haze=((.50, .62, .76), (.85, .84, .78)))
COLD = dict(sun=(-.6, .75, .16), sunc=(1.0, .72, .52), power=3.6, hor=(.95, .66, .55), up=(.13, .22, .42), away=(.28, .32, .46), glow=(1.0, .66, .42), haze=((.42, .46, .56), (.95, .72, .58)))


def open_land(pal=GOLD, haze_k=.0016, clouds=.5, fill=.6):
    """Sky, sun and skylight. Returns haze(N, shader): use it as `fog` on every material."""
    sun = np.array(pal["sun"], float); sun /= np.linalg.norm(sun)

    def sky(N, d):
        x, y, z = N.xyz(d)
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(sun)), 0)
        c = N.mix(N.step(-.02, .55, z), N.mix(N.m("POWER", dt, 2), pal["away"], pal["hor"]), pal["up"])
        zz = N.m("ADD", N.m("MAXIMUM", z, 0.0), .13)
        p = N.n("ShaderNodeCombineXYZ", {0: N.m("DIVIDE", x, zz), 1: N.m("DIVIDE", y, zz), 2: 3.0})
        cl = N.noise(N.v("MULTIPLY", p, (.55, 1.1, 1)), .7, 9, .60)
        lit = N.mix(N.m("POWER", dt, 4), tuple(1.5 * q for q in pal["away"]), tuple(1.9 * q for q in pal["hor"]))
        c = N.mix(N.m("MULTIPLY", N.m("MULTIPLY", N.step(.66 - .3 * clouds, .80 - .15 * clouds, cl), N.step(.01, .12, z)), .8), c, lit)
        g = N.m("ADD", N.m("MULTIPLY", N.m("POWER", dt, 14), .5), N.m("MULTIPLY", N.m("POWER", dt, 260), 2.6))
        c = N.v("ADD", c, N.v("SCALE", pal["glow"], scale=g))
        seen = N.m("SUBTRACT", 1, N.n("ShaderNodeLightPath", out="Is Diffuse Ray"))
        return N.v("ADD", c, N.v("SCALE", pal["sunc"], scale=N.m("MULTIPLY", N.m("MULTIPLY", N.step(.99960, .99980, dt), 45), seen)))
    world(sky)
    sun_light(pal["power"], pal["sunc"], .010, sun)
    sun_light(fill, tuple(np.array(pal["up"]) / max(pal["up"])), 1.5, (-sun[0] * .6, -sun[1] * .6, .8))

    def haze(N, sh, k=haze_k):
        ln = N.n("ShaderNodeLightPath", out="Ray Length")
        f = N.m("SUBTRACT", 1, N.m("EXPONENT", N.m("MULTIPLY", ln, -k)))
        d = N.v("SCALE", N.n("ShaderNodeNewGeometry", out="Incoming"), scale=-1)
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(sun)), 0)
        return N.n("ShaderNodeMixShader", {0: f, 1: sh, 2: N.emit(N.mix(N.m("POWER", dt, 5), *pal["haze"]))})
    haze.sun = sun
    return haze


class Ground:
    """Rolling ground. height(x, y) works everywhere; `flat` keeps a lane near a path level."""

    def __init__(self, haze, size=400, amp=2.2, wave=90, rough=.05, seed=1, lane=None, cols=((.035, .026, .014), (.10, .075, .040)), res=900):
        self.A, self.B = fbm(512, 3.2, seed), fbm(512, 2.3, seed + 1)
        self.amp, self.wave, self.rough, self.lane = amp, wave, rough, lane
        g = np.linspace(-1, 1, res); g = np.sign(g) * np.abs(g) ** 2.6 * size             # fine near the origin
        x, y = np.meshgrid(g, g, indexing="ij")
        m, N = material("ground")
        p = N.n("ShaderNodeNewGeometry", out="Position")
        a, b = N.noise(p, .7, 8, .65), N.noise(p, 9, 8, .7)
        c = N.mix(N.step(.3, .7, N.m("ADD", N.m("MULTIPLY", a, .5), N.m("MULTIPLY", b, .5))), *cols)
        output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .95, "Specular IOR Level": .1, "Normal": N.bump(b, .9, .05)})))
        self.o = mesh_obj("ground", np.stack([x, y, self.height(x, y)], -1).reshape(-1, 3), grid_faces(res, res), m)

    def height(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        s = lambda T, w: map_coordinates(T, [np.atleast_1d(x / w * 64) % 512, np.atleast_1d(y / w * 64) % 512], order=1, mode="grid-wrap").reshape(x.shape)
        h = self.amp * s(self.A, self.wave)
        k = 1.0 if self.lane is None else smooth(1.0, 14.0, np.abs(x - self.lane(y)))      # level where feet must land
        return h * k + self.rough * s(self.B, 9.0) * (.15 + .85 * k)


class Grass:
    """Blades standing on `ground` within `area` = (x0, x1, y0, y1), bending in the wind."""

    def __init__(self, haze, ground, area, count=120000, height=.35, width=.0022, cols=((.05, .07, .015), (.24, .20, .06)), keep=None, seed=0, K=4):
        r = np.random.default_rng(seed)
        x, y = r.uniform(area[0], area[1], count), r.uniform(area[2], area[3], count)
        clump = map_coordinates(fbm(512, 2.0, seed + 5), [(x * 22) % 512, (y * 22) % 512], order=1, mode="grid-wrap")
        ok = r.uniform(size=count) < smooth(-1.6, .5, clump)
        if keep is not None:
            ok &= keep(x, y)
        x, y, clump = x[ok], y[ok], clump[ok]
        n = len(x)
        self.h = height * r.uniform(.45, 1.15, n) * (1 + .25 * np.clip(clump, -1, 1.5))
        a = r.uniform(0, 6.28, n)
        self.lean = np.stack([np.cos(a), np.sin(a)], 1) * r.uniform(.05, .55, (n, 1))
        self.root = np.stack([x, y, ground.height(x, y) - .01], 1); self.ph = r.uniform(0, 1.2, n)
        m, N = material("grass")
        k, tip = N.attr("rnd"), N.n("ShaderNodeHairInfo", out="Intercept")
        c = N.mix(N.m("ADD", N.m("MULTIPLY", k, .7), N.m("MULTIPLY", tip, .3)), *cols)
        c = N.mix(tip, N.mix(1, c, (.35, .35, .35), "MULTIPLY"), c)
        sh = N.n("ShaderNodeMixShader", {0: .5, 1: N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .6, "Specular IOR Level": .2}), 2: N.n("ShaderNodeBsdfTranslucent", {"Color": N.mix(1, c, (1.7, 1.6, 1.0), "MULTIPLY")})})
        output(N, haze(N, sh))
        self.s = Strands("grass", n, K, width * r.uniform(.6, 1.4, n), m, .1)
        self.s.attr("rnd", r.uniform(0, 1, n)); self.q = np.linspace(0, 1, K)[None, :]
        self.pose(0)

    def pose(self, t, wind=(.8, .3), push=None):
        """push = (x, y, radius): an animal parting the grass."""
        x, y = self.root[:, 0], self.root[:, 1]
        g = .16 + .16 * np.sin(x * .45 + y * .30 - t * 2.1) + .05 * np.sin(t * 7 + self.ph * 9)
        L = self.lean + np.asarray(wind)[None] * g[:, None]
        if push is not None:
            d = self.root[:, :2] - np.asarray(push[:2]); e = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
            L = L + d / e * 1.8 * np.exp(-(e / push[2]) ** 2)
        s = np.linalg.norm(L, axis=1, keepdims=True)
        up = 1 / np.sqrt(1 + (s * self.q) ** 2)                                          # keep the length while bending
        P = np.empty((len(x), self.q.shape[1], 3))
        P[..., :2] = self.root[:, None, :2] + L[:, None] * (self.h[:, None] * self.q ** 1.8)[..., None]
        P[..., 2] = self.root[:, 2:3] + self.h[:, None] * self.q * up
        self.s.set(P)


def conifers(haze, ground, places, seed=0, height=(9, 17), kinds=3, needles=26000, cols=((.010, .020, .009), (.045, .065, .022))):
    """Spruces at places [(x, y), ...]; a few trees are modelled and instanced."""
    r = np.random.default_rng(seed)
    m, N = material("needles")
    c = N.mix(N.attr("rnd"), *cols)
    output(N, haze(N, N.n("ShaderNodeMixShader", {0: .3, 1: N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .7, "Specular IOR Level": .15}), 2: N.n("ShaderNodeBsdfTranslucent", {"Color": c})})))
    b, N = material("bark")
    p = N.n("ShaderNodeTexCoord", out="Object")
    v = N.noise(N.v("MULTIPLY", p, (14, 14, 2)), 6, 6, .7)
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": N.mix(v, (.018, .013, .010), (.11, .085, .065)), "Roughness": .95, "Normal": N.bump(v, 1.0, .01)})))
    protos = []
    for k in range(kinds):                                                              # a unit-height tree
        a = np.linspace(0, 2 * np.pi, 10, endpoint=False); z = np.linspace(0, 1, 12)
        V = np.stack([np.cos(a)[None] * (.016 * (1 - z) + .001)[:, None], np.sin(a)[None] * (.016 * (1 - z) + .001)[:, None], np.repeat(z[:, None], 10, 1)], -1)
        trunk = mesh_obj("trunk", V.reshape(-1, 3), grid_faces(12, 10, True), b)
        nb = 230
        h = np.sort(r.uniform(.10, .985, nb)); an = np.arange(nb) * 2.4 + r.uniform(-.4, .4, nb)
        ln = (.19 * (1 - h) ** .8 + .012) * r.uniform(.7, 1.15, nb); dr = r.uniform(-.55, -.15, nb) * (1 - h) + .35 * h
        i = r.integers(0, nb, needles); s = r.uniform(.10, 1, needles) ** .8
        d = np.stack([np.cos(an[i]), np.sin(an[i]), dr[i] * (.5 + s)], 1)
        side = np.stack([-np.sin(an[i]), np.cos(an[i]), 0 * s], 1) * r.choice([-1, 1], needles)[:, None]
        root = np.array([0, 0, 1.0]) * h[i, None] + d * (ln[i] * s)[:, None]
        out = side * r.uniform(.3, 1, (needles, 1)) + d * .8 + np.array([0, 0, -1.0]) * r.uniform(.0, .8, (needles, 1))
        w = Strands("needles", needles + nb, 3, np.concatenate([np.full(needles, .0011), np.full(nb, .0016)]), m, .3)
        q = np.array([0, .5, 1.0])[None, :, None]
        db = np.stack([np.cos(an), np.sin(an), dr], 1)
        w.set(np.concatenate([root[:, None] + out[:, None] * q * (.020 * (1.2 - s) * (1.05 - h[i]) ** .5)[:, None, None], (np.array([0, 0, 1.0]) * h[:, None])[:, None] + db[:, None] * q * ln[:, None, None]]))
        w.attr("rnd", r.uniform(0, 1, needles + nb))
        protos.append((trunk, w.o))
    used = set()
    for x, y in places:
        k = int(r.integers(kinds)); H, a = r.uniform(*height), r.uniform(0, 6.28)
        for o in protos[k]:
            e = o if k not in used else link(bpy.data.objects.new(o.name, o.data))
            e.matrix_world = Matrix.Translation((x, y, float(ground.height(x, y)) - .1)) @ Matrix.Rotation(a, 4, "Z") @ Matrix.Diagonal((H, H, H, 1))
        used.add(k)
    for k, pr in enumerate(protos):
        if k not in used:
            for o in pr:
                bpy.data.objects.remove(o)


def hills(haze, dist=2600, height=420, seed=4, snow=1.0, col=((.018, .024, .020), (.07, .07, .06)), gap=0.0, k=.00035):
    """A ring of mountains on the horizon in the +Y half; snow 0..1; gap = x position of an opening."""
    g1, g2 = np.linspace(-1, 1, 1000), np.linspace(0, 1, 200)
    x, y = np.meshgrid(g1 * dist * 4.5, dist * (1 + 1.8 * g2), indexing="ij")
    A, B = fbm(1024, 3.3, seed), fbm(1024, 2.9, seed + 1)
    s = 260 / dist
    big = map_coordinates(A, [(x * s) % 1024, (y * s) % 1024], order=1, mode="grid-wrap")
    rid = 1 - np.abs(map_coordinates(B, [(x * s * .8 + 77) % 1024, (y * s * .8) % 1024], order=1, mode="grid-wrap"))
    z = height * (.55 + .40 * big + .45 * rid) * smooth(0, .3, g2)[None] * (1 - .5 * g2[None])
    z *= 1 - .8 * np.exp(-((x - gap * dist) / (.45 * dist)) ** 2)
    m, N = material("hills")
    p = N.n("ShaderNodeNewGeometry", out="Position"); nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
    v = N.noise(p, 15 / dist, 9, .65)
    w = N.m("MULTIPLY", N.m("MULTIPLY", N.step(.42, .62, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", v, .5), .5))), N.step(.35 * height, .8 * height, N.xyz(p)[2])), snow)
    output(N, haze(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": N.mix(w, N.mix(v, *col), (.55, .57, .62)), "Roughness": .95, "Normal": N.bump(v, .9, height / 9)}), k))
    return mesh_obj("hills", np.stack([x, y, z - .06 * height], -1).reshape(-1, 3), grid_faces(1000, 200), m)

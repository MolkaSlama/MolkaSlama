"""Water: real ray-traced caustics, wave surface, depth fog, sky, particles."""
import os
import bpy
import numpy as np
from common import *

SUN = np.array([.22, .62, .75]); SUN = SUN / np.linalg.norm(SUN)   # direction TOWARDS the sun (under water)
CN, CF = 512, 96                                                     # caustic tile, looping frames (4 s)


# ------------------------------------------------------------------ caustics
def caustics():
    """Refract a grid of photons through an animated periodic wave field and
    count where they land: genuine caustics, tileable in space and time."""
    path = os.path.join(OUT, "caustics.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(3)
    waves = []
    for _ in range(46):
        k = rng.integers(-7, 8, 2)
        m = np.hypot(*k)
        if m < 1.4:
            continue
        waves.append((k[0], k[1], rng.uniform(0, 2 * np.pi), max(1, round(m ** .5 * 1.0)) * rng.choice([1, 1, -1]), m ** -1.55))
    M = 1400
    g = (np.arange(M) + .5) / M
    X, Y = np.meshgrid(g, g, indexing="ij")
    out = np.empty((CF, CN, CN), np.float16)
    from scipy.ndimage import gaussian_filter
    for f in range(CF):
        gx = np.zeros_like(X); gy = np.zeros_like(X)
        for kx, ky, p, w, a in waves:
            s = np.sin(2 * np.pi * (kx * X + ky * Y - w * f / CF) + p) * a
            gx += s * kx; gy += s * ky
        d = .0135
        ix = ((X + d * gx) % 1 * CN); iy = ((Y + d * gy) % 1 * CN)
        x0, y0 = ix.astype(int) % CN, iy.astype(int) % CN
        h = np.bincount((x0 * CN + y0).ravel(), minlength=CN * CN).reshape(CN, CN) * (CN / M) ** 2
        out[f] = gaussian_filter(h, 1.1, mode="wrap")
    np.save(path, out)
    return np.load(path, mmap_mode="r")


class Gobo:
    """Invisible sheet just under the surface that filters the sun light through
    the caustic pattern, so every object receives it with correct shadows."""

    def __init__(self, z=-.25, size=260, tile=4.6, contrast=1.0, ice=False):
        self.c = caustics()
        self.img = bpy.data.images.new("caustic", CN, CN, float_buffer=True, is_data=True)
        if ice:
            op = ice_field()[0]
            im = bpy.data.images.new("ice", *op.shape, float_buffer=True, is_data=True)
            px = np.ones((*op.shape, 4), np.float32); px[..., :3] = op.T[..., None]   # image rows run along y
            im.pixels.foreach_set(px.ravel()); im.update()
        m, N = material("gobo")
        p = N.n("ShaderNodeNewGeometry", out="Position")
        def tex(scale, rot):
            mp = N.n("ShaderNodeMapping", {"Vector": p, "Scale": (1 / scale,) * 3, "Rotation": (0, 0, rot)})
            nd = N.n("ShaderNodeTexImage", {"Vector": mp}, out=None, image=self.img)
            return nd.outputs[0]
        a, b = tex(tile, .3), tex(tile * 1.9, 1.7)
        s = N.m("ADD", N.m("MULTIPLY", a, .65), N.m("MULTIPLY", b, .35))
        s = N.m("MULTIPLY", N.m("POWER", s, 1.55 * contrast), .21)
        s = N.m("MINIMUM", s, 1.0)
        if ice:
            mp = N.n("ShaderNodeMapping", {"Vector": p, "Scale": (1 / ICE_TILE,) * 3})
            s = N.m("MULTIPLY", s, N.m("ADD", .02, N.n("ShaderNodeTexImage", {"Vector": mp}, out=None, image=im).outputs[0]))
        output(N, N.n("ShaderNodeBsdfTransparent", {"Color": s}))
        q = size
        o = mesh_obj("gobo", np.array([[-q, -q, z], [q, -q, z], [q, q, z], [-q, q, z]], float), np.array([[0, 1, 2, 3]]), m)
        for k in ("camera", "diffuse", "glossy", "transmission", "volume_scatter"):
            setattr(o, "visible_" + k, False)
        self.o = o

    def pose(self, frame):
        a = np.asarray(self.c[int(frame) % CF], np.float32)
        px = np.ones((CN, CN, 4), np.float32)
        px[..., :3] = a[..., None]
        self.img.pixels.foreach_set(px.ravel())
        self.img.update()


# ------------------------------------------------------------------ sea ice
ICE_TILE = 46.0


def ice_field(n=1024):
    """Periodic pack ice: returns (openness 0..1, thickness in metres), n x n
    samples of an ICE_TILE metre tile. Floes are warped Voronoi cells."""
    path = os.path.join(OUT, "ice.npy")
    if os.path.exists(path):
        return np.load(path)
    from scipy.spatial import cKDTree
    from creatures import fbm
    os.makedirs(OUT, exist_ok=True)
    r = np.random.default_rng(17)
    c = r.uniform(0, 1, (34, 2))
    tiles = np.concatenate([c + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    g = (np.arange(n) + .5) / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    w1, w2, w3 = fbm(n, 3.0, 61), fbm(n, 3.0, 62), fbm(n, 2.5, 63)
    d, i = cKDTree(tiles).query(np.stack([X + .011 * w1, Y + .011 * w2], -1), k=2)
    i %= len(c)
    edge = (d[..., 1] - d[..., 0]) * ICE_TILE * .5                # metres to the floe edge
    a, b = np.minimum(i[..., 0], i[..., 1]), np.maximum(i[..., 0], i[..., 1])
    pair = np.modf(np.sin(a * 12.9898 + b * 78.233) * 43758.5453)[0]
    width = np.where(np.abs(pair) > .52, .10 + 1.0 * (np.abs(pair) - .52), .03)   # some leads are wide, most are hairlines
    op = 1 - smooth(width, width + .14, edge)
    base = r.uniform(.8, 2.0, len(c))[i[..., 0]]
    th = (base + .32 * w3 + .16 * np.abs(w1)) * smooth(0, 1.1, edge + .25) + .12
    out = np.stack([op, np.clip(th, .1, 4)]).astype(np.float32)
    np.save(path, out)
    return out


# ------------------------------------------------------------------ waves
class Waves:
    """Sum of Gerstner waves on a polar grid that follows the camera, so the
    mesh is centimetre-fine nearby and still reaches the horizon."""

    def __init__(self, mat, wind=.7, amp=.35, seed=1, far=4000, segs=420, rings=300, lmin=.35, lmax=28, dirn=.6, spread=.7, near=.15):
        rng = np.random.default_rng(seed)
        n = 72
        self.lam = np.geomspace(lmin, lmax, n) * rng.uniform(.9, 1.1, n)
        self.k = 2 * np.pi / self.lam
        th = dirn + rng.normal(0, spread, n)
        self.dx, self.dy = np.cos(th), np.sin(th)
        a = self.lam ** 1.05
        self.a = a / np.sqrt((a ** 2).sum() / 2) * amp
        self.w = np.sqrt(9.81 * self.k)
        self.p = rng.uniform(0, 2 * np.pi, n)
        r = np.concatenate([[0.001], np.geomspace(near, far, rings - 1)])
        an = np.linspace(0, 2 * np.pi, segs, endpoint=False)
        self.gx, self.gy = (np.outer(r, f(an)).ravel() for f in (np.cos, np.sin))
        self.sp = np.repeat(np.maximum(np.gradient(r), r * 2 * np.pi / segs), segs)
        self.r = np.repeat(r, segs)
        self.o = mesh_obj("sea", np.stack([self.gx, self.gy, 0 * self.gx], 1), grid_faces(rings, segs, True), mat)
        self.o.visible_shadow = False
        self.o.visible_diffuse = False

    def field(self, x, y, t, spacing=None, chop=.8):
        x, y = np.asarray(x, float), np.asarray(y, float)
        Z = np.zeros_like(x); DX = np.zeros_like(x); DY = np.zeros_like(x)
        for l, k, dx, dy, a, w, p in zip(self.lam, self.k, self.dx, self.dy, self.a, self.w, self.p):
            m = 1 if spacing is None else smooth(2.2, 4.5, l / spacing)
            if spacing is not None and not m.any():
                continue
            ph = k * (dx * x + dy * y) - w * t + p
            Z += a * m * np.cos(ph)
            s = a * m * np.sin(ph) * chop
            DX -= s * dx; DY -= s * dy
        return DX, DY, Z

    def pose(self, t, cx, cy, extra=None):
        x, y = self.gx + cx, self.gy + cy
        DX, DY, Z = self.field(x, y, t, self.sp)
        if extra is not None:
            Z = Z + extra(x, y)
        self.xy = (x, y)
        set_verts(self.o, np.stack([x + DX, y + DY, Z], 1))
        return Z


# ------------------------------------------------------------------ water look
def water_groups(pal, k=.045, sun=SUN):
    """Create the 'direction -> water colour' and 'fog' node groups.
    pal: dict(down, mid, up, glow) linear RGB.  Returns (fog, tint, wcol)."""
    g = bpy.data.node_groups.new("WaterColor", "ShaderNodeTree")
    g.interface.new_socket("Dir", in_out="INPUT", socket_type="NodeSocketVector")
    g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    N = Nodes(g)
    d = N.n("NodeGroupInput")
    z = N.xyz(d)[2]
    c = N.mix(N.step(-.75, .05, z), pal["down"], pal["mid"])
    c = N.mix(N.step(-.05, .95, z), c, pal["up"])
    dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(sun)), 0)
    gl = N.m("ADD", N.m("MULTIPLY", N.m("POWER", dt, 5), .45), N.m("MULTIPLY", N.m("POWER", dt, 26), .9))
    c = N.v("ADD", c, N.v("SCALE", N.n("ShaderNodeCombineXYZ", dict(zip("XYZ", pal["glow"]))), scale=gl))
    c = N.v("SCALE", c, scale=N.value("wlight", 1.0))
    N.n("NodeGroupOutput", {0: c}, out=None)

    f = bpy.data.node_groups.new("Fog", "ShaderNodeTree")
    f.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    f.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    N = Nodes(f)
    inp = N.n("NodeGroupInput")
    ln = N.n("ShaderNodeLightPath", out="Ray Length")
    fac = N.m("SUBTRACT", 1, N.m("EXPONENT", N.m("MULTIPLY", ln, N.m("MULTIPLY", N.value("fogk", k), -1))))
    dr = N.v("SCALE", N.n("ShaderNodeNewGeometry", out="Incoming"), scale=-1)
    wc = N.n("ShaderNodeGroup", {}, out=None, node_tree=g)
    N.set(wc.inputs[0], dr)
    N.n("NodeGroupOutput", {0: N.n("ShaderNodeMixShader", {0: fac, 1: inp, 2: N.emit(wc.outputs[0])})}, out=None)

    def fog(N, sh):
        nd = N.n("ShaderNodeGroup", {}, out=None, node_tree=f)
        N.set(nd.inputs[0], sh)
        return nd.outputs[0]

    def tint(N, col):
        """Red light dies first: colour-dependent absorption along the view ray."""
        ln = N.n("ShaderNodeLightPath", out="Ray Length")
        e = [N.m("EXPONENT", N.m("MULTIPLY", N.m("ADD", ln, 3.0), -q)) for q in (.044, .013, .010)]
        return N.mix(1.0, col, N.n("ShaderNodeCombineColor", dict(zip(("Red", "Green", "Blue"), e))), "MULTIPLY")

    def wcol(N, d):
        nd = N.n("ShaderNodeGroup", {}, out=None, node_tree=g)
        N.set(nd.inputs[0], d)
        return nd.outputs[0]
    return fog, tint, wcol


def world(build):
    w = bpy.data.worlds.new("world")
    bpy.context.scene.world = w
    w.use_nodes = True
    w.node_tree.nodes.clear()
    N = Nodes(w.node_tree)
    d = N.n("ShaderNodeTexCoord", out="Generated")
    N.n("ShaderNodeOutputWorld", {"Surface": N.n("ShaderNodeBackground", {"Color": build(N, d)})}, out=None)
    return w


def under_world(wcol, sky=(.26, .58, .70), sun_gain=60, sun=SUN):
    """Sky for rays refracted out through the surface, water for all the others."""
    # direction of the sun in air (undo Snell refraction)
    h = np.array([sun[0], sun[1]]) * 1.33
    sa = np.array([*h, np.sqrt(max(.02, 1 - (h ** 2).sum()))]); sa /= np.linalg.norm(sa)

    def b(N, d):
        water = wcol(N, d)
        z = N.xyz(d)[2]
        # clear sky: brighter towards the horizon and around the sun
        s = N.mix(N.m("POWER", N.m("SUBTRACT", 1, N.m("MAXIMUM", z, 0), clamp=True), 3), sky, tuple(1.1 * x + .12 for x in sky))
        dt = N.m("MAXIMUM", N.v("DOT_PRODUCT", d, tuple(sa)), 0)
        g = N.m("ADD", N.m("MULTIPLY", N.m("POWER", dt, 900), sun_gain), N.m("MULTIPLY", N.m("POWER", dt, 24), 2.2))
        s = N.v("ADD", s, N.v("SCALE", (1.0, .93, .78), scale=g))
        s = N.v("SCALE", s, scale=N.value("skyl", 1.0))
        tr = N.n("ShaderNodeLightPath", out="Is Transmission Ray")
        f = N.m("MULTIPLY", tr, N.m("GREATER_THAN", z, 0.0))
        return N.mix(f, water, s)
    return world(b)


def surface_from_below(fog, bump=.55):
    """The real interface: refracts the sky inside Snell's window and mirrors
    the deep outside it. Ripples from half a metre down to a few centimetres."""
    m, N = material("surface_below")
    p = N.n("ShaderNodeNewGeometry", out="Position")
    tm = N.value("time")
    q = N.v("MULTIPLY", p, (1, 1.7, 1))
    # smooth crests, no fractal fuzz: |noise| folds look like capillary waves
    r1 = N.noise(N.n("ShaderNodeMapping", {"Vector": q, "Rotation": (0, 0, .5)}), 1.7, 2, .45, w=tm)
    r2 = N.noise(N.n("ShaderNodeMapping", {"Vector": q, "Rotation": (0, 0, -.6)}), 4.6, 2, .45, w=N.m("MULTIPLY", tm, 1.7))
    ln = N.n("ShaderNodeLightPath", out="Ray Length")
    fade = N.m("DIVIDE", 1, N.m("ADD", 1, N.m("MULTIPLY", ln, .035)))
    h = N.m("ADD", N.m("MULTIPLY", r1, .26), N.m("MULTIPLY", N.m("MULTIPLY", r2, .075), fade))
    b = N.bump(h, 1.0, bump)
    g = N.n("ShaderNodeBsdfGlass", {"Color": (.95, .985, 1, 1), "Roughness": 0.0, "IOR": 1.333, "Normal": b})
    output(N, fog(N, g))
    return m


def sun_light(strength, color=(1, .96, .86), angle=.006, sun=SUN):
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.color, l.angle = strength, color, angle
    o = link(bpy.data.objects.new("sun", l))
    o.rotation_euler = Vector(sun).to_track_quat("Z", "Y").to_euler()
    return o


# ------------------------------------------------------------------ particles
_ICO = None


def ico(sub=1):
    global _ICO
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1)
    o = bpy.context.object
    v = get_verts(o); f = np.array([p.vertices[:] for p in o.data.polygons])
    bpy.data.objects.remove(o)
    return v, f


class Blobs:
    """A cloud of many small spheres in one mesh, moved with numpy."""

    def __init__(self, name, n, mat, sub=1):
        self.v, f = ico(sub)
        k = len(self.v)
        F = (f[None] + np.arange(n)[:, None, None] * k).reshape(-1, 3)
        self.n = n
        self.o = mesh_obj(name, np.zeros((n * k, 3)) - 1e4, F, mat)
        self.o.visible_shadow = False

    def pose(self, p, r, stretch=None):
        """stretch: per-particle velocity-like vectors that elongate the blob."""
        V = self.v[None] * np.asarray(r).reshape(-1, 1, 1)
        if stretch is not None:
            V = V + (self.v @ np.eye(3))[None] * 0 + np.einsum("ij,kj->ik", stretch / (np.linalg.norm(stretch, axis=1, keepdims=True) + 1e-6), self.v)[..., None] * stretch[:, None, :]
        set_verts(self.o, (V + np.asarray(p)[:, None, :]).reshape(-1, 3))


def snow_material(fog, col=(.55, .8, .85), s=.8):
    m, N = material("snow")
    output(N, fog(N, N.n("ShaderNodeMixShader", {0: .6, 1: N.n("ShaderNodeBsdfTransparent"), 2: N.emit(col, s)})))
    return m


class Snow:
    """Marine snow: endless box of drifting specks wrapped around the camera."""

    def __init__(self, fog, n=6500, box=9.0, seed=5, rmin=.0007, rmax=.0026, s=.42):
        r = np.random.default_rng(seed)
        self.p, self.box = r.uniform(0, box, (n, 3)), box
        self.r = rmin + (rmax - rmin) * r.power(.35, n)
        self.ph = r.uniform(0, 6.28, (n, 3))
        self.b = Blobs("snow", n, snow_material(fog, s=s))

    def pose(self, t, cam):
        p = self.p + np.array([.05, 0, -.04]) * t + .03 * np.sin(self.ph + t * .8)
        q = (p - cam) % self.box - self.box / 2
        d = np.linalg.norm(q, axis=1)
        r = self.r * smooth(.35, .9, d) * smooth(self.box / 2, self.box / 2 - 1, np.abs(q).max(1))
        self.b.pose(q + cam, r * (1 + d * .12))


def bubble_material(fog):
    m, N = material("bubble")
    fr = N.n("ShaderNodeLayerWeight", {"Blend": .32}, out="Facing")
    gl = N.n("ShaderNodeBsdfGlossy", {"Color": (.85, .97, 1, 1), "Roughness": .03})
    rim = N.n("ShaderNodeAddShader", {0: gl, 1: N.emit((.45, .85, 1), N.m("MULTIPLY", N.value("wl2", 1.0), .55))})
    sh = N.n("ShaderNodeMixShader", {0: N.m("ADD", N.m("POWER", fr, 1.8), .06), 1: N.n("ShaderNodeBsdfTransparent"), 2: rim})
    output(N, fog(N, sh))
    return m

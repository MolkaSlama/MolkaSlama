"""Build, paint, fur and animate any animal from a short spec (see examples/).

A spec is a python module or class with
  BONES   name -> (parent or None, head xyz, tail xyz, radius)   metres, +X forward, +Z up,
          left side is +Y; names of paired bones end in .L / .R
  parts() -> list of closed (verts, faces) pieces made with tube(), blade(), ball(), mirror()
  paint(P, N) -> dict of 0..1 masks per vertex, used by coat_material()
  EYES    dict(bone, pos, dir, r, open=(half width, half height in degrees)) for the left eye
optional: VOXEL (skin resolution, m), RELAX (smoothing passes), sculpt(P, N) -> new P, HAIR(P, N) -> (length, comb vectors)
"""
import types
import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from common import *


# ================================================================== geometry pieces
def _cap(V, rows, n):
    F = [grid_faces(rows, n, True)]
    c0, c1, j, b = len(V), len(V) + 1, np.arange(n), (rows - 1) * n
    V = np.concatenate([V, V[:n].mean(0)[None], V[-n:].mean(0)[None]])
    F += [np.stack([np.full(n, c0), (j + 1) % n, j], 1), np.stack([np.full(n, c1), b + j, b + (j + 1) % n], 1)]
    return V, F


def tube(pts, rw, rh=None, n=40, rows=60, ref=(0, 1, 0)):
    """Smooth limb or trunk through pts. rw = half width along `ref`, rh = half height."""
    pts = np.asarray(pts, float); rh = rw if rh is None else rh
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); s /= s[-1]
    q = (1 - np.cos(np.linspace(0, np.pi, rows))) / 2                     # denser at both ends
    c, w, h = (PchipInterpolator(s, np.asarray(x, float))(q) for x in (pts, rw, rh))
    t = np.gradient(c, q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.asarray(ref, float) - t * (t @ np.asarray(ref, float))[:, None]; a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(t, a)
    k = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = c[:, None] + a[:, None] * (np.cos(k)[None] * w[:, None])[..., None] + b[:, None] * (np.sin(k)[None] * h[:, None])[..., None]
    return _cap(V.reshape(-1, 3), rows, n)


def blade(root, tip, chord, lead, trail, thick, bow=(0, 0, 0), n=28, rows=40):
    """Fin, flipper, wing or ear: from root to tip, `chord` points to the leading edge.
    lead / trail: distances in front of / behind the axis, at equal steps root -> tip."""
    root, tip, chord, bow = (np.asarray(x, float) for x in (root, tip, chord, bow))
    ax = (tip - root) / np.linalg.norm(tip - root)
    chord = chord - ax * (chord @ ax); chord /= np.linalg.norm(chord)
    nr = np.cross(ax, chord)
    s = np.linspace(0, 1, rows)
    f = lambda y: PchipInterpolator(np.linspace(0, 1, len(y)), y)(s)
    l, t, th = f(lead), f(trail), f(np.broadcast_to(thick, (2,)) if np.ndim(thick) < 1 or len(thick) < 2 else thick)
    k = np.linspace(0, 2 * np.pi, n, endpoint=False); c = (1 - np.cos(k)) / 2      # 0 leading .. 1 trailing
    x = l[:, None] - (l + t)[:, None] * c; y = np.sin(k) * np.sqrt(np.clip(1 - .8 * c, 0, 1)) * th[:, None]
    V = (root + (tip - root) * s[:, None] + bow * np.sin(np.pi * s)[:, None])[:, None] + chord * x[..., None] + nr * y[..., None]
    return _cap(V.reshape(-1, 3), rows, n)


def ball(c, r, n=40):
    """Ellipsoid, r = scalar or (x, y, z) radii."""
    r = np.broadcast_to(r, 3)
    a = np.linspace(.02, np.pi - .02, n // 2)
    k = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.stack([np.cos(a)[:, None] * np.ones(n), np.sin(a)[:, None] * np.cos(k), np.sin(a)[:, None] * np.sin(k)], -1) * r + np.asarray(c, float)
    return _cap(V.reshape(-1, 3), n // 2, n)


def mirror(part):
    V, F = part
    return V * [1, -1, 1], [f[:, ::-1] for f in F]


def both(part):
    return [part, mirror(part)]


def pair(bones):
    """Add the .R twin of every .L bone."""
    m = lambda p: (p[0], -p[1], p[2])
    out = dict(bones)
    for k, (p, a, b, r) in bones.items():
        if k.endswith(".L"):
            out[k[:-1] + "R"] = (p[:-1] + "R" if p and p.endswith(".L") else p, m(a), m(b), r)
    return out


def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip((P - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * (b - a), axis=1)


def near(P, *pts, r, soft=.5):
    """0..1 mask around a polyline: 1 inside radius r, fading out over soft*r."""
    pts = pts if len(pts) > 1 else (pts[0], np.asarray(pts[0]) + 1e-4)
    d = np.min([seg_dist(P, a, b) for a, b in zip(pts[:-1], pts[1:])], 0)
    return 1 - smooth(r * (1 - soft), r * (1 + soft), d)


# ================================================================== the skin
def skin_weights(P, bones, keep=4, power=3.0):
    names = list(bones)
    D = np.stack([seg_dist(P, b[1], b[2]) / b[3] for b in bones.values()], 1)
    size = np.ptp(P[:, 1]) * .04 + 1e-6
    for j, k in enumerate(names):                                    # the left leg must not pull the right one
        if k[-2:] in (".L", ".R"):
            D[:, j] /= np.maximum(smooth(-size, size, P[:, 1] * (1 if k.endswith("L") else -1)), 1e-3)
    W = 1 / (D ** 2 + .05) ** power
    i = np.argpartition(-W, min(keep, len(names)) - 1, 1)[:, :keep]
    w = np.take_along_axis(W, i, 1)
    return i, w / w.sum(1, keepdims=True)


def build_skin(spec, lod=0):
    vs, fs, off = [], [], 0
    for V, F in spec.parts():
        vs.append(V); fs += [f + off for f in F]; off += len(V)
    tmp = mesh_obj("tmp", np.concatenate(vs), fs)
    r = tmp.modifiers.new("r", "REMESH"); r.mode, r.voxel_size = "VOXEL", getattr(spec, "VOXEL", .006) * (1 + lod)
    s = tmp.modifiers.new("s", "SMOOTH"); s.iterations, s.factor = getattr(spec, "RELAX", 10) // (1 + lod), .5
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    P, N = get_verts(me), normals(me)
    if hasattr(spec, "sculpt"):
        P = np.asarray(spec.sculpt(P, N), float)
    E = getattr(spec, "EYES", None)
    if E:
        P = seat_eyes(P, E)
    me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.update(); N = normals(me)
    me.shade_smooth()
    return me, P, N, {k: np.asarray(v, float) for k, v in spec.paint(P, N).items()}, skin_weights(P, spec.BONES)


def seat_eyes(P, E):
    """Move the eye along its gaze so that it sits in the head (sink = 1: just covered), then open a socket."""
    d = np.asarray(E["dir"], float); d /= np.linalg.norm(d); p = np.asarray(E["pos"], float); r = E["r"]
    q = P - p; a = q @ d; off = np.linalg.norm(q - a[:, None] * d, axis=1)
    face = a[(off < .6 * r) & (np.abs(a) < 6 * r)]
    if len(face):
        p = p + d * (face.max() - r * E.get("sink", .90))
    E["at"] = p
    P = P.copy()
    for s in (1, -1):
        q = P - p * [1, s, 1]; ds = d * [1, s, 1]; a = q @ ds
        off = np.linalg.norm(q - a[:, None] * ds, axis=1)
        k = (off < .90 * r) & (a > -.2 * r) & (a < 3 * r)
        P[k] -= ds * (a[k] + .2 * r)[:, None] * smooth(.90 * r, .72 * r, off[k])[:, None]
    return P


def normals(me):
    a = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("normal", a)
    return a.reshape(-1, 3).astype(float)


def rot(rx=0, ry=0, rz=0):
    """Roll about +X, pitch about +Y (positive = nose down), yaw about +Z (positive = left)."""
    c, s = np.cos, np.sin
    X = np.array([[1, 0, 0], [0, c(rx), -s(rx)], [0, s(rx), c(rx)]])
    Y = np.array([[c(ry), 0, s(ry)], [0, 1, 0], [-s(ry), 0, c(ry)]])
    Z = np.array([[c(rz), -s(rz), 0], [s(rz), c(rz), 0], [0, 0, 1]])
    return Z @ Y @ X


class Creature:
    """creature.o is the Blender object to bake() along a path; call pose() every frame."""
    cache = {}

    def __init__(self, name, spec, mat, lod=0, fur=0, fur_mat=None, eye_mat=None, scale=1.0, seed=0, fur_width=.00016):
        key = (getattr(spec, "__name__", id(spec)), lod)
        if key not in Creature.cache:
            Creature.cache[key] = build_skin(spec, lod)
        me, self.P, self.N, self.masks, (self.wi, self.w) = Creature.cache[key]
        self.spec, self.bones, self.names = spec, spec.BONES, list(spec.BONES)
        self.o = link(bpy.data.objects.new(name, me.copy()))
        self.o.data.materials.clear(); self.o.data.materials.append(mat)
        for k, v in self.masks.items():
            set_attr(self.o, k, v)
        self.o.scale = (scale,) * 3
        self.fur = Fur(self, fur, fur_mat or mat, seed, fur_width) if fur else None
        self.eyes = []
        if getattr(spec, "EYES", None):
            em = eye_mat or eyeball_material()
            self.eyes = [Eye(self, spec.EYES, s, em, mat) for s in (1, -1)]
        self.pose({})

    def frames(self, turn, move=None):
        """Bone matrices as (R, t): x' = R x + t, from local rotations about each bone's head."""
        G = {}
        for k in self.names:
            p, h, _, _ = self.bones[k]
            h = np.asarray(h, float)
            r = turn.get(k)
            r = np.eye(3) if r is None else (np.asarray(r) if np.ndim(r) == 2 else rot(*r))
            t = h - r @ h + np.asarray((move or {}).get(k, (0, 0, 0)), float)
            if p:
                R0, t0 = G[p]
                r, t = R0 @ r, R0 @ t + t0
            G[k] = (r, t)
        return G

    def pose(self, turn, move=None):
        """turn: bone -> (roll, pitch, yaw) or 3x3; move: bone -> offset in metres."""
        G = self.G = self.frames(turn, move)
        R, t = np.stack([G[k][0] for k in self.names]), np.stack([G[k][1] for k in self.names])
        self.B = np.einsum("nk,nkij->nij", self.w, R[self.wi]), np.einsum("nk,nkj->nj", self.w, t[self.wi])
        set_verts(self.o, np.einsum("nij,nj->ni", self.B[0], self.P) + self.B[1])
        if self.fur:
            self.fur.pose(self.B)
        for e in self.eyes:
            e.pose(G)

    def point(self, bone, p):
        """Where a rest-pose point carried by `bone` is now, in object space (for POV cameras)."""
        R, t = self.G[bone]
        return R @ np.asarray(p, float) + t

    def lids(self, o):
        for e in self.eyes:
            e.open = float(np.clip(o, 0, 1))


# ================================================================== strands: fur, feathers' down, grass
class Strands:
    """Many thin tapered curves with K points each (Cycles hair)."""

    def __init__(self, name, n, K, width, mat, tip=.25, parent=None):
        cu = bpy.data.hair_curves.new(name)
        cu.add_curves([K] * n)
        self.o = link(bpy.data.objects.new(name, cu)); self.cu, self.n, self.K = cu, n, K
        r = np.linspace(1, 0, K) ** .7 * (1 - tip) + tip
        a = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
        a.data.foreach_set("value", (np.broadcast_to(width, n)[:, None] * r).astype(np.float32).ravel())
        cu.materials.append(mat)
        if parent:
            self.o.parent = parent

    def attr(self, name, values):
        a = self.cu.attributes.get(name) or self.cu.attributes.new(name, "FLOAT", "CURVE")
        a.data.foreach_set("value", np.asarray(values, np.float32))

    def set(self, P):
        self.cu.position_data.foreach_set("vector", np.asarray(P, np.float32).ravel())
        self.cu.update_tag()


class Fur:
    """Combed coat rooted on the skin; it follows the bones exactly like the skin does."""

    def __init__(self, c, count, mat, seed=0, width=.00016, K=5):
        r = np.random.default_rng(seed)
        me = c.o.data; me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
        L, comb = c.spec.HAIR(c.P, c.N)
        L = np.asarray(L, float)
        A = np.linalg.norm(np.cross(c.P[T[:, 1]] - c.P[T[:, 0]], c.P[T[:, 2]] - c.P[T[:, 0]]), axis=1) * (L[T].mean(1) > .0008)
        A *= np.clip(np.median(L) / np.maximum(L[T].mean(1), 1e-4), .5, 4) ** .8           # short fur is denser
        t = T[r.choice(len(T), count, p=A / A.sum())]
        b = r.dirichlet((1, 1, 1), count)
        mix = lambda x: np.einsum("nk,nk...->n...", b, x[t])
        root, nr, ln, cm = mix(c.P), mix(c.N), mix(L), mix(np.broadcast_to(np.asarray(comb, float), c.P.shape))
        nr /= np.linalg.norm(nr, axis=1, keepdims=True)
        cm = cm - nr * (cm * nr).sum(1, keepdims=True); cm /= np.linalg.norm(cm, axis=1, keepdims=True) + 1e-6
        # hairs gather in small locks: they share a wandering direction with their neighbours
        k = max(1, count // 26); i = cKDTree(root[:k]).query(root)[1]
        lock = r.normal(0, .30, (k, 3))[i]
        ln = ln * r.uniform(.65, 1.15, count)
        lift = r.uniform(.30, .62, count)
        d0 = nr * lift[:, None] + cm + lock * .6 + r.normal(0, .10, (count, 3)); d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        bend = cm - nr * .25 + (root[:k][i] - root) / (np.maximum(ln, .004)[:, None]) * .35
        q = np.linspace(0, 1, K)[None, :, None]
        self.X = root[:, None] - nr[:, None] * .001 + ln[:, None, None] * (d0[:, None] * q + bend[:, None] * .35 * q ** 2)
        self.t, self.b = t, b
        self.s = Strands(c.o.name + "_fur", count, K, width * np.clip(ln / .02, .7, 1.6), mat, .15, c.o)
        for m, v in c.masks.items():
            self.s.attr(m, mix(v))
        self.s.attr("rnd", r.uniform(0, 1, count))

    def pose(self, B):
        R = np.einsum("nk,nkij->nij", self.b, B[0][self.t]); T = np.einsum("nk,nki->ni", self.b, B[1][self.t])
        self.s.set(np.einsum("nij,nkj->nki", R, self.X) + T[:, None])


# ================================================================== eyes
def eyeball_material(iris=((.010, .0055, .004), (.060, .030, .017)), size=.60, pupil=.30, shape=1.0, white=((.030, .016, .016), (.085, .050, .048)), fog=None, coat=.6):
    """iris: dark and light colour; size: iris radius (1 = whole ball); pupil radius;
    shape: 1 round, 3 vertical slit (cat, fox), .35 horizontal bar (goat, horse)."""
    m, N = material("eyeball")
    o = N.n("ShaderNodeTexCoord", out="Object")                       # unit sphere, +Y looks out
    x, y, z = N.xyz(o)
    r = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", z, z)))
    r = N.m("ADD", r, N.m("MULTIPLY", N.m("LESS_THAN", y, 0), 2))
    ang = N.m("ARCTAN2", z, x)
    pol = N.n("ShaderNodeCombineXYZ", {0: N.m("COSINE", ang), 1: N.m("SINE", ang), 2: N.m("MULTIPLY", r, .5)})
    c = N.mix(N.step(.3, .7, N.noise(pol, 9, 4, .6)), *iris)
    c = N.mix(N.step(size * .72, size, r), c, tuple(.25 * q for q in iris[0]))              # dark limbal ring
    c = N.mix(N.step(size, size * 1.12, r), c, N.mix(N.noise(o, 9, 4), *white))
    px = N.m("MULTIPLY", x, max(shape, 1)); pz = N.m("MULTIPLY", z, max(1 / shape, 1))
    pr = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", px, px), N.m("MULTIPLY", pz, pz)))
    pd = N.value("pupil", pupil)
    c = N.mix(N.step(N.m("MULTIPLY", pd, .90), N.m("MULTIPLY", pd, 1.06), pr), (.0006, .0008, .0010), c)
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .45, "Specular IOR Level": .2, "Coat Weight": N.value("coat", coat), "Coat Roughness": .03, "Coat IOR": 1.38})
    output(N, fog(N, sh) if fog else sh)
    return m


class Eye:
    """Eyeball plus modelled lids: an almond opening on a shell just outside the ball."""

    def __init__(self, c, E, side, em, skin):
        self.bone, self.r, self.open, self.look = E["bone"], E["r"], 1.0, (0.0, 0.0)
        flip = np.array([1, side, 1])
        self.p = np.asarray(E.get("at", E["pos"]), float) * flip
        d = np.asarray(E["dir"], float) * flip; d /= np.linalg.norm(d)
        x = np.cross(d, (0, 0, 1.0)); x /= np.linalg.norm(x)              # towards the outer / inner corner
        self.M = np.stack([x, d, np.cross(x, d)], 1)                      # columns: ball axes, +Y = gaze
        self.side, self.par = side, c.o
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=64, ring_count=40)
        self.o = bpy.context.object; self.o.data.materials.append(em); self.o.data.shade_smooth(); self.o.parent = c.o
        self.wa, self.ha = np.radians(E.get("open", (46, 34)))
        self.tilt = np.radians(E.get("tilt", 0)) * side
        self.n, self.k = 72, 14
        self.lid = mesh_obj("lid", np.zeros((self.n * self.k, 3)), grid_faces(self.k, self.n, True), skin)
        self.lid.parent = c.o
        near_ = cKDTree(c.P).query(self.p + d * self.r)[1]
        rim = np.repeat(1 - smooth(.06, .26, np.linspace(0, 1, self.k)), self.n)
        for m, v in c.masks.items():
            set_attr(self.lid, m, np.full(self.n * self.k, v[near_]))
        set_attr(self.lid, "rim", rim)

    def pose(self, G):
        R, t = G[self.bone]
        L = np.asarray(rot(self.look[1], 0, self.look[0]))                # look = (yaw, pitch) of the ball
        T = np.eye(4); T[:3, :3] = R @ self.M @ L * self.r; T[:3, 3] = R @ self.p + t
        self.o.matrix_local = Matrix(T.tolist())
        a = np.linspace(0, 2 * np.pi, self.n, endpoint=False); q = np.linspace(0, 1, self.k)[:, None]
        s = np.sin(a)
        h = self.ha * np.maximum(self.open, .015)
        mx, mz = self.wa * np.cos(a), h * np.sign(s) * np.abs(s) ** 1.25 - (1 - self.open) * self.ha * .35 * np.abs(s) ** 1.2
        ct, st = np.cos(self.tilt), np.sin(self.tilt)
        mx, mz = mx * ct - mz * st, mx * st + mz * ct
        ox, oz = np.radians(88) * np.cos(a), np.radians(88) * np.sin(a)
        X, Z = mx + (ox - mx) * q, mz + (oz - mz) * q
        g = np.hypot(X, Z) + 1e-9
        rad = 1.025 + .10 * np.sin(np.clip(q * 3.2, 0, 1) * np.pi / 2) - .10 * smooth(.45, 1, q) + .02 * np.exp(-((q - .42) / .07) ** 2) * (s > .1)
        V = np.stack([np.sin(g) * X / g, np.cos(g), np.sin(g) * Z / g], -1) * rad[..., None] * self.r
        V = V.reshape(-1, 3) @ (R @ self.M).T + R @ self.p + t
        set_verts(self.lid, V)


# ================================================================== coat
def coat_material(base, layers=(), fog=None, tint=None, rough=.55, spec=.25, mottle=.35, scale=6.0, bump=(60, .35, .002), hair=False, rim=(.012, .009, .008), wet=0.0):
    """base = (dark, light) linear RGB. layers = [(mask name, dark, light), ...] painted in order.
    Masks come from paint(); `rim` darkens the eyelid margin. hair=True for the Fur strands."""
    m, N = material("coat")
    pos = N.n("ShaderNodeTexCoord", out="Object")
    v = N.attr("rnd") if hair else N.noise(pos, scale * 6, 5, .65)
    v = N.m("ADD", N.m("MULTIPLY", N.noise(pos, scale, 5, .6), 1 - mottle), N.m("MULTIPLY", v, mottle))
    k = N.step(.25, .75, v)
    wob = 0 if hair else N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, scale * 4, 4), .5), .30)
    col = N.mix(k, *base)
    for name, lo, hi in layers:
        col = N.mix(N.step(.25, .75, N.m("ADD", N.attr(name), wob)), col, N.mix(k, lo, hi))
    if not hair:
        col = N.mix(N.attr("rim"), col, rim)
    if tint:
        col = tint(N, col)
    d = {"Base Color": col, "Roughness": rough, "Specular IOR Level": spec, "Coat Weight": wet, "Coat Roughness": .08}
    if not hair and bump:
        d["Normal"] = N.bump(N.noise(pos, bump[0], 4, .6), bump[1], bump[2])
    sh = N.n("ShaderNodeBsdfPrincipled", d)
    if hair:                                                             # light passes through and along hair
        sh = N.n("ShaderNodeMixShader", {0: .30, 1: sh, 2: N.n("ShaderNodeBsdfTranslucent", {"Color": col})})
    output(N, fog(N, sh) if fog else sh)
    return m


# ================================================================== movement
def leg(spec, bones, ankle, foot_pitch=0.0):
    """Two-bone IK in the side plane. bones = (upper, lower, foot); ankle = wanted position (x, z)
    of the foot bone's head in body space. Returns {bone: (0, pitch, 0)}; the rest pose sets which way the knee bends."""
    H, K, A = (np.asarray(spec.BONES[b][1], float)[[0, 2]] for b in bones)
    an = lambda v: np.arctan2(v[0], v[1])
    wr = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    l1, l2 = np.linalg.norm(K - H), np.linalg.norm(A - K)
    v = np.asarray(ankle, float) - H
    D = np.clip(np.linalg.norm(v), abs(l1 - l2) * 1.02, (l1 + l2) * .998)
    s = np.sign(wr(an(A - K) - an(K - H))) or 1
    b = np.arccos(np.clip((l1 ** 2 + D ** 2 - l2 ** 2) / (2 * l1 * D), -1, 1))
    a1 = an(v) - s * b
    e = v / np.linalg.norm(v) * D - l1 * np.array([np.sin(a1), np.cos(a1)])
    t1 = wr(a1 - an(K - H)); t2 = wr(an(e) - an(A - K)) - t1
    return {bones[0]: (0, t1, 0), bones[1]: (0, t2, 0), bones[2]: (0, foot_pitch - t1 - t2, 0)}


def step(phase, stride, lift, duty=.62):
    """Foot offset (x, z) and heel lift 0..1 at phase 0..1. The foot stands still on the ground during
    the first `duty` of the cycle, so the body must travel at speed = stride / (duty * period)."""
    p = phase % 1
    if p < duty:
        k = p / duty
        return stride * (.5 - k), 0.0, float(smooth(.72, 1, k)) * .6
    k = (p - duty) / (1 - duty)
    return stride * (-.5 + float(smooth(0, 1, k))), lift * np.sin(np.pi * k ** .8), .6 * (1 - k) + .5 * np.sin(np.pi * k)


# footfall phases: hind left, front left, hind right, front right
GAITS = dict(walk=((0, .25, .5, .75), .62), trot=((0, .5, .5, 0), .45), gallop=((0, .55, .10, .65), .28))


def wave(t, rate, amp, chain, lag=.9, axis="yaw", grow=1.6):
    """Travelling wave along a chain of bones, head to tail: fish swim with yaw, whales with pitch."""
    out, n = {}, len(chain)
    for i, b in enumerate(chain):
        a = amp * ((i + 1) / n) ** grow * np.sin(2 * np.pi * (rate * t - lag * (i + 1) / n))
        out[b] = (0, a, 0) if axis == "pitch" else (0, 0, a)
    return out


FORE = ("upper", "fore", "pastern", "hand")
HIND = ("thigh", "shin", "hock", "paw")


def quadruped(spec, t, rate, stride, lift, gait="walk", bob=.006, head=0.0):
    """Joint turns for a four-legged gait. Bones: upper fore pastern hand / thigh shin hock paw (.L .R),
    body hips chest neck head, tail1.. Returns (turn, move, speed): move the animal at `speed` m/s
    and the feet stay planted."""
    ph, duty = GAITS[gait]
    c = rate * t
    turn, move = {}, {}
    w = 2 * np.pi * c * (1 if gait == "gallop" else 2)
    drop = bob * np.sin(w)
    move["body"] = (0, 0, drop)
    if gait == "gallop":                                                   # the back coils and stretches
        turn["hips"], turn["chest"] = (0, .20 * np.sin(w + .6), 0), (0, .13 * np.sin(w), 0)
    else:
        turn["hips"], turn["chest"] = (.04 * np.sin(w / 2), 0, .05 * np.sin(w / 2)), (-.03 * np.sin(w / 2), 0, -.04 * np.sin(w / 2))
    turn["neck"], turn["head"] = (0, .05 * np.sin(w + .8) + head * .5, 0), (0, -.05 * np.sin(w + .8) + head * .5, 0)
    G = {}
    for names, side, p in ((HIND, ".L", ph[0]), (FORE, ".L", ph[1]), (HIND, ".R", ph[2]), (FORE, ".R", ph[3])):
        b = [n + side for n in names]
        dx, dz, heel = step(c + p, stride, lift, duty)
        A, T = (np.asarray(spec.BONES[k][1], float) for k in (b[2], b[3]))
        r = rot(0, heel, 0) @ (A - T)
        par = spec.BONES[b[0]][0]                                          # undo the swing of hips / chest
        if par not in G:
            q = turn.get(par, (0, 0, 0)); h = np.asarray(spec.BONES[par][1], float)
            G[par] = (rot(*q), h)
        Rp, h = G[par]
        want = Rp.T @ (T + r + [dx, 0, dz - drop] - h) + h
        L = leg(spec, b[:3], want[[0, 2]], heel - turn.get(par, (0, 0, 0))[1])
        turn.update(L); turn[b[3]] = (0, -heel, 0)
    for i in range(1, 9):
        if f"tail{i}" in spec.BONES:
            turn[f"tail{i}"] = (0, .05 * np.sin(w - i * .7), .07 * np.sin(w / 2 - i * .6))
    return turn, move, stride * rate / duty

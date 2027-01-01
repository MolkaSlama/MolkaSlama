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


def cup(root, tip, face, width, depth, thick, bow=(0, 0, 0), n=26, rows=44):
    """Hollow ear: a thin shell from root to tip, open towards `face`. width = half widths and
    depth = how far the edges curl towards `face`, both at equal steps root -> tip."""
    root, tip, face, bow = (np.asarray(x, float) for x in (root, tip, face, bow))
    ax = (tip - root) / np.linalg.norm(tip - root)
    f = face - ax * (face @ ax); f /= np.linalg.norm(f); a = np.cross(ax, f)
    s = np.linspace(0, 1, rows); g = lambda y: PchipInterpolator(np.linspace(0, 1, len(y)), y)(s)
    w, d = g(width), g(depth)
    q = np.linspace(-1, 1, n)
    c = (root + (tip - root) * s[:, None] + bow * np.sin(np.pi * s)[:, None])[:, None]
    th = thick * (1 - .30 * s[:, None]) / 2
    X, Y = np.sin(q * 1.35) / np.sin(1.35) * w[:, None], d[:, None] * (q ** 2)
    nx, ny = -np.gradient(Y, axis=1), np.gradient(X, axis=1); ln = np.hypot(nx, ny) + 1e-12       # thickness across the shell
    side = lambda k: c + a * (X + k * th * nx / ln)[..., None] + f * (Y + k * th * ny / ln)[..., None]
    front, back = side(1), side(-1)
    return _cap(np.concatenate([front, back[:, ::-1]], 1).reshape(-1, 3), rows, 2 * n)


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
    if getattr(spec, "EYES", None) and not lod:
        refine(me, spec.EYES)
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
        ds = d * [1, s, 1]
        def rel():
            q = P - p * [1, s, 1]; a = q @ ds
            return a, np.linalg.norm(q - a[:, None] * ds, axis=1)
        a, off = rel()
        zone = (off < 3.2 * r) & (a > -2.6 * r) & (P[:, 1] * s > -.1 * r)
        # living lids: the skin rises to wrap the ball, then runs out into the face
        k = off / r
        lid = r * np.where(k < .80, np.sqrt(np.maximum(1.10 ** 2 - k ** 2, 0)), .755 - 1.05 * (k - .80) - .10 * np.maximum(k - 1.5, 0) ** 2)
        up = np.logaddexp(a / (.10 * r), lid / (.10 * r)) * .10 * r - a
        P[zone] += ds * (up * smooth(3.2 * r, 2.2 * r, off))[zone][:, None]
        # the almond opening
        a, off = rel()
        e = lid_edge(P, E)
        k = (e < 0) & zone
        P[k] -= ds * (a[k] + .1 * r)[:, None] * smooth(0, -.07 * r, e[k])[:, None]
    return P


def lid_edge(P, E):
    """Distance from the margin of the open eye, along the skin: negative inside the opening.
    Use it to place the dark rim, the first hairs and markings."""
    r = E["r"]; d = np.asarray(E["dir"], float); d /= np.linalg.norm(d)
    x = np.cross(d, (0, 0, 1.0)); x /= np.linalg.norm(x); z = np.cross(x, d)
    q = np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1) - np.asarray(E.get("at", E["pos"]))
    wa, ha = np.radians(E.get("open", (46, 34))); t = np.radians(E.get("tilt", 0))
    X, Z = q @ x, q @ z
    X, Z = X * np.cos(t) + Z * np.sin(t), -X * np.sin(t) + Z * np.cos(t)
    w, h = np.sin(wa) * r, np.sin(ha) * r
    e = ((np.abs(X) / w) ** 1.6 + (np.abs(Z) / h) ** 1.6) ** (1 / 1.6)
    out = (e - 1) * np.hypot(X, Z) / np.maximum(e, 1e-6)
    return np.where(q @ d > -.6 * r, out, 9.0)


def refine(me, E, cuts=3):
    """Finer skin around the eyes, where the film looks closest."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    d = Vector(E["dir"]).normalized(); p = Vector(E["pos"]); r = E["r"]
    for i in range(cuts):
        def near_(v):
            q = Vector((v.co.x, abs(v.co.y), v.co.z)) - p; a = q.dot(d)
            return a > -2.5 * r and (q - a * d).length < (2.3, 1.7, 1.2)[i] * r
        ed = [e for e in bm.edges if near_(e.verts[0]) and near_(e.verts[1])]
        bmesh.ops.subdivide_edges(bm, edges=ed, cuts=1, use_grid_fill=True, smooth=.5)
    i = 0; vs = [v for v in bm.verts if near_(v)]
    for _ in range(4):
        bmesh.ops.smooth_vert(bm, verts=vs, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(me); bm.free(); me.update()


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


def rest_attr(o, P):
    """Position in the rest pose: patterns read from it stay glued to the skin when it bends."""
    a = o.data.attributes.new("rest", "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", np.asarray(P, np.float32).ravel())


class Creature:
    """creature.o is the Blender object to bake() along a path; call pose() every frame."""
    cache = {}

    def __init__(self, name, spec, mat, lod=0, fur=0, fur_mat=None, eye_mat=None, scale=1.0, seed=0, fur_width=.000045):
        key = (getattr(spec, "__name__", id(spec)), lod)
        if key not in Creature.cache:
            Creature.cache[key] = build_skin(spec, lod)
        me, self.P, self.N, self.masks, (self.wi, self.w) = Creature.cache[key]
        self.spec, self.bones, self.names = spec, spec.BONES, list(spec.BONES)
        self.o = link(bpy.data.objects.new(name, me.copy()))
        self.o.data.materials.clear(); self.o.data.materials.append(mat)
        for k, v in self.masks.items():
            set_attr(self.o, k, v)
        rest_attr(self.o, self.P)
        self.o.scale = (scale,) * 3
        self.fur = Fur(self, fur, fur_mat or mat, seed, fur_width) if fur else None
        self.whiskers = Whiskers(self) if (fur or getattr(spec, "SET", "") == "water") and lod == 0 and hasattr(spec, "WHISKERS") else None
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
        if self.whiskers:
            self.whiskers.pose(G)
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


def _flow(P, seed, size):
    """Smooth random unit-less vector field: neighbours wander together."""
    r = np.random.default_rng(seed); k = r.normal(0, 1 / size, (3, 14, 3)); ph = r.uniform(0, 6.28, (3, 14))
    return np.stack([np.sin(P @ k[i].T + ph[i]).sum(1) for i in range(3)], 1) / 14 ** .5


class Fur:
    """A real coat has two layers: dense, fine, wavy underfur, and long straight guard hairs that
    gather in locks. Both are combed, rooted on the skin and follow the bones like the skin does."""

    def __init__(self, c, count, mat, seed=0, width=.000045, under=.55, K=6):
        r = np.random.default_rng(seed)
        me = c.o.data; me.calc_loop_triangles()
        T = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
        L, comb = c.spec.HAIR(c.P, c.N)
        L = np.asarray(L, float)
        area = np.linalg.norm(np.cross(c.P[T[:, 1]] - c.P[T[:, 0]], c.P[T[:, 2]] - c.P[T[:, 0]]), axis=1) * (L[T].mean(1) > .0008)
        area *= np.clip(np.median(L) / np.maximum(L[T].mean(1), 1e-4), .5, 12) ** 1.6                # short fur is denser
        t = T[r.choice(len(T), count, p=area / area.sum())]
        b = r.dirichlet((1, 1, 1), count)
        mix = lambda x: np.einsum("nk,nk...->n...", b, x[t])
        root, nr, ln, cm = mix(c.P), mix(c.N), mix(L), mix(np.broadcast_to(np.asarray(comb, float), c.P.shape))
        un = r.uniform(size=count) < under
        un &= ln > .006
        nr /= np.linalg.norm(nr, axis=1, keepdims=True)
        size = np.ptp(c.P[:, 0])
        cm = cm / (np.linalg.norm(cm, axis=1, keepdims=True) + 1e-6) + .34 * _flow(root, seed, .030 * size) * smooth(.004, .02, ln)[:, None]
        cm = cm - nr * (cm * nr).sum(1, keepdims=True); cm /= np.linalg.norm(cm, axis=1, keepdims=True) + 1e-6
        ln = ln * (1 + .16 * _flow(root, seed + 1, .02 * size)[:, 0]) * np.where(un, r.uniform(.40, .68, count), np.clip(r.normal(.95, .13, count), .5, 1.25))
        lift = np.where(un, r.uniform(.45, 1.0, count), np.clip(r.normal(.50, .13, count), .15, .95)) * (1 - .25 * smooth(.012, .004, ln))
        d0 = cm + nr * lift[:, None] + r.normal(0, 1, (count, 3)) * np.where(un, .20, .055)[:, None]; d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        q = np.linspace(0, 1, K)[None, :, None]
        X = root[:, None] - nr[:, None] * .0008 + ln[:, None, None] * (d0[:, None] * q + (cm - nr * (.28 * smooth(.004, .016, ln))[:, None])[:, None] * .30 * q ** 2)
        X[..., 2] -= .06 * ln[:, None] * q[..., 0] ** 2                                          # weight
        # guard hairs: tips draw together, first in small tufts, then in broader locks
        tip = X[:, -1]
        for per, pull, pw in ((14, .55, 1.5), (260, .60, 1.9)):
            k = max(1, int((~un).sum() / per)); cen = r.choice(np.where(~un)[0], k, replace=False)
            i = cen[cKDTree(root[cen]).query(root)[1]]
            off = (X[i] - X); far = np.linalg.norm(root[i] - root, axis=1) / np.maximum(ln, 1e-4)
            g = pull * r.uniform(.3, 1.2, count) * np.exp(-(far / .55) ** 2) * np.where(un, .35, 1)
            X = X + off * (g[:, None] * q[0, :, 0] ** pw)[..., None]
        wavy = np.where(un, .055, .010)[:, None, None] * ln[:, None, None] * np.sin(q * r.uniform(8, 16, (count, 1, 1)) + r.uniform(0, 6.28, (count, 1, 3))) * q
        self.X = X + wavy
        self.t, self.b = t, b
        self.s = Strands(c.o.name + "_fur", count, K, width * np.where(un, .62, 1.0) * np.clip(ln / .02, .95, 1.35), mat, .12, c.o)
        for m, v in c.masks.items():
            self.s.attr(m, mix(v))
        self.s.attr("rnd", r.uniform(0, 1, count)); self.s.attr("under", un); self.s.attr("patch", .5 + .5 * np.clip(_flow(root, seed + 2, .05 * size)[:, 0], -1, 1))

    def pose(self, B):
        R = np.einsum("nk,nkij->nij", self.b, B[0][self.t]); T = np.einsum("nk,nki->ni", self.b, B[1][self.t])
        self.s.set(self.X @ R.transpose(0, 2, 1) + T[:, None])


def fur_material(base, layers=(), root=(.10, .070, .045), under=(.17, .100, .048), tips=(.012, .010, .009), ticked=.38, tick="tick", fog=None, tint=None, rough=.34, light=1.0):
    """Hair as nature makes it: every strand is pale grey at the root, coloured in the middle, and some
    end in black. base / layers as in coat_material; the `tick` mask says where black tips occur."""
    m, N = material("fur")
    q, rnd = N.n("ShaderNodeHairInfo", out="Intercept"), N.attr("rnd")
    k = N.m("ADD", N.m("MULTIPLY", rnd, .6), N.m("MULTIPLY", N.attr("patch"), .4))
    k = N.step(.2, .8, k)
    col = N.mix(k, *base); keep = 1.0
    for name, lo, hi in layers:
        # single hairs of one colour reach into the next: no painted edges
        e = N.m("ADD", N.attr(name), N.m("MULTIPLY", N.m("SUBTRACT", N.m("FRACT", N.m("MULTIPLY", rnd, 37.7)), .5), .55))
        col = N.mix(N.step(.40, .60, e), col, N.mix(k, lo, hi))
    col = N.mix(N.m("MULTIPLY", N.step(.45, .10, q), .75), col, N.mix(.5, col, root))
    col = N.mix(N.m("MULTIPLY", N.attr("under"), .45), col, N.mix(.45, col, under))
    tk = N.m("MULTIPLY", N.m("LESS_THAN", N.m("FRACT", N.m("MULTIPLY", rnd, 91.3)), ticked), N.m("MULTIPLY", N.step(.62, .80, q), N.attr(tick)))
    col = N.mix(tk, col, tips)
    if tint:
        col = tint(N, col)
    sh = N.n("ShaderNodeBsdfHairPrincipled", {"Color": col, "Roughness": rough, "Radial Roughness": .42, "Coat": .0, "Random Roughness": .2, "Random": rnd}, parametrization="COLOR")
    output(N, fog(N, sh) if fog else sh)
    return m


class Whiskers:
    """spec.WHISKERS() -> list of (bone, root, direction, length) for the left side."""

    def __init__(self, c, col=(.02, .018, .016), width=.00011, K=8):
        W = [(b, np.asarray(p, float) * [1, s, 1], np.asarray(d, float) * [1, s, 1], l) for b, p, d, l in c.spec.WHISKERS() for s in (1, -1)]
        q = np.linspace(0, 1, K)[:, None]
        self.b = [w[0] for w in W]
        self.X = np.stack([p + l * (d / np.linalg.norm(d) * q + np.array([-.30, 0, -.22]) * q ** 2) for _, p, d, l in W])
        m, N = material("whisker"); output(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": (*col, 1), "Roughness": .35}))
        self.s = Strands(c.o.name + "_whiskers", len(W), K, width, m, .15, c.o)

    def pose(self, G):
        self.s.set(np.stack([x @ G[b][0].T + G[b][1] for b, x in zip(self.b, self.X)]))


# ================================================================== eyes
def eyeball_material(iris=((.010, .0055, .004), (.060, .030, .017)), size=.60, pupil=.30, shape=1.0, white=((.030, .016, .016), (.085, .050, .048)), fog=None):
    """iris: dark and light colour; size: iris radius (1 = whole ball); pupil radius;
    shape: 1 round, 3 vertical slit (cat), .35 horizontal bar (goat, horse)."""
    m, N = material("eyeball")
    o = N.n("ShaderNodeTexCoord", out="Object")                       # unit sphere, +Y looks out
    x, y, z = N.xyz(o)
    r = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", z, z)))
    r = N.m("ADD", r, N.m("MULTIPLY", N.m("LESS_THAN", y, 0), 2))
    ang = N.m("ARCTAN2", z, x)
    pol = N.n("ShaderNodeCombineXYZ", {0: N.m("COSINE", ang), 1: N.m("SINE", ang), 2: N.m("MULTIPLY", r, .5)})
    c = N.mix(N.step(.3, .7, N.noise(pol, 9, 6, .7)), *iris)
    c = N.mix(N.m("MULTIPLY", N.step(size * .75, size * .25, r), .45), c, tuple(min(1, 1.35 * q) for q in iris[1]))     # paler round the pupil
    c = N.mix(N.step(size * .72, size, r), c, tuple(.25 * q for q in iris[0]))              # dark limbal ring
    c = N.mix(N.step(size, size * 1.12, r), c, N.mix(N.noise(o, 9, 4), *white))
    px = N.m("MULTIPLY", x, max(shape, 1)); pz = N.m("MULTIPLY", z, max(1 / shape, 1))
    pr = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", px, px), N.m("MULTIPLY", pz, pz)))
    pd = N.value("pupil", pupil)
    c = N.mix(N.step(N.m("MULTIPLY", pd, .90), N.m("MULTIPLY", pd, 1.06), pr), (.0006, .0008, .0010), c)
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .5, "Specular IOR Level": .15, "Normal": N.bump(N.noise(pol, 11, 4, .6), .5, .05)})
    output(N, fog(N, sh) if fog else sh)
    return m


def cornea_material():
    """Clear and wet: lets the iris show in depth and mirrors the sky."""
    m = bpy.data.materials.get("cornea")
    if m:
        return m
    m, N = material("cornea")
    f = N.n("ShaderNodeFresnel", {"IOR": 1.38})
    output(N, N.n("ShaderNodeMixShader", {0: N.m("MULTIPLY", f, 1.15, clamp=True), 1: N.n("ShaderNodeBsdfTransparent"), 2: N.n("ShaderNodeBsdfGlossy", {"Roughness": .015})}))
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
        k = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        g = np.concatenate([np.linspace(.002, .30, 14), np.linspace(.30, 1, 46)[1:]]) * np.pi      # angle from the gaze

        def turned(rad, y):
            return np.stack([rad[:, None] * np.cos(k), np.repeat(y[:, None], 72, 1), rad[:, None] * np.sin(k)], -1).reshape(-1, 3)
        gi = np.arcsin(min(.98, E.get("iris", .80)))                                             # inside this angle the ball is hollow
        y = np.where(g < gi, np.cos(gi) - .10 - .10 * (1 - (np.sin(g) / np.sin(gi)) ** 2) * -.8, np.cos(g))
        self.o = mesh_obj("eye", turned(np.sin(g), y), grid_faces(len(g), 72, True)[:, ::-1], em); self.o.parent = c.o
        rc = 1.004 + .075 * np.exp(-(g / (gi * .78)) ** 4)                                        # the cornea stands out a little
        self.co = mesh_obj("cornea", turned(np.sin(g) * rc, np.cos(g) * rc), grid_faces(len(g), 72, True)[:, ::-1], cornea_material()); self.co.parent = c.o
        self.wa, self.ha = np.radians(E.get("open", (46, 34)))
        self.tilt = np.radians(E.get("tilt", 0)) * side
        self.n, self.k = 72, 14
        self.lid = mesh_obj("lid", np.zeros((self.n * self.k, 3)), grid_faces(self.k, self.n, True), skin)
        self.lid.parent = c.o
        near_ = cKDTree(c.P).query(self.p + d * self.r * .6 + self.M[:, 2] * self.r * 1.9)[1]
        rim = np.repeat(1 - smooth(.06, .26, np.linspace(0, 1, self.k)), self.n)
        for m, v in c.masks.items():
            set_attr(self.lid, m, np.full(self.n * self.k, v[near_]))
        set_attr(self.lid, "rim", rim)
        rest_attr(self.lid, get_verts(self.lid) + self.p)

    def pose(self, G):
        R, t = G[self.bone]
        L = np.asarray(rot(self.look[1], 0, self.look[0]))                # look = (yaw, pitch) of the ball
        T = np.eye(4); T[:3, :3] = R @ self.M @ L * self.r; T[:3, 3] = R @ self.p + t
        self.o.matrix_local = self.co.matrix_local = Matrix(T.tolist())
        a = np.linspace(0, 2 * np.pi, self.n, endpoint=False); q = np.linspace(0, 1, self.k)[:, None]
        s = np.sin(a)
        h = 1.16 * self.ha * np.maximum(self.open, .013)                   # wide open = hidden under the skin
        mx, mz = 1.12 * self.wa * np.cos(a), h * np.sign(s) * np.abs(s) ** 1.25 - (1 - self.open) * self.ha * .35 * np.abs(s) ** 1.2
        ct, st = np.cos(self.tilt), np.sin(self.tilt)
        mx, mz = mx * ct - mz * st, mx * st + mz * ct
        ox, oz = np.radians(88) * np.cos(a), np.radians(88) * np.sin(a)
        X, Z = mx + (ox - mx) * q, mz + (oz - mz) * q
        g = np.hypot(X, Z) + 1e-9
        rad = 1.03 + .045 * np.sin(np.clip(q * 3.2, 0, 1) * np.pi / 2) - .10 * smooth(.45, 1, q) 
        V = np.stack([np.sin(g) * X / g, np.cos(g), np.sin(g) * Z / g], -1) * rad[..., None] * self.r
        V = V.reshape(-1, 3) @ (R @ self.M).T + R @ self.p + t
        set_verts(self.lid, V)


# ================================================================== coat
def scales(N, pos, size, jitter=.85, stretch=(1, 1, 1)):
    """Polygonal scales of about `size` metres. Returns (distance to the seam in metres, a random 0..1 per scale)."""
    q = N.v("SCALE", N.v("MULTIPLY", N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": .35 / size, "Detail": 2}, out="Color"), scale=.5 * size)), stretch), scale=1 / size)
    e = N.n("ShaderNodeTexVoronoi", {"Vector": q, "Scale": 1.0, "Randomness": jitter}, out="Distance", feature="DISTANCE_TO_EDGE")
    c = N.n("ShaderNodeTexVoronoi", {"Vector": q, "Scale": 1.0, "Randomness": jitter}, out="Color", feature="F1")
    return N.m("MULTIPLY", e, size), N.xyz(c)[0]


def lerp_(N, k, a, b):
    return N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", 1, k), a), N.m("MULTIPLY", k, b))


def coat_material(base, layers=(), fog=None, tint=None, rough=.55, spec=.25, mottle=.35, scale=6.0, bump=(60, .35, .002), hair=False, rim=(.012, .009, .008), wet=0.0, gloss=None, detail=None):
    """base = (dark, light) linear RGB. layers = [(mask name, dark, light), ...] painted in order.
    Masks come from paint(); `rim` darkens the eyelid margin. hair=True for the Fur strands."""
    m, N = material("coat")
    pos = N.n("ShaderNodeAttribute", out="Vector", attribute_name="rest")
    v = N.attr("rnd") if hair else N.noise(pos, scale * 6, 5, .65)
    v = N.m("ADD", N.m("MULTIPLY", N.noise(pos, scale, 5, .6), 1 - mottle), N.m("MULTIPLY", v, mottle))
    k = N.step(.25, .75, v)
    wob = 0 if hair else N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, scale * 4, 4), .5), .30)
    col = N.mix(k, *base)
    for name, lo, hi in layers:
        col = N.mix(N.step(.25, .75, N.m("ADD", N.attr(name), wob)), col, N.mix(k, lo, hi))
    height = None
    if detail:                                                           # pixel-fine scales, wrinkles, growth rings
        col, height, rough = detail(N, pos, col, rough)
    if not hair:
        col = N.mix(N.attr("rim"), col, rim)
    if tint:
        col = tint(N, col)
    if gloss:                                                            # (mask, roughness, specular): moist nose, lips, hooves
        g = N.attr(gloss[0]); rough, spec = lerp_(N, g, rough, gloss[1]), lerp_(N, g, spec, gloss[2])
    d = {"Base Color": col, "Roughness": rough, "Specular IOR Level": spec, "Coat Weight": wet if hair else N.m("MAXIMUM", wet, N.m("MULTIPLY", N.attr("rim"), .7)), "Coat Roughness": .08}
    if not hair and bump:
        d["Normal"] = N.bump(N.noise(pos, bump[0], 4, .6), bump[1], bump[2])
        if height is not None:                                           # height is in metres
            b = N.n("ShaderNodeBump", {"Height": height, "Strength": 1.0, "Distance": 1.0, "Normal": d["Normal"]})
            d["Normal"] = b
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

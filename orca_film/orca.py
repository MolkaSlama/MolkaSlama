"""Procedural killer whale (Orcinus orca): geometry, markings, material, swimming."""
import bpy
import numpy as np
from scipy.interpolate import PchipInterpolator as P
from common import *

# u = distance from the snout / body length; everything is in body lengths
_U = [0, .006, .02, .045, .08, .12, .17, .23, .30, .38, .45, .55, .65, .75, .83, .90, .95, .985]
_W = [.002, .017, .031, .045, .058, .071, .085, .098, .107, .110, .107, .094, .073, .049, .029, .017, .012, .004]
_T = [-.004, .010, .023, .037, .052, .065, .077, .089, .099, .104, .103, .095, .079, .059, .042, .028, .015, .004]
_B = [-.012, -.026, -.034, -.041, -.051, -.062, -.074, -.088, -.100, -.106, -.105, -.096, -.078, -.055, -.037, -.024, -.013, -.004]
fw, ft, fb = P(_U, _W), P(_U, _T), P(_U, _B)
mouth_z = P([0, .02, .05, .08, .095], [-.012, -.016, -.0215, -.022, -.017])


def _foil(le, te, thick, span_pts):
    """Loft symmetric aerofoil sections. le/te/thick/span_pts: per-section arrays."""
    n = 28
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = (1 - np.cos(a)) / 2                                  # 0 leading .. 1 trailing
    prof = np.sin(a) * np.sqrt(np.clip(1 - c * .85, 0, 1))   # fat nose, thin tail
    rows = []
    for l, t, th, sp in zip(le, te, thick, span_pts):
        rows.append((l + (t - l) * c, prof * th, sp))
    return rows, n


def _caps(verts, rows, n):
    f = [grid_faces(rows, n, True)]
    v = np.concatenate([verts, verts[:n].mean(0)[None], verts[-n:].mean(0)[None]])
    j = np.arange(n)
    c0, c1 = len(verts), len(verts) + 1
    f.append(np.stack([np.full(n, c0), (j + 1) % n, j], 1))
    b = (rows - 1) * n
    f.append(np.stack([np.full(n, c1), b + j, b + (j + 1) % n], 1))
    return v, f


EYE_U, EYE_Z = .108, -.0035           # centre of the eye opening (body lengths)
EYE_A, EYE_B, EYE_R = .0036, .0021, .0046   # half width / half height of the opening, eyeball radius


def refine_eye(me):
    """Subdivide the skin around the eyes until eyelids can be modelled (~1 mm)."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me)
    def d2(c):
        return ((c.x - EYE_U) ** 2 + (c.z - EYE_Z) ** 2) ** .5 if abs(c.y) > .02 else 9
    for r in (.030, .021, .015, .0105):
        e = [e for e in bm.edges if d2(e.verts[0].co) < r and d2(e.verts[1].co) < r]
        bmesh.ops.subdivide_edges(bm, edges=e, cuts=1, use_grid_fill=True)
    for _ in range(14):
        vs = [v for v in bm.verts if d2(v.co) < .024]
        bmesh.ops.smooth_vert(bm, verts=vs, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(me); bm.free(); me.update()


def eye_relief(a, b, o):
    """Height of the skin (body lengths) near the eye. a: towards the tail, b: up,
    o: 1 open .. 0 shut.  Soft bulge, two folds, a thin wet lid margin."""
    a = a + .0; b = b + .10 * a                                  # the slit slopes down to the front
    r = np.hypot(a, b * 1.15)
    h = .0016 * np.exp(-(r / .0085) ** 2)
    hb = np.maximum(EYE_B * o, 1e-5)
    e = np.sqrt((a / EYE_A) ** 2 + (b / np.where(b > 0, hb * 1.12, hb * .88)) ** 2)   # 1 on the lid margin
    e = np.where(np.abs(a) > EYE_A * 1.0, np.maximum(e, 1.0 + (np.abs(a) / EYE_A - 1)), e)
    dist = (e - 1) * .0021                                       # rough distance from the margin
    ang = np.arctan2(b, a)
    for d0, w, g in ((.0017, .00050, .00042), (.0034, .0007, .00034), (.0056, .0010, .00022)):
        h -= g * np.exp(-((dist - d0 * (1 + .12 * np.sin(ang * 3 + d0 * 900))) / w) ** 2) * (.35 + .65 * (np.sin(ang) > -.2))
    h += .00035 * np.exp(-((dist - .0004) / .00045) ** 2)       # rolled margin
    h -= .0052 * (1 - smooth(-.28, .06, e - 1)) * float(o > .02)
    # crease running back from the outer corner
    h -= .0004 * np.exp(-((b + .0002) / .0004) ** 2) * smooth(.0030, .0045, a) * (1 - smooth(.006, .010, a))
    return h


def build_mesh(L=7.0, male=False, voxel=.0021, eye=False):
    parts = []
    # --- body
    us = np.concatenate([np.linspace(0, 1, 40) ** 2 * .12, np.linspace(.12, .985, 110)[1:]])
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    w, t, b = fw(us), ft(us), fb(us)
    zc = (t + b) / 2
    h = (t - b) / 2
    V = np.stack([np.repeat(us[:, None], 72, 1), w[:, None] * np.cos(a), zc[:, None] + h[:, None] * np.sin(a)], -1)
    parts.append(_caps(V.reshape(-1, 3), len(us), 72))
    # --- dorsal fin (tall triangle for males, falcate for females)
    s = np.linspace(0, 1, 34)
    if male:
        H_, le = .205, .385 + .105 * s ** .95
        te = .530 - .055 * np.sin(s * np.pi / 2) + .020 * s ** 3
    else:
        H_, le = .118, .395 + .150 * s ** 1.15
        te = .535 - .040 * np.sin(s * np.pi) ** .8 + .024 * s ** 3
    te = np.maximum(te, le + .006)
    te[-3:] = le[-3:] + (te[-3:] - le[-3:]) * [.9, .7, .35]
    base = .078
    rows, n = _foil(le, te, .0125 * (1 - s) ** .7 + .0040, base + s * (H_ + .022))
    V = np.concatenate([np.stack([c, th, np.full(n, sp)], 1) for c, th, sp in rows])
    parts.append(_caps(V, len(rows), n))
    # --- flukes
    for side in (1, -1):
        le = .915 + .078 * s ** 1.25
        te = .972 + .040 * np.sin(np.clip(s * 1.5, 0, 1) * np.pi / 2) - .010 * s ** 2
        te = np.maximum(te, le + .005)
        rows, n = _foil(le, te, .0095 * (1 - s) ** .8 + .0036, s * .142)
        V = np.concatenate([np.stack([c, np.full(n, side * sp), th + .012 * (sp / .142) ** 2], 1) for c, th, sp in rows])
        parts.append(_caps(V, len(rows), n))
    # --- pectoral flippers: broad rounded paddles
    for side in (1, -1):
        s2 = np.linspace(0, 1, 34)
        half = np.sqrt(np.clip(1 - np.abs((s2 - .52) / .50) ** 2.6, 0.01, 1)) * .041
        half = np.where(s2 < .52, np.maximum(half, .029), half)
        axis = np.array([.42, side * .70, -.58]); axis /= np.linalg.norm(axis)
        chord = np.array([1, 0, 0]) - axis[0] * axis
        chord = chord + np.array([0, side * -.10, -.12]); chord /= np.linalg.norm(chord)
        nrm = np.cross(axis, chord)
        o = np.array([.262, side * .066, -.052])
        V = []
        for sp, hf in zip(s2, half):
            c = np.linspace(0, 2 * np.pi, 28, endpoint=False)
            th = .0095 * (1 - .65 * sp)
            V.append(o + axis * (sp * .185) + np.outer(-np.cos(c) * hf, chord) + np.outer(np.sin(c) * th, nrm))
        parts.append(_caps(np.concatenate(V), 34, 28))
    # --- union through a voxel remesh, then relax: gives organic fillets
    vs, fs, off = [], [], 0
    for v, f in parts:
        vs.append(v); fs += [x + off for x in f]; off += len(v)
    tmp = mesh_obj("orca_tmp", np.concatenate(vs), fs)
    r = tmp.modifiers.new("r", "REMESH"); r.mode = "VOXEL"; r.voxel_size = voxel
    sm = tmp.modifiers.new("s", "SMOOTH"); sm.iterations = 12 if voxel < .003 else 4; sm.factor = .5
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    if eye:
        refine_eye(me)
    v = get_verts(me)
    nn = np.empty(len(v) * 3, np.float32); me.vertices.foreach_get("normal", nn); nn = nn.reshape(-1, 3)
    # --- mouth line crease
    u, y, z = v.T
    d = np.abs(z - mouth_z(np.clip(u, 0, .095)))
    head = (u < .097) & (np.abs(y) > .002)
    groove = np.exp(-(d / .0024) ** 2) * head
    v -= nn * (groove * .0030)[:, None]
    masks = _markings(v, nn, groove)
    # to metres: +X forward
    out = np.stack([(.4 - u) * L, y * L, z * L], 1)
    me.vertices.foreach_set("co", out.astype(np.float32).ravel())
    me.update()
    me.shade_smooth()
    return me, masks, L


def _markings(v, nn, groove):
    """Signed distance-like fields (in body lengths) of the white/grey areas."""
    u, y, z = v.T
    uc = np.clip(u, 0, .985)
    w, t, b = fw(uc), ft(uc), fb(uc)
    zc, h = (t + b) / 2, (t - b) / 2
    th = np.degrees(np.arctan2(np.abs(y) / w, -(z - zc) / h))      # 0 belly .. 180 back
    r = np.hypot(y / w, (z - zc) / h)
    body = r < 1.10
    thw = P([0, .05, .095, .13, .18, .24, .30, .40, .48, .56, .62, .70, .76, .80, 1],
            [95, 78, 58, 52, 42, 31, 24, 25, 32, 36, 33, 26, 14, -10, -40])
    white = (np.radians(thw(u) - th)) * h
    chin = np.where(u < .10, mouth_z(np.clip(u, 0, .095)) - z, -1)
    white = np.where(u < .10, lerp(chin, white, smooth(.076, .098, u)), white)
    # flank lobe sweeping up and back
    lu = (u - .655) - (th - 55) * .0011
    lobe = (1 - np.sqrt((lu / .060) ** 2 + ((th - 48) / 42) ** 2)) * .040
    white = np.maximum(white, lobe)
    # eye patch
    du, dz = u - .163, z - .0245
    c, s = np.cos(.13), np.sin(.13)
    e1, e2 = du * c + dz * s, -du * s + dz * c
    k = .0165 * (1 - .22 * e1 / .05)
    patch = (1 - np.sqrt((e1 / .050) ** 2 + (e2 / k) ** 2)) * .0165
    white = np.maximum(white, np.where(np.abs(y) > .3 * w, patch, -1))
    white = np.where(body, white, -.02)
    fl = (u > .925) & (nn[:, 2] < -.15) & (np.abs(y) > .008)
    white = np.where(fl, np.minimum(.02, (np.abs(y) - .012)), np.where(u > .87, -.02, white))
    # grey saddle behind the dorsal fin
    su = u - .565 - (180 - th) * .0006
    saddle = np.where(z < t + .008, (1 - np.sqrt((su / .055) ** 2 + ((180 - th) / 62) ** 2)) * .03, -.03)
    return dict(white=white, saddle=saddle, groove=groove, bu=u, bth=th, nrm=nn)


def orca_material(fog=None, tint=None, extra=None, spec=.05, wet=False):
    """Real cetacean skin: matt under water (its refractive index is close to
    that of water), dark slate rather than black, mottled, scarred, dappled."""
    m, N = material("orca_skin")
    pos = N.n("ShaderNodeTexCoord", out="Object")
    wob = N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, 2.2, 4), .5), .010), N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, 40, 3), .5), .0005))
    wm = N.step(-.0014, .0014, N.m("ADD", N.attr("white"), wob))
    sm_ = N.m("MULTIPLY", N.step(-.010, .018, N.m("ADD", N.attr("saddle"), N.m("MULTIPLY", wob, 4.0))), .62)
    mott = N.noise(pos, 3.2, 8, .68)
    fine = N.noise(pos, 34, 5, .7)
    mk = N.step(.32, .72, N.m("ADD", N.m("MULTIPLY", mott, .8), N.m("MULTIPLY", fine, .2)))
    lo, hi = ((.007, .008, .010), (.024, .026, .030)) if wet else ((.016, .019, .023), (.050, .056, .063))
    black = N.mix(mk, lo, hi)
    white = N.mix(N.step(.30, .75, mott), (.50, .52, .49), (.74, .75, .72))
    white = N.mix(N.m("MULTIPLY", N.step(.56, .72, fine), .25), white, (.42, .42, .36))      # diatom film
    col = N.mix(sm_, black, N.mix(N.step(.3, .7, mott), (.085, .095, .105), (.20, .215, .225)))
    col = N.mix(wm, col, white)
    col = N.mix(N.m("MULTIPLY", N.attr("groove"), .85), col, (.01, .01, .012))
    # tooth rakes: bundles of thin parallel lines, plus single long scratches and round scars
    pick = N.step(.56, .66, N.noise(pos, .9, 2))
    rk = N.n("ShaderNodeMapping", {"Vector": pos, "Rotation": (.5, .5, .3), "Scale": (.55, 13, 13)})
    rakes = N.m("MULTIPLY", N.step(.66, .73, N.noise(rk, 1.5, 2, .4)), pick)
    sc = N.n("ShaderNodeMapping", {"Vector": pos, "Rotation": (0, -.35, .1), "Scale": (.5, 7, 7)})
    long_ = N.step(.735, .765, N.noise(sc, 1.2, 3, .45))
    dot = N.n("ShaderNodeTexVoronoi", {"Vector": pos, "Scale": 5.0}, out="Distance")
    dots = N.m("MULTIPLY", N.step(.075, .045, dot), N.step(.55, .6, N.noise(pos, 1.3, 1)))
    scars = N.m("MAXIMUM", N.m("MAXIMUM", rakes, long_), N.m("MULTIPLY", dots, .7))
    col = N.mix(N.m("MULTIPLY", scars, .26), col, N.mix(wm, (.23, .245, .255), (.30, .31, .30)))
    if tint:
        col = tint(N, col)
    # pores and faint skin ridges only show close up
    rd = N.n("ShaderNodeMapping", {"Vector": pos, "Scale": (60, 16, 16)})
    h = N.m("ADD", N.m("MULTIPLY", N.noise(rd, 2.0, 4, .6), .5), N.m("ADD", N.m("MULTIPLY", N.noise(pos, 170, 3), .35), N.m("MULTIPLY", scars, -.25)))
    b = N.bump(h, .45, .0045)
    b = N.n("ShaderNodeBump", {"Height": N.noise(pos, 7, 4), "Strength": .10, "Distance": .03, "Normal": b})
    sh = N.n("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": N.m("ADD", .16 if wet else .42, N.m("MULTIPLY", mott, .20)),
        "Specular IOR Level": spec, "Normal": b})
    if wet:                                                     # film of sea water still running off
        st = N.n("ShaderNodeMapping", {"Vector": pos, "Scale": (.8, 5, 5)})
        run = N.m("ADD", N.noise(st, 2.2, 4, .55), N.m("MULTIPLY", N.noise(pos, 9, 4), .35))
        sh.node.inputs["Coat Weight"].default_value = 1.0
        sh.node.inputs["Coat Roughness"].default_value = .05
        sh.node.inputs["Coat IOR"].default_value = 1.33
        N.set(sh.node.inputs["Coat Normal"], N.bump(run, .55, .035))
    if extra:
        sh = N.n("ShaderNodeAddShader", {0: sh, 1: extra(N)})
    output(N, fog(N, sh) if fog else sh)
    return m


def eyeball_material(fog=None):
    """Dark brown iris, a wide pupil under its fold, grey-blue cornea edge."""
    m, N = material("orca_eye")
    o = N.n("ShaderNodeTexCoord", out="Object")                 # unit sphere, +Y looks out
    x, y, z = N.xyz(o)
    r = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", z, z)))
    ang = N.m("ARCTAN2", z, x)
    pol = N.n("ShaderNodeCombineXYZ", {0: N.m("COSINE", ang), 1: N.m("SINE", ang), 2: N.m("MULTIPLY", r, .5)})
    fib = N.noise(pol, 9, 4, .6)
    ir = N.mix(N.step(.3, .7, fib), (.010, .0055, .004), (.060, .030, .017))
    ir = N.mix(N.step(.42, .60, r), ir, (.012, .016, .022))
    c = N.mix(N.step(.60, .74, r), ir, N.mix(N.noise(o, 9, 4), (.030, .016, .016), (.085, .050, .048)))
    pz = N.m("MULTIPLY", z, N.value("pupil_y", 1.65))
    pr = N.m("SQRT", N.m("ADD", N.m("MULTIPLY", x, x), N.m("MULTIPLY", pz, pz)))
    pd = N.value("pupil", .30)
    c = N.mix(N.step(N.m("MULTIPLY", pd, .90), N.m("MULTIPLY", pd, 1.08), pr), (.0006, .0008, .0010), c)
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .5, "Specular IOR Level": .1,
                                        "Coat Weight": N.value("coat", .55), "Coat Roughness": .06, "Coat IOR": 1.38})
    output(N, fog(N, sh) if fog else sh)
    return m


class Orca:
    """One animated animal. Call .pose(t) each frame to deform the body."""
    cache = {}

    def __init__(self, name, mat, L=7.0, male=False, phase=0.0, rate=.55, amp=.055, lod=0, eye=False, fog=None):
        key = (male, lod, eye)
        if key not in Orca.cache:
            Orca.cache[key] = build_mesh(1.0, male, (.0021, .0042)[lod], eye)
        me, masks, _ = Orca.cache[key]
        self.o = link(bpy.data.objects.new(name, me.copy()))
        self.o.data.materials.clear()
        self.o.data.materials.append(mat)
        self.rest = get_verts(self.o) * L
        for k in ("white", "saddle", "groove"):
            set_attr(self.o, k, masks[k])
        self.L, self.phase, self.rate, self.amp = L, phase, rate, amp
        self.bu = .4 - self.rest[:, 0] / L
        # eyes
        em = eyeball_material(fog)
        self.balls = []
        self.eye = None
        if eye:                                                  # animated lids on the detailed model
            a_, b_ = self.bu - EYE_U, self.rest[:, 2] / L - EYE_Z
            i = np.where((np.hypot(a_, b_) < .022) & (np.abs(self.rest[:, 1]) > .02 * L))[0]
            self.eye = (i, a_[i], b_[i], masks["nrm"][i] * [-1, 1, 1], self.rest[i].copy())
            self.lids(1.0)
        for s in (1, -1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=64, ring_count=40)
            e = bpy.context.object
            e.data.materials.append(em); e.data.shade_smooth()
            e.scale = (EYE_R * L,) * 3
            e.parent = self.o
            e.rotation_mode = "XYZ"
            if s < 0:
                e.rotation_euler = (0, 0, np.pi)
            y = float(fw(EYE_U)) * np.sqrt(1 - ((EYE_Z - (ft(EYE_U) + fb(EYE_U)) / 2) / ((ft(EYE_U) - fb(EYE_U)) / 2)) ** 2)
            self.eye_y = y * L
            e.location = ((.4 - EYE_U) * L, s * (y - EYE_R + (.0016 - .0004 if eye else .0010)) * L, EYE_Z * L)
            self.balls.append(e)
        self.ball_y = self.balls[0].location[1]

    def lids(self, o):
        """o: 1 open .. 0 shut"""
        i, a, b, n, r0 = self.eye
        self.rest[i] = r0 + n * (eye_relief(a, b, float(np.clip(o, 0, 1))) * smooth(.022, .014, np.hypot(a, b)) * self.L)[:, None]

    def spine(self, t, pitch=0.0, yaw=0.0, amp=None):
        L, A = self.L, self.amp if amp is None else amp
        u = np.linspace(-.02, 1.03, 160)
        env = A * (.10 + 1.05 * np.clip(u - .12, 0, 1) ** 1.7 * 1.55)
        zc = env * np.sin(2 * np.pi * (u * .95 - self.rate * t) + self.phase)
        ang = -np.gradient(zc, u) + pitch * np.clip(u - .25, -.2, 1)      # slope against +X
        yw = yaw * np.clip(u - .25, -.2, 1)
        # integrate the centre line, keep the point u=.4 at the origin
        ds = L * (u[1] - u[0])
        c = np.stack([np.cumsum(q) * ds for q in (-np.cos(ang) * np.cos(yw), np.sin(yw), np.sin(ang))], 1)
        c -= np.array([np.interp(.4, u, c[:, k]) for k in range(3)])
        c[:, 2] += L * np.interp(.4, u, zc)
        return u, c, ang, yw

    def bend(self, P, bu, s):
        """Carry body-space points (at spine parameter bu) onto the bent spine."""
        u, c, ang, yw = s
        x, y, z = P.T
        cx, cy, cz = (np.interp(bu, u, c[:, k]) for k in range(3))
        a, b = np.interp(bu, u, ang), np.interp(bu, u, yw)
        return np.stack([cx + z * np.sin(a) + y * np.sin(b), cy + y * np.cos(b), cz + z * np.cos(a)], 1)

    def nod(self, t, side=1, **kw):
        """Centre of an eye opening at time t, in object space."""
        p = np.array([[0, side * self.eye_y, EYE_Z * self.L]])
        return self.bend(p, np.array([EYE_U]), self.spine(t, **kw))[0]

    def pose(self, t, pitch=0.0, yaw=0.0, amp=None, stiff=0.0):
        """t seconds; pitch/yaw = static spine curvature (radians nose->tail)."""
        s = self.spine(t, pitch, yaw, amp)
        set_verts(self.o, self.bend(self.rest, self.bu, s))
        for e, sd in zip(self.balls, (1, -1)):                    # eyes ride on the bent head
            p = np.array([[0, sd * self.ball_y, EYE_Z * self.L]])
            e.location = self.bend(p, np.array([EYE_U]), s)[0]

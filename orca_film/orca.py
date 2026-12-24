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


def build_mesh(L=7.0, male=False, voxel=.0021):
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
    return dict(white=white, saddle=saddle, groove=groove, bu=u, bth=th)


def orca_material(fog=None, tint=None, extra=None, spec=.14):
    m, N = material("orca_skin")
    pos = N.n("ShaderNodeTexCoord", out="Object")
    wob = N.m("MULTIPLY", N.m("SUBTRACT", N.noise(pos, 2.2, 4), .5), .010)
    wm = N.step(-.0010, .0010, N.m("ADD", N.attr("white"), wob))
    sm_ = N.m("MULTIPLY", N.step(-.004, .010, N.m("ADD", N.attr("saddle"), N.m("MULTIPLY", wob, 2.0))), .8)
    mott = N.noise(pos, 5, 6, .65)
    black = N.mix(mott, (.006, .007, .009), (.022, .025, .030))
    white = N.mix(mott, (.62, .66, .66), (.86, .88, .86))
    col = N.mix(sm_, black, N.mix(mott, (.10, .115, .125), (.24, .26, .27)))
    col = N.mix(wm, col, white)
    col = N.mix(N.m("MULTIPLY", N.attr("groove"), .85), col, (.01, .01, .012))
    # faint scars
    sc = N.v("MULTIPLY", pos, (1.2, 9, 9))
    scr = N.step(.70, .76, N.noise(sc, 1.6, 2, .4))
    col = N.mix(N.m("MULTIPLY", scr, .035), col, (.4, .42, .43))
    if tint:
        col = tint(N, col)
    b = N.bump(N.noise(pos, 26, 4), .10, .01)
    sh = N.n("ShaderNodeBsdfPrincipled", {
        "Base Color": col, "Roughness": N.m("ADD", .24, N.m("MULTIPLY", mott, .16)),
        "Specular IOR Level": spec, "Normal": b})
    if extra:
        sh = N.n("ShaderNodeAddShader", {0: sh, 1: extra(N)})
    output(N, fog(N, sh) if fog else sh)
    return m


class Orca:
    """One animated animal. Call .pose(t) each frame to deform the body."""
    cache = {}

    def __init__(self, name, mat, L=7.0, male=False, phase=0.0, rate=.55, amp=.055, lod=0):
        key = (male, lod)
        if key not in Orca.cache:
            Orca.cache[key] = build_mesh(1.0, male, (.0021, .0042)[lod])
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
        eye_m, N = material("orca_eye")
        output(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": (.004, .003, .003), "Roughness": .05}))
        for s in (1, -1):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=.0036 * L, segments=20, ring_count=12)
            e = bpy.context.object
            e.data.materials.append(eye_m); e.data.shade_smooth()
            e.parent = self.o
            e.location = ((.4 - .108) * L, s * (float(fw(.108)) - .0012) * L, -.0035 * L)

    def pose(self, t, pitch=0.0, yaw=0.0, amp=None, stiff=0.0):
        """t seconds; pitch/yaw = static spine curvature (radians nose->tail)."""
        L, A = self.L, self.amp if amp is None else amp
        n = 160
        u = np.linspace(-.02, 1.03, n)
        env = A * (.10 + 1.05 * np.clip(u - .12, 0, 1) ** 1.7 * 1.55)
        ph = 2 * np.pi * (u * .95 - self.rate * t) + self.phase
        zc = env * np.sin(ph)
        ang = -np.gradient(zc, u)                       # slope against +X
        ang = ang + pitch * np.clip(u - .25, -.2, 1)
        yw = yaw * np.clip(u - .25, -.2, 1)
        # integrate the centre line, keep the point u=.4 at the origin
        tx, ty, tz = -np.cos(ang) * np.cos(yw), np.sin(yw), -np.sin(ang) * -1
        ds = L * (u[1] - u[0])
        c = np.stack([np.cumsum(q) * ds for q in (tx, ty, tz)], 1)
        c -= np.array([np.interp(.4, u, c[:, k]) for k in range(3)])
        c[:, 2] += L * np.interp(.4, u, zc)
        x, y, z = self.rest.T
        cx, cy, cz = (np.interp(self.bu, u, c[:, k]) for k in range(3))
        a, b = np.interp(self.bu, u, ang), np.interp(self.bu, u, yw)
        # flippers feather gently
        out = np.stack([cx + z * np.sin(a) * 1.0 + y * np.sin(b), cy + y * np.cos(b), cz + z * np.cos(a)], 1)
        set_verts(self.o, out)

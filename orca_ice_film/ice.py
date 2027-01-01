"""The place of this film: sea ice seen from below, an iceberg that goes down into the blue, and the white world above.
One map says where the sea is open (leads, the hole, the rim of the iceberg); the ice, the light and the snow all follow it."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.interpolate import PchipInterpolator
from common import *
import creatures

fbm = lru_cache(None)(creatures.fbm)

HOLE = np.array([.3, 42.0])                                             # the opening he leaps through
X0, X1, Y0, Y1, Q = -46.0, 46.0, -40.0, 76.0, .1                         # the map, metres, and its step
LEADS = [(((-15, 12.2), (-6, 14.2), (1, 13.6), (8, 15.4), (18, 14.6)), .85),  # the crack the penguins dive through
         (((6.5, -38), (4.2, -20), (5.2, -8), (3.0, 1), (8, 9), (18, 14.6)), .62), (((-46, -6), (-24, -2), (-12, -9), (4.2, -20)), .5),
         (((20, 26), (9, 27.5), (2, 25.2), (-9, 29)), .55), (((3, 46), (11, 53), (24, 57), (46, 66)), 1.1), (((18, 14.6), (30, 30), (46, 34)), .6)]


def face(y):
    """x of the iceberg's wall along our way (it stands on the left)."""
    y = np.asarray(y, float)
    return -6.9 - 17 * smooth(23.5, 16.0, y) ** 1.4 + 1.1 * np.sin(y * .33 + .6) + .5 * np.sin(y * .81) - 9 * smooth(37, 47, y)


@lru_cache(1)
def maps():
    """(distance to open water, open 0/1) on the grid."""
    x, y = np.arange(X0, X1, Q), np.arange(Y0, Y1, Q)
    X, Y = np.meshgrid(x, y, indexing="ij")
    w1, w2, w3 = (gaussian_filter(fbm(1024, 2.6, s), 1, mode="wrap") for s in (61, 62, 63))
    smp = lambda F, q: map_coordinates(F, [(X * q + 300) % 1024, (Y * q + 500) % 1024], order=1, mode="wrap")
    wx, wy = smp(w1, 9) * .55 + smp(w1, 60) * .10, smp(w2, 9) * .55 + smp(w2, 60) * .10
    PX, PY = X + wx, Y + wy
    op = np.hypot((PX - HOLE[0]) / 5.0, (PY - HOLE[1]) / 5.6) < 1
    for pts, hw in LEADS:
        for a, b in zip(pts[:-1], pts[1:]):
            a, b = np.array(a, float), np.array(b, float); d = b - a; t = np.clip(((PX - a[0]) * d[0] + (PY - a[1]) * d[1]) / (d @ d), 0, 1)
            op |= np.hypot(PX - a[0] - t * d[0], PY - a[1] - t * d[1]) < hw * (1 + .45 * smp(w3, 5))
    f = face(Y) + .3 * wx
    op |= (X < f + 1.15 + .5 * smp(w3, 11)) & (X > f - 3) & (Y > 15) & (Y < 75)      # the sea has melted a moat round the iceberg
    return distance_transform_edt(~op) * Q, op


def look(F, x, y, fill, order=1):
    return map_coordinates(F, [(np.asarray(x) - X0) / Q, (np.asarray(y) - Y0) / Q], order=order, mode="constant", cval=fill)


@lru_cache(1)
def shore():
    """Distance to the edge of the ice without the steps of the grid: positive under the ice, negative over open water."""
    op = maps()[1]; d = distance_transform_edt(~op) - distance_transform_edt(op)
    return (gaussian_filter(np.clip(d * Q, -3, 9), 1.6)).astype(np.float32)


@lru_cache(1)
def _soft():
    return gaussian_filter(maps()[1].astype(np.float32), 2.0)


def light(x, y):
    """Share of the sun that gets through at a point of the surface: all in the openings, little through the ice."""
    return .07 + .93 * np.clip(look(_soft(), x, y, 0.0), 0, 1)


def underside(x, y):
    """Depth of the ice at a place (negative = below the sea level), and how thin it is 0..1."""
    A, B, C = fbm(1024, 2.6, 71), fbm(1024, 3.0, 72), gaussian_filter(fbm(1024, 2.2, 73), 1.2, mode="wrap")
    s = lambda F, q, o: map_coordinates(F, [(x * q + o) % 1024, (y * q + 2 * o) % 1024], order=1, mode="wrap")
    d = look(shore(), x, y, 9.0) + .035 * s(C, 60, 30)
    rough = s(A, 12, 50) * .16 + s(C, 42, 9) * .050
    keel = np.clip(1 - np.abs(s(B, 7.5, 200)) * 2.3, 0, 1) ** 2.2                       # broken ice pushed down where floes collided
    blocks = np.round(s(C, 26, 400) * 2.2) / 2.2
    dome = s(B, 5, 700)
    z = -(.95 + .24 * dome + rough + keel * (1.05 + .30 * blocks) * smooth(.3, 2.5, d))
    edge = smooth(.02, .55, d + .10 * s(C, 50, 20))
    thin = np.clip(np.exp(-d / .9) + .35 * smooth(.3, 1.4, dome) + .20 * s(A, 20, 90) - .55 * keel, 0, 1)
    return np.where(d <= 0, .25 + np.minimum(-d, .1) * 2, lerp(.25, z, edge)), thin


def _axis(a, b, c0, c1, fine, grow):
    """Positions from a to b, `fine` apart between c0 and c1, then wider and wider."""
    m = list(np.arange(c0, c1 + fine, fine)); s = fine
    while m[-1] < b:
        s *= grow; m.append(m[-1] + s)
    s = fine
    while m[0] > a:
        s *= grow; m.insert(0, m[0] - s)
    return np.array(m)


def ice_material(fog, tint, name="ice_below"):
    """Ice glows with the daylight that soaks through it: bright turquoise where it is thin, dark blue under ridges and snow."""
    m, N = material(name); p = N.n("ShaderNodeNewGeometry", out="Position"); thin = N.attr("thin"); z = N.xyz(p)[2]
    n1, n2, n3 = N.noise(p, .55, 6, .62), N.noise(p, 3.2, 6, .66), N.noise(p, 15, 4, .6)
    t = N.m("ADD", thin, N.m("ADD", N.m("MULTIPLY", N.m("SUBTRACT", n1, .5), .9), N.m("MULTIPLY", N.m("SUBTRACT", n2, .5), .45)))
    t = N.m("SUBTRACT", t, N.m("MULTIPLY", N.step(-1.3, -2.8, z), .30))
    c = N.mix(N.step(-.25, .38, t), (.004, .026, .052), (.022, .135, .215)); c = N.mix(N.step(.30, .95, t), c, (.34, .72, .78))
    bub = N.step(.60, .72, n3); c = N.mix(N.m("MULTIPLY", bub, .30), c, (.30, .58, .62))                          # frozen-in bubbles
    alg = N.step(.58, .74, N.noise(N.v("ADD", p, (9, 4, 2)), 1.1, 6, .7)); c = N.mix(N.m("MULTIPLY", alg, .42), c, (.075, .085, .035))         # brown ice algae
    v = N.n("ShaderNodeTexVoronoi", {"Vector": N.v("ADD", p, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": p, "Scale": 2.0, "Detail": 3}, out="Color"), scale=.5)), "Scale": 1.9}, out="Distance", feature="SMOOTH_F1")
    h = N.m("ADD", N.m("MULTIPLY", v, .11), N.m("ADD", N.m("MULTIPLY", n2, .07), N.m("MULTIPLY", n3, .018)))                                   # melt cups
    nb = N.bump(h, .9, 1.0)
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": tint(N, N.mix(n2, (.30, .42, .46), (.62, .72, .74))), "Roughness": .42, "Specular IOR Level": .35, "Normal": nb})
    facing = N.m("MAXIMUM", N.v("DOT_PRODUCT", nb, (.25, .45, -.86)), 0)                                           # the glow is uneven too: cups shade each other
    sh = N.n("ShaderNodeAddShader", {0: sh, 1: N.emit(c, N.m("MULTIPLY", N.m("ADD", .30, N.m("MULTIPLY", facing, .95)), N.value("iceglow", 1.0)))})
    sh = fog(N, sh)
    output(N, N.n("ShaderNodeMixShader", {0: N.n("ShaderNodeLightPath", out="Is Shadow Ray"), 1: sh, 2: N.n("ShaderNodeBsdfTransparent", {"Color": (.10, .20, .24, 1)})}))
    return m


def ceiling(fog, tint, ys=(-16, 50), fine=.085):
    """The sheet over our heads, with open leads, pressure ridges and hanging stalks of ice."""
    x, y = _axis(-260, 260, -9, 9, fine, 1.035), _axis(-240, 300, ys[0], ys[1], fine * 1.15, 1.04)
    X, Y = np.meshgrid(x, y, indexing="ij")
    px, py = X.ravel(), Y.ravel(); S = shore(); d = look(S, px, py, 9.0)
    F = grid_faces(len(x), len(y)); F = F[(d[F] > -.02).any(1)][:, ::-1]
    for _ in range(3):                                                       # the last row of points slides back onto the edge itself: a clean line, no steps
        d = look(S, px, py, 9.0); e = .05; gx, gy = (look(S, px + e, py, 9.0) - look(S, px - e, py, 9.0)) / (2 * e), (look(S, px, py + e, 9.0) - look(S, px, py - e, 9.0)) / (2 * e)
        k = np.where(d < -.02, np.clip(-.02 - d, 0, .2), 0) / np.maximum(np.hypot(gx, gy), .5); px, py = px + k * gx, py + k * gy
    X, Y = px.reshape(X.shape), py.reshape(Y.shape); z, thin = underside(px, py)
    inside = (X.ravel() < face(Y.ravel()) - 1.0) & (Y.ravel() > 18) & (Y.ravel() < 70); F = F[~inside[F].all(1)]      # the iceberg stands there
    mat = ice_material(fog, tint); o = mesh_obj("ceiling", np.stack([X.ravel(), Y.ravel(), z], 1), F, mat); set_attr(o, "thin", thin)
    r = np.random.default_rng(6); V, G, T, off = [], [], [], 0
    while len(V) < 150:                                                      # stalactites where brine sinks out of the ice
        cx, cy = r.uniform(-11, 11), r.uniform(ys[0], ys[1]); z0 = float(underside(np.array([cx]), np.array([cy]))[0][0])
        if z0 > -.6:
            continue
        L = r.uniform(.15, .9) * (1.6 if r.uniform() < .12 else 1); w = L * r.uniform(.07, .13); q = np.linspace(0, 1, 12); an = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        rr = w * ((1 - q) ** .8 + .9 * np.exp(-q * 14)) * (1 + .15 * np.sin(q * 30 + cx)) + .004
        c = np.stack([cx + .06 * L * np.sin(q * 5 + cy), cy + .06 * L * np.cos(q * 4 + cx), z0 + .12 - L * q], 1)
        V.append((c[:, None] + np.stack([np.cos(an), np.sin(an), 0 * an], 1)[None] * rr[:, None, None]).reshape(-1, 3)); G.append(grid_faces(12, 10, True) + off); T.append(np.repeat(.35 + .6 * q, 10)); off += 120
    o = mesh_obj("stalks", np.concatenate(V), np.concatenate(G), mat); set_attr(o, "thin", np.concatenate(T))


def berg(fog, tint):
    """The drowned wall of the iceberg: melt cups, long flutes, clear blue veins, daylight fading with depth."""
    y = _axis(-90, 90, 15, 52, .10, 1.06); z = -_axis(-1.2, 48, -1.0, 12, .12, 1.05)
    Y, Z = np.meshgrid(y, z, indexing="ij"); A, B = fbm(1024, 2.7, 81), fbm(1024, 2.3, 82)
    s = lambda F, qy, qz, o: map_coordinates(F, [(Y * qy + o) % 1024, (Z * qz + o) % 1024], order=1, mode="wrap")
    flute = np.abs(s(B, 11, 1.6, 90)) ** .7
    q = 1 / np.sqrt(1 + (1.3 * np.gradient(face(y), y)[:, None]) ** 2)                                        # where the wall turns away, sideways bumps would become spikes
    X = face(Y) + 1.1 * s(A, 5, 6, 10) + q * (.30 * s(A, 24, 20, 70) - .42 * flute + .05 * s(B, 60, 50, 30))
    X += 1.3 * np.exp(-((Z + 3.4) / 1.9) ** 2) - .9 * np.exp(-((Z + .3) / .55) ** 2) - .030 * np.maximum(-Z - 5, 0) ** 1.35            # a foot of ice under the waterline, undercut at it
    m, N = material("berg"); p = N.n("ShaderNodeNewGeometry", out="Position"); px, py, pz = N.xyz(p)
    n1, n2, n3 = N.noise(p, .35, 7, .6), N.noise(p, 2.4, 6, .65), N.noise(p, 14, 4, .6)
    dp = N.m("ADD", pz, N.m("MULTIPLY", N.m("SUBTRACT", n1, .5), 5.0))
    c = N.mix(N.step(-30, -9, dp), (.002, .020, .052), (.008, .085, .175)); c = N.mix(N.step(-10.5, -3.5, dp), c, (.030, .225, .340)); c = N.mix(N.step(-4.2, -.2, dp), c, (.26, .66, .74))
    lay = N.m("SINE", N.m("ADD", N.m("MULTIPLY", N.m("ADD", pz, N.m("MULTIPLY", py, .22)), 5.5), N.m("MULTIPLY", n1, 9)))                # old snow layers, tilted
    c = N.mix(N.m("MULTIPLY", N.step(.55, .95, lay), .30), c, N.v("SCALE", c, scale=1.7))
    vein = N.step(.030, .006, N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(N.v("MULTIPLY", p, (1, 1, .55)), .42, 3, .5), .5))); c = N.mix(N.m("MULTIPLY", vein, .8), c, N.mix(.35, c, (.0, .10, .26)))
    c = N.mix(N.m("MULTIPLY", N.step(.62, .74, n3), .22), c, (.30, .56, .60))
    v = N.n("ShaderNodeTexVoronoi", {"Vector": N.v("ADD", p, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": p, "Scale": 1.4, "Detail": 3}, out="Color"), scale=.7)), "Scale": 2.3, "Smoothness": .35}, out="Distance", feature="SMOOTH_F1")
    nb = N.bump(N.m("ADD", N.m("MULTIPLY", v, .20), N.m("ADD", N.m("MULTIPLY", n2, .08), N.m("MULTIPLY", n3, .012))), .85, 1.0)
    fc = N.m("MAXIMUM", N.v("DOT_PRODUCT", nb, (.62, .25, .74)), 0)
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": tint(N, N.mix(n2, (.42, .55, .60), (.78, .86, .88))), "Roughness": .30, "Specular IOR Level": .45, "Normal": nb})
    output(N, fog(N, N.n("ShaderNodeAddShader", {0: sh, 1: N.emit(c, N.m("ADD", .30, N.m("MULTIPLY", fc, 1.0)))})))
    return mesh_obj("berg", np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(len(y), len(z)), m)


# ================================================================== the white world above
def snow_material(haze, k=.00006, name="snow_top", dist=.055):
    m, N = material(name); p = N.n("ShaderNodeNewGeometry", out="Position"); z = N.xyz(p)[2]
    n1, n2, n3 = N.noise(N.v("MULTIPLY", p, (.55, 1.6, 1)), .9, 7, .62), N.noise(p, 9, 4, .6), N.noise(p, .05, 5, .6)
    col = N.mix(N.m("MULTIPLY", N.step(.45, .75, n3), .25), (.80, .84, .89), (.62, .72, .82))
    low = N.step(.24, .02, N.m("ADD", z, N.m("MULTIPLY", N.m("SUBTRACT", n2, .5), .12))); col = N.mix(low, col, (.22, .50, .60))      # wet blue ice at the edge of the water
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": N.m("SUBTRACT", .85, N.m("MULTIPLY", low, .55)), "Specular IOR Level": .25, "Normal": N.bump(N.m("ADD", n1, N.m("MULTIPLY", n2, .10)), .9, dist)})
    sh = N.n("ShaderNodeAddShader", {0: sh, 1: N.emit((.02, .05, .07), .5)})                                                # light wandering inside the snow
    output(N, haze(N, sh, k)); return m


def _cols(haze, k):
    m, N = material("berg_top"); p = N.n("ShaderNodeNewGeometry", out="Position"); z = N.xyz(p)[2]; nz = N.xyz(N.n("ShaderNodeNewGeometry", out="True Normal"))[2]
    a, b = N.noise(N.v("MULTIPLY", p, (1, 1, .30)), .13, 7, .66), N.noise(p, .55, 6, .65); lay = N.noise(N.v("MULTIPLY", p, (.04, .04, 1)), .55, 4, .6)
    wall = N.mix(N.step(.35, .70, a), (.34, .58, .74), (.66, .80, .88)); wall = N.mix(N.m("MULTIPLY", N.step(.56, .64, lay), .35), wall, (.24, .50, .70))
    crack = N.step(.022, .004, N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(N.v("MULTIPLY", p, (1, 1, .22)), .085, 3, .5), .5))); wall = N.mix(N.m("MULTIPLY", crack, .7), wall, (.12, .42, .70))
    wall = N.mix(N.step(5, .5, N.m("ADD", z, N.m("MULTIPLY", b, 3))), wall, (.06, .32, .44))
    col = N.mix(N.step(.45, .75, N.m("ADD", nz, N.m("MULTIPLY", N.m("SUBTRACT", b, .5), .3))), wall, (.84, .87, .91))
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .6, "Specular IOR Level": .3, "Normal": N.bump(N.m("ADD", a, N.m("MULTIPLY", b, .5)), .9, 1.1)})
    output(N, haze(N, N.n("ShaderNodeAddShader", {0: sh, 1: N.emit(N.v("SCALE", wall, scale=.16))}), k)); return m


def table_berg(haze, cx, cy, W, D, H, seed, turn=0.0, k=.00006):
    """A tabular iceberg: a slab of ice shelf with sheer, cracked cliffs."""
    A, B = fbm(1024, 2.6, seed), fbm(1024, 2.0, seed + 1); nu, nv = 900, 70
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False); c, s_ = np.cos(u), np.sin(u); e = (np.abs(c) ** 5 + np.abs(s_) ** 5) ** -.2
    f = lambda F, q, o, v=0: map_coordinates(F, [(c * q + 300 + o) % 1024, (s_ * q + 500 + v) % 1024], order=1, mode="wrap")
    R = e * (1 + .10 * f(A, 60, 0) + .013 * np.round(f(B, 60, 70) * 1.6) + .004 * f(B, 210, 20)); rows = []
    for v in np.linspace(0, 1, nv):
        z = -3 + (H + 3) * v; w = (1 + .010 * f(B, 120, 9, v * 46) + .004 * f(B, 300, 90, v * 110)) * (1 - .035 * np.exp(-((z - .6) / 1.6) ** 2)) * (1 - .02 * v)
        rows.append(np.stack([c * R * w * W / 2, s_ * R * w * D / 2, np.full(nu, z) + (v > .98) * .012 * H * f(A, 22, 30)], 1))
    for q in (.985, .95, .8, .5, .2, .01):
        x, y = c * R * q * W / 2, s_ * R * q * D / 2
        rows.append(np.stack([x, y, H * (1 + .03 * np.sin(x / W * 5 + seed) * np.cos(y / D * 4)) + (.012 * H * f(A, 22 * q, 30)) + .6 * (1 - q)], 1))
    V = np.concatenate(rows); ct, st = np.cos(turn), np.sin(turn)
    V = np.stack([cx + V[:, 0] * ct - V[:, 1] * st, cy + V[:, 0] * st + V[:, 1] * ct, V[:, 2]], 1)
    o = mesh_obj("table", V, grid_faces(len(rows), nu, True)[:, ::-1], bpy.data.materials.get("berg_top") or _cols(haze, k)); return o


def peak_berg(haze, cx, cy, R, H, seed, peaks, k=.00006, mat=None, nu=420, rough=1.0):
    """An old iceberg that has rolled and melted into spires; also used, much larger, for the mountains."""
    A, B = fbm(1024, 2.7, seed), fbm(1024, 2.3, seed + 1); u = np.linspace(-1, 1, nu); X, Y = np.meshgrid(u, u, indexing="ij"); d = np.hypot(X, Y)
    f = lambda F, q, o: map_coordinates(F, [(X * q + o) % 1024, (Y * q + o) % 1024], order=1, mode="wrap")
    sh = np.clip(1.0 - d * (1 + .18 * f(A, 50, 9)), 0, 1) * smooth(.98, .8, np.maximum(np.abs(X), np.abs(Y)))
    z = sum(h * np.clip(1 - (((X - x) / w) ** 2 + ((Y - y) / w) ** 2) ** .5 * (1 + .22 * rough * f(B, 70 * rough ** .5, 20 + 90 * i)), 0, 1) ** 1.25 for i, (x, y, w, h) in enumerate(peaks))
    z = H * (z * (.80 + .20 * (1 - np.abs(f(B, 120, 300)))) + .05 * rough * f(A, 160, 77) * smooth(0, .2, z)) + H * .07 * smooth(0, .25, sh)
    z = np.where(sh > 0, z * smooth(0, .05, sh), 0) - .25 * H * smooth(.03, 0, sh) - .5
    return mesh_obj("peak", np.stack([cx + X * R, cy + Y * R, z], -1).reshape(-1, 3), grid_faces(nu, nu), mat or bpy.data.materials.get("berg_top") or _cols(haze, k))


def top(x, y):
    """Height of the snow."""
    if np.ndim(x) == 0:
        return float(top(np.array([x]), np.array([y]))[0])
    x, y = np.asarray(x, float), np.asarray(y, float); A, B, C = fbm(1024, 2.5, 91), fbm(1024, 2.9, 92), fbm(1024, 2.0, 93)
    s = lambda F, q, o: map_coordinates(F, [(x * q + o) % 1024, (y * q + 2 * o) % 1024], order=1, mode="wrap"); r = np.hypot(x - HOLE[0], y - HOLE[1])
    d = look(shore(), x, y, 9.0)
    far = s(B, 1.1, 33) * 5 + 4.4 + 9 * smooth(60, 25, r)                                               # further out, leads from a second map
    d = np.minimum(d, np.maximum(far, -.01))
    ridge = np.clip(1 - np.abs(s(B, 2.6, 500)) * 3.2, 0, 1) ** 1.6 * (.55 + .20 * np.round(s(C, 31, 7) * 1.6) + .12 * s(C, 90, 60)) * smooth(9, 24, r) * (1 + 1.2 * smooth(40, 200, r))
    z = .34 + .06 * s(A, 10, 10) + .014 * s(C, 34, 70) + .10 * s(B, 3, 120) + np.maximum(ridge, 0) * 1.3
    return np.where(d <= 0, -.6, lerp(-.10, z, smooth(.0, .20, d + .05 * s(C, 40, 5))))


def above(haze):
    """Pack ice out to the horizon, with the same hole as below."""
    r = np.concatenate([np.geomspace(3.0, 30, 330), np.geomspace(30.3, 9000, 300)]); an = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    X, Y = HOLE[0] + np.outer(r, np.cos(an)).ravel(), HOLE[1] + np.outer(r, np.sin(an)).ravel(); z = top(X, Y)
    F = grid_faces(len(r), len(an), True); F = F[(z[F] > -.3).any(1)]
    return mesh_obj("pack", np.stack([X, Y, z], 1), F, snow_material(haze))

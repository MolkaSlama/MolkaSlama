"""A coral reef in the tropics: sea floor, corals, reef fish and moon jellies, all numpy geometry."""
import numpy as np
from common import *
from creatures import fbm, gaussian_filter, map_coordinates
from creature import tube, _cap


# ================================================================== the ground
class Ground:
    """A sand channel winds between coral ridges, then the reef ends and the wall falls into the blue."""

    def __init__(self, edge=34.0, seed=6, top=-7.2):
        self.A, self.B = fbm(1024, 3.4, seed), gaussian_filter(fbm(1024, 2.9, seed + 1), 1.6, mode="wrap") * 1.15
        self.edge, self.top = edge, top

    def lane(self, y):
        return 1.5 * np.sin(np.asarray(y, float) * .13 + .4) + .8 * np.sin(np.asarray(y, float) * .31)

    def n(self, F, x, y, s):
        return map_coordinates(F, [np.ravel(x) * s % 1024, np.ravel(y) * s % 1024], order=1, mode="wrap").reshape(np.shape(x))

    def sand(self, x, y):
        """1 on the sand of the channel, 0 on the reef."""
        d = np.abs(x - self.lane(y)) + .9 * self.n(self.A, x, y, 9) + .35 * self.n(self.B, x, y, 34)
        side = smooth(.75, 1.25, self.n(self.A, x + 400, y, 6))                                     # a few sandy hollows elsewhere
        return np.maximum(smooth(2.7, 1.5, d), .9 * side) * smooth(self.edge - 2, self.edge - 6, y)

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        s = self.sand(x, y); far = np.abs(x - self.lane(y))
        h = self.top - 2.6 + (1 - s) * (.75 + .85 * smooth(2, 9, far) + .95 * self.n(self.A, x, y, 7) * smooth(1.2, 5, far) + .32 * self.n(self.B, x, y, 26)) + .05 * self.n(self.B, x, y, 60) * (1 - s)
        h += 2.2 * smooth(7, 22, far) * (.6 + .5 * self.n(self.A, x, y + 200, 5))
        e = y - self.edge - 1.8 * self.n(self.A, x, y * 0 + 77, 8) - .5 * self.n(self.B, x, y * .3, 30)
        return np.minimum(h, -5.4) - 34 * smooth(-1.0, 9.5, e) - .10 * np.maximum(e, 0)

    def mesh(self, mat, x=(-42, 42), y=(-42, 62), nu=560, nv=760):
        u = np.linspace(-1, 1, nu); gx = (x[0] + x[1]) / 2 + (x[1] - x[0]) / 2 * (.45 * u + .55 * u ** 3)      # finest near the swimmer
        X, Y = np.meshgrid(gx, np.linspace(*y, nv), indexing="ij")
        o = mesh_obj("ground", np.stack([X, Y, self(X, Y)], -1).reshape(-1, 3), grid_faces(nu, nv), mat)
        set_attr(o, "sand", self.sand(X, Y).ravel())
        return o


def ground_material(fog, tint):
    m, N = material("reefrock")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
    a, b, f = N.noise(pos, .9, 7, .62), N.noise(pos, 3.4, 6, .65), N.noise(pos, 26, 5, .65)
    # living crust: every patch is another growth
    q = N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": 3.0, "Detail": 4}, out="Color"), scale=.7))
    vo = N.n("ShaderNodeTexVoronoi", {"Vector": q, "Scale": 2.1}, out=None, feature="F1")
    c1, c2, c3 = N.xyz(vo.outputs["Color"])
    col = N.mix(N.step(.3, .7, a), (.085, .070, .050), (.23, .19, .135))
    for ch, lo, hi, A, B in ((c1, .70, .74, (.20, .060, .085), (.36, .15, .18)), (c2, .74, .78, (.12, .10, .025), (.30, .24, .06)), (c3, .78, .82, (.09, .045, .13), (.21, .13, .27)), (c1, .16, .12, (.24, .085, .025), (.42, .19, .05))):
        col = N.mix(N.m("MULTIPLY", N.step(lo, hi, ch), .85), col, N.mix(f, A, B))
    turf = N.m("MULTIPLY", N.step(.50, .64, b), N.step(.55, .9, nz))
    col = N.mix(N.m("MULTIPLY", turf, .6), col, N.mix(f, (.060, .070, .022), (.16, .16, .055)))
    col = N.mix(N.m("MULTIPLY", N.step(.40, .30, f), .55), col, (.020, .020, .018))                                       # holes
    rock = N.m("ADD", N.m("MULTIPLY", f, .10), N.m("ADD", N.m("MULTIPLY", b, .20), N.m("MULTIPLY", vo.outputs["Distance"], -.05)))
    # white coral sand, combed into ripples by the swell
    w = N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": 1.1, "Detail": 2}, out="Color"), scale=.55))
    x, y, _ = N.xyz(w)
    rip = N.m("POWER", N.m("ADD", .5, N.m("MULTIPLY", N.m("SINE", N.m("ADD", N.m("MULTIPLY", y, 34), N.m("MULTIPLY", x, 6))), .5)), .8)
    grain = N.noise(pos, 120, 3, .6)
    sc = N.mix(N.m("ADD", N.m("MULTIPLY", rip, .5), N.m("MULTIPLY", grain, .5)), (.47, .43, .35), (.74, .70, .60))
    s = N.step(.35, .65, N.m("ADD", N.attr("sand"), N.m("MULTIPLY", N.m("SUBTRACT", b, .5), .8)))
    col = tint(N, N.mix(s, col, sc))
    h = N.mix(s, N.n("ShaderNodeCombineColor", {0: rock}), N.n("ShaderNodeCombineColor", {0: N.m("ADD", N.m("MULTIPLY", rip, .016), N.m("MULTIPLY", grain, .003))}))
    h = N.n("ShaderNodeSeparateColor", {0: h}, out="Red")
    output(N, fog(N, N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .9, "Specular IOR Level": .1, "Normal": N.bump(h, .9, 1.0)})))
    return m


# ================================================================== corals
def _tubes(A, B, ra, rb, k=6):
    """Many short round branches from A to B with domed ends, as one mesh. Returns V, F, height share 0..1."""
    d = B - A; L = np.linalg.norm(d, axis=1, keepdims=True); d = d / np.maximum(L, 1e-6)
    u = np.cross(d, np.where(np.abs(d[:, 2:3]) < .9, [[0, 0, 1.0]], [[1.0, 0, 0]])); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(d, u)
    an = np.linspace(0, 2 * np.pi, k, endpoint=False)
    ring = u[:, None] * np.cos(an)[None, :, None] + v[:, None] * np.sin(an)[None, :, None]
    rows = [(0, 1.0, 0), (.5, .5, 0), (1, 0, 0), (1, 0, .75)]                                   # last row closes the tip
    V, T = [], []
    for s, w, tip in rows:
        r = (ra * w + rb * (1 - w))[:, None, None] * (.45 if tip else 1)
        V.append((A + (B - A) * s + d * (rb[:, None] * tip))[:, None] + ring * r); T.append(np.full((len(A), k), s if not tip else 1.0))
    V = np.stack(V, 1).reshape(-1, 3); T = np.stack(T, 1).ravel(); n = len(A)
    F = (grid_faces(4, k, True)[None] + np.arange(n)[:, None, None] * 4 * k).reshape(-1, 4)
    cap = (np.arange(k)[None] + 3 * k + np.arange(n)[:, None] * 4 * k)
    return V, F, T, cap


def _join(parts):
    V, F, T, off = [], [], [], 0
    for v, f, t in parts:
        V.append(v); T.append(np.broadcast_to(t, len(v))); F += [x + off for x in f]; off += len(v)
    return np.concatenate(V), F, np.concatenate(T)


def table(r, size=1.0, lite=False):
    """Acropora table: a thin plate on a stalk, its top a lawn of small upright fingers."""
    n, k = (12, 36) if lite else (26, 72)
    ph = r.uniform(0, 6.28, 6); an = np.linspace(0, 2 * np.pi, k, endpoint=False)
    rim = 1 + sum(.16 / (i + 1) * np.sin((i + 2) * an + ph[i]) for i in range(6))
    q = np.linspace(.02, 1, n)
    hz = lambda x, y: .10 * (x ** 2 + y ** 2) + .035 * np.sin(4 * x + ph[0]) * np.cos(5 * y + ph[1])
    X, Y = q[:, None] * rim * np.cos(an), q[:, None] * rim * np.sin(an)
    Z = .42 + hz(X, Y)
    top = np.stack([X, Y, Z], -1); bot = np.stack([X * .985, Y * .985, Z - .045 - .14 * (1 - q[:, None]) ** 2], -1)
    V = np.concatenate([top, bot[::-1]]).reshape(-1, 3)
    P, F = _cap(V, 2 * n, k)
    st, sf = tube([(0, 0, -.35), (0, 0, .05), (0, 0, .40)], [.20, .13, .24], n=20, rows=16)
    m = 420 if lite else 2300
    a, b = r.uniform(0, 2 * np.pi, m), np.sqrt(r.uniform(0, 1, m))
    rr = b * np.interp(a, np.append(an, 2 * np.pi), np.append(rim, rim[0])) * .985
    x, y = rr * np.cos(a), rr * np.sin(a)
    A = np.stack([x, y, .415 + hz(x, y)], 1)
    out = np.stack([np.cos(a), np.sin(a), 0 * a], 1) * (b ** 5)[:, None]
    D = out * 1.3 + [0, 0, 1] + r.normal(0, .22, (m, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    L = r.uniform(.045, .095, m)
    tv, tf, tt, cap = _tubes(A, A + D * L[:, None], r.uniform(.013, .018, m) * (2.1 if lite else 1), r.uniform(.007, .011, m) * (2.1 if lite else 1), 4 if lite else 5)
    V, F, T = _join([(P, F, .05), (st, sf, 0.0), (tv, [tf, cap], .15 + .85 * tt)])
    return V * size, F, T


def staghorn(r, stems=16, levels=4, size=1.0, thick=.022, spread=.62, lite=False):
    """Branching Acropora: each branch forks and turns up to the light."""
    A, B, ra, rb, lv = [], [], [], [], []; k_ = 6
    if lite:
        stems, levels, thick, k_ = 13, 3, .030, 4
    an = r.uniform(0, 6.28, stems); q = np.sqrt(r.uniform(0, 1, stems))
    st = [(np.array([.30 * a_ * np.cos(b_), .30 * a_ * np.sin(b_), -.12]), np.array([a_ * np.cos(b_) * 1.1, a_ * np.sin(b_) * 1.1, .8]), thick, 0) for a_, b_ in zip(q, an)]
    while st:
        p, d, w, l = st.pop(); d = d / np.linalg.norm(d)
        L = r.uniform(.17, .30) * (.88 ** l)
        for _ in range(2):                                                                      # two bent segments per branch
            e = p + d * L * .5; w2 = w * .93
            A.append(p); B.append(e); ra.append(w); rb.append(w2); lv.append(l / levels); p, w = e, w2
            d = d + r.normal(0, .12, 3) + [0, 0, .10]; d /= np.linalg.norm(d)
        if l < levels:
            for _ in range(2 + (r.uniform() < .45)):
                st.append((p, d + r.normal(0, spread, 3), w * .90, l + 1))
    V, F, T, cap = _tubes(np.array(A), np.array(B), np.array(ra), np.array(rb), k_)
    lv = np.repeat(lv, 4 * k_)
    return V * size, [F, cap], np.clip(smooth(.55, 1.1, lv + .28 * T) , 0, 1)


def boulder(r, size=1.0, lump=.16, lite=False):
    """Massive coral: a lumpy dome; its brain-like folds are drawn by the material."""
    n, k = (36, 60) if lite else (90, 150)
    a, b = np.linspace(.01, 2.1, n), np.linspace(0, 2 * np.pi, k, endpoint=False)
    D = np.stack([np.sin(a)[:, None] * np.cos(b), np.sin(a)[:, None] * np.sin(b), np.cos(a)[:, None] * np.ones(k)], -1).reshape(-1, 3)
    K = r.normal(0, 2.6, (10, 3)); ph = r.uniform(0, 6.28, 10)
    h = 1 + lump * np.sin(D @ K.T + ph).sum(1) / 3 + .03 * np.sin(D @ (K.T * 3.1) + ph).sum(1) / 3
    V, F = _cap(D * h[:, None] * [1, 1, .78], n, k)
    return V * size * .62, F, np.full(len(V), .5)


def seafan(r, size=1.0, lite=False):
    """Gorgonian: one flat lace of fine branches across the current."""
    A, B, ra, rb = [], [], [], []
    st = [(np.array([0.0, -.05]), np.pi / 2 + a, .020, 0) for a in np.linspace(-.75, .75, 5)]
    cells = {}
    while st:
        p, a, w, l = st.pop(0)
        for _ in range(3):
            a += r.normal(0, .10) + .05 * (np.pi / 2 + .9 * np.arctan2(p[0], p[1] + .35) * -1 - a)
            e = p + .034 * np.array([np.cos(a), np.sin(a)])
            key = (int(e[0] / .017), int(e[1] / .017))
            if cells.get(key, l) != l or np.hypot(e[0] * .95, e[1] - .55) > .72:
                break
            cells[key] = l
            A.append(p); B.append(e); ra.append(w); rb.append(w * .97); p = e; w *= .97
        else:
            if len(A) < 5200:
                g = r.uniform(.30, .55); s = 1 if r.uniform() < .5 else -1
                st.append((p, a + .10 * s, w * .97, id(p) + 1))
                if r.uniform() < .62:
                    st.append((p, a - g * s, max(w * .62, .0034), id(p) + 2))
    A, B = np.array(A), np.array(B)
    f3 = lambda q: np.stack([q[:, 0], .10 * np.sin(q[:, 0] * 2.4 + 1) + .05 * np.sin(q[:, 1] * 3), q[:, 1]], 1)
    V, F, T, cap = _tubes(f3(A), f3(B), np.array(ra), np.array(rb), 4)
    return V * size, [F, cap], np.clip(V[:, 2] * .8, 0, 1)


def sponge(r, size=1.0, lite=False):
    """A cluster of barrel and tube sponges, open at the top."""
    P = []
    for i in range(r.integers(4, 8)):
        a, d = r.uniform(0, 6.28), r.uniform(.06, .30)
        h, w = r.uniform(.35, .95), r.uniform(.06, .115)
        base = np.array([d * np.cos(a), d * np.sin(a), -.1]); lean = np.array([np.cos(a), np.sin(a), 0]) * r.uniform(.05, .35)
        s = np.linspace(0, 1, 26); c = base + lean * (s ** 1.4)[:, None] + np.array([0, 0, h]) * s[:, None]
        wo = w * (.75 + .35 * s + .06 * np.sin(s * 17 + i)); wi = wo * .70
        an = np.linspace(0, 2 * np.pi, 28, endpoint=False); ring = np.stack([np.cos(an), np.sin(an), 0 * an], 1)
        rib = 1 + .045 * np.sin(an * 9 + i)
        out = c[:, None] + ring * (wo[:, None] * rib)[..., None]; inn = c[::-1][:18][:, None] + ring * wi[::-1][:18][:, None, None]
        V, F = _cap(np.concatenate([out, inn]).reshape(-1, 3), 44, 28)
        P.append((V, F, np.concatenate([np.repeat(s, 28), np.full(18 * 28, 0.0), [0, 0]])))
    V, F, T = _join(P)
    return V * size, F, T * .7


def cabbage(r, size=1.0, lite=False):
    """Leaf coral: ruffled plates growing in a whorl."""
    P = []
    for i in range(11):
        n, k = (9, 34) if lite else (26, 60)
        a0, open_ = i * 2.4 + r.uniform(-.3, .3), r.uniform(1.0, 2.0)
        an = a0 + np.linspace(-open_, open_, k); q = np.linspace(.05, 1, n)
        R = (.18 + .055 * i) * (1 + .12 * np.sin(5 * an + i)) * np.cos(np.linspace(-1, 1, k) * 1.35) ** .5
        ruf = .055 * np.sin(an * 8 + i * 2) + .03 * np.sin(an * 17 + i)
        rad = q[:, None] * R; z = .05 + .62 * R * q[:, None] ** 1.5 * (1.25 - .06 * i) + ruf * q[:, None] ** 3 + .012 * i
        z[0] = -.34                                                                            # every leaf runs down into one foot in the rock
        S = np.stack([rad * np.cos(an), rad * np.sin(an), z], -1)
        top, bot = S, S - np.array([0, 0, .016])
        V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
        g = grid_faces(n, k); m = n * k
        e = (n - 1) * k + np.arange(k - 1); rim = np.stack([e, e + 1, e + 1 + m, e + m], 1)
        P.append((V, [g, g[:, ::-1] + m, rim], np.tile(np.repeat(q ** 6, k), 2)))
    V, F, T = _join(P)
    return V * size * 1.35, F, T


# (base dark, base light, tip) for several colour morphs of each kind
MORPHS = dict(
    table=[((.075, .050, .020), (.21, .15, .060), (.50, .42, .24)), ((.12, .080, .030), (.32, .23, .09), (.62, .52, .30)), ((.07, .045, .06), (.20, .14, .17), (.45, .36, .46))],
    staghorn=[((.10, .065, .025), (.30, .20, .075), (.70, .62, .42)), ((.16, .085, .030), (.42, .25, .085), (.80, .66, .40)), ((.045, .055, .12), (.13, .17, .33), (.46, .52, .74)), ((.05, .075, .030), (.16, .22, .080), (.58, .66, .36)), ((.13, .050, .085), (.34, .15, .22), (.74, .56, .62))],
    boulder=[((.12, .080, .030), (.34, .24, .10), (.34, .24, .10)), ((.085, .080, .040), (.23, .22, .11), (.23, .22, .11)), ((.11, .06, .035), (.30, .17, .09), (.30, .17, .09)), ((.075, .050, .085), (.20, .15, .23), (.2, .15, .23))],
    seafan=[((.16, .020, .060), (.40, .060, .15), (.52, .12, .22)), ((.10, .025, .14), (.26, .075, .36), (.38, .14, .46)), ((.32, .10, .012), (.60, .22, .035), (.70, .32, .07)), ((.30, .22, .020), (.58, .44, .06), (.66, .54, .12))],
    sponge=[((.085, .035, .12), (.26, .12, .34), (.34, .19, .42)), ((.30, .19, .015), (.58, .40, .045), (.66, .50, .10)), ((.24, .055, .030), (.46, .13, .070), (.55, .2, .12))],
    cabbage=[((.085, .080, .020), (.28, .26, .060), (.58, .56, .24)), ((.10, .055, .030), (.27, .17, .085), (.52, .40, .25))])


def coral_material(kind, fog, tint):
    """One material per kind; the colour morph comes from the object's colour, so all share one mesh in memory."""
    m, N = material(kind)
    pick = N.n("ShaderNodeSeparateColor", {0: N.n("ShaderNodeObjectInfo", out="Color")}, out="Red")
    (lo, hi, tip), *more = MORPHS[kind]
    for i, ms in enumerate(more):
        k = N.m("GREATER_THAN", pick, i + .5)
        lo, hi, tip = (N.mix(k, a, b) for a, b in zip((lo, hi, tip), ms))
    pos = N.n("ShaderNodeTexCoord", out="Object"); rnd = N.n("ShaderNodeObjectInfo", out="Random")
    f = N.noise(pos, 38, 4, .6); b = N.noise(N.v("ADD", pos, N.v("SCALE", (3, 5, 7), scale=rnd)), 3.2, 5, .6)
    col = N.mix(N.step(.25, .75, N.m("ADD", N.m("MULTIPLY", f, .5), N.m("MULTIPLY", b, .5))), lo, hi)
    col = N.mix(N.m("MULTIPLY", N.step(.35, 1.0, N.attr("tip")), .85), col, tip)
    h = N.m("MULTIPLY", N.noise(pos, 90, 3, .6), .004)
    if kind == "boulder":                                                                      # the folds of a brain coral
        w = N.v("ADD", pos, N.v("SCALE", N.n("ShaderNodeTexNoise", {"Vector": pos, "Scale": 7, "Detail": 2}, out="Color"), scale=.22))
        fold = N.m("ABSOLUTE", N.m("SUBTRACT", N.noise(w, 13, 1, .4), .5))
        fold = N.step(.015, .085, fold)
        col = N.mix(N.m("SUBTRACT", 1, fold), col, N.v("SCALE", lo if not isinstance(lo, tuple) else N.mix(0, lo, lo), scale=.62)); h = N.m("ADD", h, N.m("MULTIPLY", fold, .022))
    col = N.mix(N.m("MULTIPLY", N.step(.60, .72, b), .35), col, (.17, .155, .12))                  # silt and dead patches
    k = N.m("ADD", 1.05, N.m("MULTIPLY", rnd, .7))
    col = tint(N, N.v("SCALE", col, scale=k))
    d = {"Base Color": col, "Roughness": .8, "Specular IOR Level": .15, "Normal": N.bump(h, .9, 1.0)}
    sh = N.n("ShaderNodeBsdfPrincipled", d)
    if kind in ("seafan", "cabbage"):
        sh = N.n("ShaderNodeMixShader", {0: .35, 1: sh, 2: N.n("ShaderNodeBsdfTranslucent", {"Color": col})})
    output(N, fog(N, sh))
    return m


def reef(g, fog, tint, clear, dist, count=2600, span=(-36, 40), half=24, seed=2):
    """Plant the corals. clear(x, y) = greatest height allowed at a place, so nobody swims through a coral.
    dist(x, y) = how close the camera ever comes."""
    r = np.random.default_rng(seed)
    maker = dict(table=table, staghorn=staghorn, boulder=boulder, seafan=seafan, sponge=sponge, cabbage=cabbage)
    share = dict(table=.13, staghorn=.24, boulder=.26, seafan=.13, sponge=.10, cabbage=.14)
    protos = {}
    for kind, f in maker.items():
        for v in range(6):                                                                      # 0-2 in full detail, 3-5 light ones for the distance
            V, F, T = f(np.random.default_rng(seed * 100 + v % 3 + 7 * len(kind)), lite=v > 2)
            o = mesh_obj("proto", V, F, None); set_attr(o, "tip", T)
            o.data.materials.append(bpy.data.materials.get(kind) or coral_material(kind, fog, tint))
            protos[kind, v] = (o.data, np.abs(V[:, :2]).max(), V[:, 2].max(), len(V)); bpy.data.objects.remove(o)
    kinds = list(share); pk = np.array([share[k] for k in kinds]); pk /= pk.sum()
    Bn = fbm(512, 2.4, seed + 9)
    groups = {}
    pts, rad, out = np.zeros((0, 2)), np.zeros(0), []
    tries = 0
    while len(out) < count and tries < count * 40:
        tries += 1
        y = r.uniform(*span); x = float(g.lane(y)) + r.normal(0, .42 * half) if r.uniform() < .75 else r.uniform(-half, half)
        if g.sand(np.array([x]), np.array([y]))[0] > .30:
            continue
        i = r.choice(len(kinds), p=pk); k = kinds[i]
        patch = Bn[int(x * 9) % 512, int(y * 9) % 512]
        if patch > .8 and r.uniform() < .6: k = "staghorn"                                    # corals grow in colonies of one kind
        elif patch < -.9 and r.uniform() < .4: k = "table"
        s = dict(table=r.uniform(.45, 1.25), staghorn=r.uniform(.55, 1.15), boulder=r.uniform(.30, 1.5) ** 1.3, seafan=r.uniform(.6, 1.35), sponge=r.uniform(.5, 1.1), cabbage=r.uniform(.5, 1.2))[k]
        c = int(abs(Bn[int(x * 14 + 90) % 512, int(y * 14) % 512]) * 3 + r.uniform(0, 2.4)) % len(MORPHS[k])
        me, w, h, _ = protos[k, int(r.integers(3)) + 3 * (dist(x, y) > 4.2 + 1.5 * (k == "table"))]
        R = w * s * .66
        if len(pts) and (np.hypot(*(pts - [x, y]).T) < (rad + R) * .72).any():
            continue
        e = .12 * w * s; z = min(float(g(x + p * e, y + q * e)) for p, q in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))           # rooted, also on a slope
        if z + h * s > clear(x, y):
            continue
        e = .25; gx = float(g(x + e, y) - g(x - e, y)) / (2 * e); gy = float(g(x, y + e) - g(x, y - e)) / (2 * e)
        nrm = np.array([-gx, -gy, 1.0]); nrm /= np.linalg.norm(nrm)
        t = .25 if k in ("table", "seafan") else .7
        up = Vector((nrm * t + np.array([0, 0, 1 - t])).tolist()).normalized()
        a = r.uniform(0, 6.28) if k != "seafan" else r.normal(0, .5)
        M = Matrix.Translation((x, y, z - .02)) @ up.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(a, 4, "Z") @ Matrix.Diagonal((s, s, s * r.uniform(.85, 1.15), 1))
        if (me.name, c) not in groups:                                                         # collection instances share one evaluated mesh
            po = bpy.data.objects.new("coral", me); po.color = (c, 0, 0, 1)
            groups[me.name, c] = bpy.data.collections.new("coral"); groups[me.name, c].objects.link(po)
        o = link(bpy.data.objects.new("coral_at", None)); o.instance_type, o.instance_collection = "COLLECTION", groups[me.name, c]; o.matrix_world = M
        pts = np.concatenate([pts, [[x, y]]]); rad = np.append(rad, R); out.append((x, y, z + h * s))
    return np.array(out)


# ================================================================== reef fish
KINDS = [  # length m, height, thickness, name
    (.20, .62, .13, "tang"), (.085, .44, .14, "chromis"), (.11, .36, .14, "anthias"), (.19, .74, .12, "banner"), (.34, .40, .15, "parrot")]


def _fish(h, w):
    u = np.linspace(0, 1, 18); n = 12
    pr = np.interp(u, [0, .06, .18, .36, .55, .74, .86, .92], [.05, .32, .72, 1, .92, .52, .20, .16]) * h / 2
    th = np.interp(u, [0, .06, .18, .36, .55, .74, .86, 1], [.15, .5, .9, 1, .85, .45, .16, .05]) * w / 2
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = .5 - u * .84
    B = np.stack([np.repeat(x[:, None], n, 1), th[:, None] * np.sin(a), pr[:, None] * np.cos(a)], -1).reshape(-1, 3)
    V, F = [B], [grid_faces(18, n, True)]
    U = [np.repeat(u, n)]; off = len(B)

    def sheet(P):
        nonlocal off
        P = np.asarray(P, float); V.append(P.reshape(-1, 3)); F.append(grid_faces(*P.shape[:2]) + off); U.append(np.full(P.shape[0] * P.shape[1], 2.0)); off += P.shape[0] * P.shape[1]
    s = np.linspace(-1, 1, 9)
    sheet([[(x0, 0, z * hh) for z in s] for x0, hh in ((-.33, .08 * h / .5), (-.42, .20 * h / .5))][:1] + [[(-.42 - .10 * abs(z) ** 1.5, 0, z * .23) for z in s]])
    q = np.linspace(.18, .80, 12)
    for sg, k in ((1, .16), (-1, .12)):                                                        # back and belly fins
        q_ = q if sg > 0 else np.linspace(.46, .80, 12)
        base = np.interp(q_, u, pr) * .92
        sheet([[(.5 - a_ * .84, 0, sg * b_) for a_, b_ in zip(q_, base)], [(.5 - a_ * .84 - .05, 0, sg * (b_ + k * h * np.sin(np.pi * np.clip((a_ - q_[0]) / (q_[-1] - q_[0]) * .85 + .15, 0, 1)) ** .6)) for a_, b_ in zip(q_, base)]])
    return np.concatenate(V), np.concatenate(F), np.concatenate(U)


def fish_material(fog, tint):
    m, N = material("reeffish")
    k, u, v, rn = N.attr("kind"), N.attr("u"), N.attr("v"), N.attr("rnd")
    fin = N.m("GREATER_THAN", u, 1.5)
    s = N.step(.30, .55, v)                                                                     # belly .. back
    tang = N.mix(s, (.80, .52, .020), (.72, .40, .010))
    chro = N.mix(s, (.30, .62, .60), (.05, .34, .40))
    anth = N.mix(s, (.78, .32, .22), (.72, .20, .05))
    st = N.m("MAXIMUM", N.m("MULTIPLY", N.step(.17, .19, u), N.step(.36, .34, u)), N.m("MULTIPLY", N.step(.58, .60, u), N.step(.80, .78, u)))
    ban = N.mix(st, (.76, .74, .66), (.012, .012, .014)); ban = N.mix(N.step(.80, .82, u), ban, (.75, .52, .03))
    w = N.n("ShaderNodeAttribute", out="Vector", attribute_name="tone")
    par = N.mix(N.step(.3, .7, N.noise(N.n("ShaderNodeCombineXYZ", {0: u, 1: v, 2: rn}), 9, 3)), (.03, .30, .34), (.32, .20, .36))
    col = tang
    for i, c in ((1, chro), (2, anth), (3, ban), (4, par)):
        col = N.mix(N.m("GREATER_THAN", k, i - .5), col, c)
    eye = N.m("MULTIPLY", N.m("LESS_THAN", N.m("ADD", N.m("POWER", N.m("DIVIDE", N.m("SUBTRACT", u, .115), .034), 2), N.m("POWER", N.m("DIVIDE", N.m("SUBTRACT", v, .60), .085), 2)), 1.0), 1.0)
    col = N.mix(eye, col, (.008, .008, .010))
    col = tint(N, N.v("SCALE", col, scale=N.m("ADD", .75, N.m("MULTIPLY", rn, .4))))
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .38, "Specular IOR Level": .4})
    sh = N.n("ShaderNodeMixShader", {0: N.m("MULTIPLY", fin, .45), 1: sh, 2: N.n("ShaderNodeBsdfTranslucent", {"Color": col})})
    output(N, fog(N, sh))
    return m


class ReefFish:
    """Small groups that potter about above the corals, each kind in its own company."""

    def __init__(self, fog, tint, homes, seed=5):
        """homes: list of (x, y, z, kind, number, radius)."""
        r = np.random.default_rng(seed)
        T = [_fish(h, w) for _, h, w, _ in KINDS]
        self.nv = nv = len(T[0][0]); self.T = np.stack([t[0] for t in T])
        rows = [(np.array([x, y, z]) + r.normal(0, 1, 3) * [R, R, .35 * R], k) for x, y, z, k, n, R in homes for _ in range(n)]
        self.c = np.array([a for a, _ in rows]); self.k = np.array([b for _, b in rows]); n = len(rows)
        self.L = np.array([KINDS[k][0] for k in self.k]) * r.uniform(.75, 1.2, n)
        self.A = r.uniform(.25, .9, (n, 3)) * [1, 1, .22]; self.w = r.uniform(.25, .7, (n, 3)); self.p = r.uniform(0, 6.28, (n, 3))
        self.f = r.uniform(2.2, 4.0, n); self.ph = r.uniform(0, 6.28, n)
        self.o = mesh_obj("fish", np.zeros((n * nv, 3)), (T[0][1][None] + np.arange(n)[:, None, None] * nv).reshape(-1, 4), fish_material(fog, tint))
        set_attr(self.o, "kind", np.repeat(self.k, nv)); set_attr(self.o, "u", np.tile(T[0][2], n)); set_attr(self.o, "rnd", np.repeat(r.uniform(0, 1, n), nv))
        z = self.T[self.k][..., 2]; h = np.array([KINDS[k][1] for k in self.k])[:, None]
        set_attr(self.o, "v", (.5 + z / h).ravel())

    def pose(self, t, flee=None):
        P = lambda s: self.c + self.A * np.sin(self.w * s + self.p)
        p, d = P(t), P(t + .05) - P(t - .05)
        if flee is not None:                                                                     # they make way for the big hunter
            q = p - flee; r = np.linalg.norm(q, axis=1, keepdims=True); p = p + q / r * 1.3 * smooth(3.4, .6, r)
        d[:, 2] *= .5; d /= np.linalg.norm(d, axis=1, keepdims=True)
        a = np.cross([0, 0, 1.0], d); a /= np.linalg.norm(a, axis=1, keepdims=True); u = np.cross(d, a)
        V = self.T[self.k].copy()
        V[..., 1] += .10 * smooth(.25, -.5, V[..., 0]) * np.sin(self.f[:, None] * 2 * np.pi * t + self.ph[:, None] + 5 * V[..., 0])
        V *= self.L[:, None, None]
        set_verts(self.o, (p[:, None] + d[:, None] * V[..., :1] + a[:, None] * V[..., 1:2] + u[:, None] * V[..., 2:]).reshape(-1, 3))


# ================================================================== moon jellies
class Jellies:
    """Moon jellies pulsing in the light. at: list of (x, y, z, radius)."""

    def __init__(self, fog, at, seed=3):
        r = np.random.default_rng(seed)
        self.at = np.asarray(at, float); n = len(at); self.ph = r.uniform(0, 6.28, n); self.f = r.uniform(.55, .8, n)
        self.R = [np.array(Matrix.Rotation(r.uniform(-.5, .5), 3, "X") @ Matrix.Rotation(r.uniform(-.5, .5), 3, "Y") @ Matrix.Rotation(r.uniform(0, 6.28), 3, "Z")) for _ in range(n)]
        self.nr, self.k = 30, 72
        F = [grid_faces(self.nr, self.k, True)]; off = self.nr * self.k
        self.na, self.nl = 4, 26                                                                 # frilled arms
        for i in range(self.na):
            F.append(grid_faces(self.nl, 3) + off); off += self.nl * 3
        self.nt = 90
        F.append((grid_faces(9, 2)[None] + off + np.arange(self.nt)[:, None, None] * 18).reshape(-1, 4)); off += self.nt * 18
        self.nv = off; F = np.concatenate(F)
        m, N = material("jelly")
        fc = N.n("ShaderNodeLayerWeight", {"Blend": .35}, out="Facing"); part = N.attr("part"); go = N.attr("gonad")
        dens = N.m("ADD", .17, N.m("ADD", N.m("MULTIPLY", N.m("POWER", fc, 1.6), .70), N.m("MULTIPLY", go, .55)))
        dens = N.m("ADD", dens, N.m("MULTIPLY", N.m("MULTIPLY", N.attr("ray"), .10), N.m("LESS_THAN", part, .5)))
        dens = N.m("MAXIMUM", dens, N.m("MULTIPLY", part, .32))
        col = N.mix(go, (.62, .80, .92), (.86, .52, .74))
        body = N.n("ShaderNodeMixShader", {0: .5, 1: N.n("ShaderNodeBsdfTranslucent", {"Color": col}), 2: N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .2, "Specular IOR Level": .5})})
        output(N, fog(N, N.n("ShaderNodeMixShader", {0: N.m("MINIMUM", dens, .95), 1: N.n("ShaderNodeBsdfTransparent"), 2: body})))
        self.o = mesh_obj("jellies", np.zeros((n * self.nv, 3)), (F[None] + np.arange(n)[:, None, None] * self.nv).reshape(-1, 4), m)
        a = np.linspace(0, 2 * np.pi, self.k, endpoint=False); q = np.linspace(0, 1, self.nr)
        rq = np.sin(np.clip(q / .72, 0, 1) * np.pi / 2)
        g = np.exp(-((np.hypot(rq[:, None] * np.cos(a % (np.pi / 2) - np.pi / 4) - .36, rq[:, None] * np.sin(a % (np.pi / 2) - np.pi / 4)) - .15) / .035) ** 2) * (q[:, None] < .6)
        ray = (.5 + .5 * np.cos(a * 36)) * smooth(.35, .7, q)[:, None]
        rest = self.nv - self.nr * self.k
        set_attr(self.o, "gonad", np.tile(np.concatenate([g.ravel(), np.zeros(rest)]), n)); set_attr(self.o, "ray", np.tile(np.concatenate([ray.ravel(), np.zeros(rest)]), n))
        set_attr(self.o, "part", np.tile(np.concatenate([np.zeros(self.nr * self.k), np.ones(rest)]), n))

    def pose(self, t):
        out = []
        a = np.linspace(0, 2 * np.pi, self.k, endpoint=False); q = np.linspace(0, 1, self.nr)
        for (x, y, z, R), ph, f, M in zip(self.at, self.ph, self.f, self.R):
            w = 2 * np.pi * f * t + ph; s = .5 + .5 * np.sin(w) ** 3 if np.sin(w) > 0 else .5 + .5 * np.sin(w)
            k = np.clip(q / .72, 0, 1); inner = np.clip((q - .72) / .28, 0, 1)                    # over the bell, then back under it
            wide = 1.08 - .24 * s
            rr = np.sin(k * np.pi / 2) * wide * (1 - .55 * inner); zz = np.cos(k * np.pi / 2) * (.42 + .22 * s) * (1 - .30 * inner) - .07 * s * smooth(.7, 1, k) * (1 - inner) + .10 * inner
            sc = 1 + .025 * np.cos(a * 8) * smooth(.6, 1, k)[:, None] * (1 - inner[:, None])
            B = np.stack([rr[:, None] * np.cos(a) * sc, rr[:, None] * np.sin(a) * sc, np.repeat(zz[:, None], self.k, 1)], -1).reshape(-1, 3)
            P = [B]; l = np.linspace(0, 1, self.nl)
            for i in range(self.na):
                b = i * np.pi / 2 + .3; e = np.array([np.cos(b), np.sin(b)]); d = (.10 + .30 * l + .08 * np.sin(l * 5 - w * .5 + i))
                mid = np.stack([d * e[0], d * e[1], .12 - 1.15 * l], 1); wd = .085 * (1 - l ** 2 * .8)[:, None] * np.stack([-e[1] + .5 * np.sin(l * 23 + i), e[0] + .5 * np.cos(l * 21), .3 * np.sin(l * 27)], 1)
                P.append(np.stack([mid - wd, mid, mid + wd], 1).reshape(-1, 3))
            b = np.linspace(0, 2 * np.pi, self.nt, endpoint=False); l = np.linspace(0, 1, 9)
            tr = wide * (1.0 + .10 * l[None] * np.sin(w - 2.5 * l)[None]); tz = -.05 - (.30 + .10 * np.sin(b * 7))[:, None] * l - .05 * s
            c = np.stack([tr * np.cos(b)[:, None], tr * np.sin(b)[:, None], tz], -1); e = np.stack([-np.sin(b), np.cos(b), 0 * b], -1)[:, None] * .005
            P.append(np.stack([c - e, c + e], 2).reshape(-1, 3))
            out.append((np.concatenate(P) * R) @ M.T + [x + .05 * np.sin(t * .4 + ph), y, z + .06 * t + .04 * np.sin(w - .8)])
        set_verts(self.o, np.concatenate(out))

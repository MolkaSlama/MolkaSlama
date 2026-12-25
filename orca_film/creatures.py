"""Fish schools, kelp and sea floor - all plain numpy geometry."""
import numpy as np
from common import *
from scipy.ndimage import gaussian_filter, map_coordinates


# ------------------------------------------------------------------ fish
def fish_mesh():
    """Unit-length silver fish, +X forward."""
    u = np.array([0, .03, .09, .18, .30, .45, .60, .74, .84, .90])
    h = np.array([.004, .030, .058, .080, .094, .092, .070, .040, .020, .018])
    w = h * np.array([1, .62, .58, .55, .52, .50, .48, .45, .4, .3])
    a = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    V = np.stack([np.repeat(.4 - u[:, None], 10, 1), w[:, None] * np.cos(a), h[:, None] * np.sin(a)], -1).reshape(-1, 3)
    F = [grid_faces(len(u), 10, True)]
    n = len(V)
    fins = np.array([[-.49, 0, .012], [-.49, 0, -.012], [-.64, 0, .105], [-.555, 0, 0], [-.64, 0, -.105],   # tail
                     [.06, 0, .09], [-.09, 0, .085], [-.09, 0, .135],                                        # dorsal
                     [-.12, 0, -.075], [-.24, 0, -.055], [-.23, 0, -.10]])
    T = np.array([[0, 2, 3], [0, 3, 1], [1, 3, 4], [5, 7, 6], [8, 9, 10]]) + n
    return np.concatenate([V, fins]), F, T


def fish_material(fog, tint, extra=None):
    m, N = material("fish")
    k = N.attr("fz")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    col = N.mix(N.step(.10, .75, k), (.80, .86, .88), (.05, .10, .12))
    col = tint(N, col)
    sc = N.bump(N.noise(pos, 60, 2), .25, .004)
    b = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Metallic": .62, "Roughness": .26, "Normal": sc})
    if extra:
        b = N.n("ShaderNodeAddShader", {0: b, 1: extra(N)})
    output(N, fog(N, b))
    return m


class School:
    def __init__(self, n, mat, size=.32, seed=0):
        r = np.random.default_rng(seed)
        self.v, F, T = fish_mesh()
        k = len(self.v)
        off = np.arange(n)[:, None, None] * k
        self.o = mesh_obj("fish", np.zeros((n * k, 3)), [(F[0][None] + off).reshape(-1, 4), (T[None] + off).reshape(-1, 3)], mat)
        set_attr(self.o, "fz", np.tile(np.clip(self.v[:, 2] / .09 * .5 + .5, 0, 1), n))
        self.n, self.size = n, size * r.uniform(.75, 1.2, n)
        self.ph, self.rt = r.uniform(0, 6.28, n), r.uniform(2.6, 3.8, n)

    def pose(self, t, P, D):
        """P positions, D directions (n,3)."""
        f = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
        s = np.cross([0, 0, 1.0], f); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
        u = np.cross(f, s)
        x, y, z = self.v.T
        wig = .16 * np.clip(.25 - x[None], 0, 1) ** 1.6 * np.sin(6.0 * x[None] + (2 * np.pi * self.rt * t + self.ph)[:, None])
        yy = y[None] + wig
        V = f[:, None] * x[None, :, None] + s[:, None] * yy[..., None] + u[:, None] * z[None, :, None]
        set_verts(self.o, (V * self.size[:, None, None] + P[:, None]).reshape(-1, 3))


# ------------------------------------------------------------------ kelp
def kelp_material(fog, tint):
    m, N = material("kelp")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    k = N.noise(pos, 1.7, 3)
    col = tint(N, N.mix(N.step(.3, .7, k), (.16, .17, .025), (.46, .34, .06)))
    b = N.bump(N.noise(pos, 28, 2), .3, .01)
    d = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .42, "Normal": b})
    tr = N.n("ShaderNodeBsdfTranslucent", {"Color": N.mix(1, col, (2.2, 2.0, 1.2), "MULTIPLY")})
    output(N, fog(N, N.n("ShaderNodeMixShader", {0: .55, 1: d, 2: tr})))
    return m


class Kelp:
    """Giant kelp: swaying stipes carrying curled blades and gas bladders."""

    def __init__(self, roots, tops, mat, seed=0, every=.27):
        r = np.random.default_rng(seed)
        self.roots = np.asarray(roots, float)
        n = len(roots)
        S = 40
        self.S = S
        # stipes: three-sided tubes
        tube = [grid_faces(S, 3, True) + i * S * 3 for i in range(n)]
        B = []                                                # blades
        for i in range(n):
            hgt = tops[i] - roots[i][2]
            hs = np.arange(.8, hgt, every)
            hs = hs + r.uniform(-.12, .12, len(hs))
            B.append(np.stack([np.full(len(hs), i), hs / hgt, r.uniform(0, 6.28, len(hs)), r.uniform(.6, 1.45, len(hs)), r.uniform(0, 6.28, len(hs)), r.uniform(-.5, .3, len(hs))], 1))
        self.B = np.concatenate(B)
        self.hgt = np.array([tops[i] - roots[i][2] for i in range(n)])
        self.ph = r.uniform(0, 6.28, (n, 2))
        q = 9
        self.q = q
        nb = len(self.B)
        blade = [grid_faces(q, 3) + n * S * 3 + j * q * 3 for j in range(nb)]
        self.o = mesh_obj("kelp", np.zeros((n * S * 3 + nb * q * 3, 3)), np.concatenate(tube + blade), mat)
        self.pose(0)

    def line(self, i, s, t):
        """Point on stipe i at height fraction s."""
        h = self.hgt[i]
        a = .10 * h * s ** 1.5
        x = a * np.sin(t * .55 + self.ph[i, 0] + s * 2.2) + .05 * h * s ** 2
        y = a * .7 * np.sin(t * .43 + self.ph[i, 1] + s * 1.7)
        return np.stack([self.roots[i, 0] + x, self.roots[i, 1] + y, self.roots[i, 2] + h * s], -1)

    def pose(self, t):
        n, S = len(self.roots), self.S
        i = np.repeat(np.arange(n), S)
        s = np.tile(np.linspace(0, 1, S), n)
        c = self.line(i, s, t)
        a = np.array([0, 2.094, 4.189])
        ring = np.stack([np.cos(a), np.sin(a), 0 * a], 1) * .016
        V1 = (c[:, None] + ring[None]).reshape(-1, 3)
        bi, bs, ba, bl, bp, bd = self.B.T
        root = self.line(bi.astype(int), bs, t)
        q = np.linspace(0, 1, self.q)
        ang = ba[:, None] + .35 * np.sin(t * .9 + bp)[:, None] * q
        droop = bd[:, None] + .5 * np.sin(t * .8 + bp * 2 + 0)[:, None] * q + .4 * q
        L = bl[:, None]
        rad = np.cumsum(np.cos(droop), 1) / self.q * L
        up = np.cumsum(np.sin(droop), 1) / self.q * L * .8 + .03 * np.sin(q * 11 + bp[:, None] - t * 2.2)
        mid = np.stack([root[:, None, 0] + rad * np.cos(ang), root[:, None, 1] + rad * np.sin(ang), root[:, None, 2] + up], -1)
        wd = .125 * np.sin(np.clip(q * .93 + .05, 0, 1) * np.pi) ** .6
        side = np.stack([-np.sin(ang), np.cos(ang), .35 * np.sin(q * 14 + bp[:, None])], -1) * wd[None, :, None]
        fold = np.array([0, 0, .02])
        V2 = np.stack([mid - side + fold, mid, mid + side + fold], 2).reshape(-1, 3)
        set_verts(self.o, np.concatenate([V1, V2]))


# ------------------------------------------------------------------ terrain
def fbm(n, beta=2.2, seed=0):
    """Tileable fractal noise, zero mean / unit std."""
    r = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n
    f[0, 0] = 1
    a = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * f ** (-beta / 2) * (f > .5)).real
    return (a - a.mean()) / a.std()


def rock_material(fog, tint, light=(.30, .29, .25), dark=(.05, .06, .055), extra=None):
    m, N = material("rock")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    nz = N.xyz(N.n("ShaderNodeNewGeometry", out="Normal"))[2]
    a = N.noise(pos, .8, 8, .62)
    col = N.mix(N.step(.35, .65, a), dark, tuple(.5 * x for x in light))
    col = N.mix(N.m("MULTIPLY", N.step(.72, .93, nz), .85), col, N.mix(N.noise(pos, 5, 5), tuple(.65 * x for x in light), light))
    alg = N.step(.55, .70, N.noise(pos, 2.3, 5, .6))
    col = N.mix(N.m("MULTIPLY", alg, .55), col, (.16, .055, .06))
    col = tint(N, col)
    h = N.m("ADD", N.noise(pos, 3, 8, .65), N.m("MULTIPLY", N.noise(pos, 22, 4), .22))
    sh = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .85, "Normal": N.bump(h, .8, .18)})
    if extra:
        sh = N.n("ShaderNodeAddShader", {0: sh, 1: extra(N)})
    output(N, fog(N, sh))
    return m


def ice_sheet(fog, z0=0.0, x=(-32, 32), y=(-14, 80), step=.13):
    """Underside of the pack: light glows through thin ice, floes hang down as
    lumpy keels, and the leads between them are open to the surface."""
    from ocean import ice_field, ICE_TILE
    op, th = ice_field()
    n = op.shape[0]
    gx, gy = np.meshgrid(np.arange(*x, step), np.arange(*y, step), indexing="ij")
    at = lambda A, o=1: map_coordinates(A, [(gx / ICE_TILE % 1) * n - .5, (gy / ICE_TILE % 1) * n - .5], order=o, mode="grid-wrap")
    F1, F2 = fbm(1024, 2.6, 71), fbm(1024, 2.0, 72)
    s1 = map_coordinates(F1, [(gx * 21) % 1024, (gy * 21) % 1024], order=1, mode="grid-wrap")
    s2 = map_coordinates(F2, [(gx * 47) % 1024, (gy * 47) % 1024], order=1, mode="grid-wrap")
    O, T = at(op), at(th)
    T = T + (.13 * s1 + .035 * s2) * smooth(0, .6, T)
    z = z0 + .25 - (T + .25) * (1 - smooth(.35, .9, O))
    f = grid_faces(*gx.shape)
    f = f[O.ravel()[f].min(1) < .93][:, ::-1]
    m, N = material("ice")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    t = N.attr("thick")
    fine = N.noise(pos, 3.5, 7, .62)
    k = N.m("EXPONENT", N.m("MULTIPLY", N.m("ADD", t, N.m("MULTIPLY", N.m("SUBTRACT", fine, .5), .9)), -.95))
    glow = N.v("SCALE", N.mix(k, (.030, .150, .215), (.42, .86, .88)), scale=N.m("MULTIPLY", N.m("ADD", N.m("MULTIPLY", k, 1.35), .05), .62))
    alg = N.m("MULTIPLY", N.step(.52, .72, N.noise(pos, .45, 5, .6)), .35)         # ice algae
    col = N.mix(alg, (.55, .68, .70), (.24, .25, .13))
    h = N.m("ADD", N.noise(pos, 6, 6, .6), N.m("MULTIPLY", N.noise(pos, 1.4, 3), 2))
    b = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .7, "Specular IOR Level": .1, "Normal": N.bump(h, .6, .09)})
    output(N, fog(N, N.n("ShaderNodeAddShader", {0: b, 1: N.emit(glow)})))
    o = mesh_obj("ice", np.stack([gx, gy, z], -1).reshape(-1, 3), f, m)
    set_attr(o, "thick", T)
    o.visible_shadow = False                                      # shadows come from the ice-shaped light mask
    return o


def rocks(name, places, mat, seed=0, sub=5):
    """Craggy boulders: displaced icospheres. places: (x, y, z, radius, zscale)."""
    from mathutils import noise, Vector
    from ocean import ico
    v, f = ico(sub)
    vs, fs = [], []
    r = np.random.default_rng(seed)
    base = []
    for k in range(3):
        o = Vector(r.uniform(-50, 50, 3))
        d = np.array([noise.hetero_terrain(Vector(p) * 1.1 + o, 1.0, 2.1, 6, .7, noise_basis="VORONOI_F2F1") for p in v])
        base.append(v * (.62 + .30 * d / (np.abs(d).max()) + .12)[:, None])
    for i, (x, y, z, R, zs) in enumerate(places):
        a = r.uniform(0, 6.28)
        q = base[i % 3] @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        fs.append(f + sum(len(q_) for q_ in vs))
        vs.append(q * [R, R, R * zs] + [x, y, z])
    return mesh_obj(name, np.concatenate(vs), np.concatenate(fs), mat)

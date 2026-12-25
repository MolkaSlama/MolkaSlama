"""Kelp forest and fractal terrain - all plain numpy geometry."""
import numpy as np
from common import *
from scipy.ndimage import gaussian_filter, map_coordinates


# ------------------------------------------------------------------ kelp
def kelp_material(fog, tint):
    m, N = material("kelp")
    pos = N.n("ShaderNodeNewGeometry", out="Position")
    q = N.attr("kq")                                              # random value of each blade
    k = N.m("ADD", N.m("MULTIPLY", N.noise(pos, 2.3, 3), .5), N.m("MULTIPLY", q, .5))
    col = tint(N, N.mix(N.step(.28, .72, k), (.085, .080, .016), (.30, .19, .035)))
    b = N.bump(N.noise(pos, 22, 3), .55, .012)
    d = N.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": .52, "Specular IOR Level": .18, "Normal": b})
    tr = N.n("ShaderNodeBsdfTranslucent", {"Color": N.mix(1, col, (2.0, 1.75, 1.05), "MULTIPLY")})
    output(N, fog(N, N.n("ShaderNodeMixShader", {0: .5, 1: d, 2: tr})))
    return m


def kelp_line(root, h, ph, splay, s, t):
    """Point at height fraction s of a frond swaying in the swell (all arguments broadcast)."""
    x = .055 * h * s ** 1.5 * np.sin(t * .55 + ph[..., 0] + s * 2.2) + (.03 * h + splay[..., 0]) * s ** 1.3
    y = .040 * h * s ** 1.5 * np.sin(t * .43 + ph[..., 1] + s * 1.7) + splay[..., 1] * s ** 1.3
    return np.stack([root[..., 0] + x, root[..., 1] + y, root[..., 2] + h * s], -1)


class Kelp:
    """Giant kelp: several fronds rise from each holdfast, carrying long rippled
    blades on little gas floats, and gather into a canopy under the surface."""

    def __init__(self, roots, phase, mat, seed=0, fronds=3, every=.21):
        r = np.random.default_rng(seed)
        m = len(roots)
        n = m * fronds
        self.root = np.repeat(np.asarray(roots, float), fronds, 0) + np.concatenate([r.normal(0, .16, (n, 2)), np.zeros((n, 1))], 1)
        self.h = r.uniform(-2.2, -.35, n) - self.root[:, 2]
        self.h[2::fronds] *= r.uniform(.45, .9, len(self.h[2::fronds]))          # a younger frond
        self.ph = np.repeat(np.asarray(phase), fronds, 0) + r.normal(0, .25, (n, 2))
        self.splay = r.normal(0, .38, (n, 2))
        self.S = S = 36
        B = []
        for i in range(n):
            hs = np.concatenate([np.arange(.5, self.h[i], every), self.h[i] - r.uniform(0, 1.3, 9)])
            hs = np.clip(hs + r.uniform(-.09, .09, len(hs)), .2, self.h[i])
            k = len(hs)
            B.append(np.stack([np.full(k, i), hs / self.h[i], np.arange(k) * 2.4 + r.uniform(-.5, .5, k), r.uniform(.45, 1.05, k), r.uniform(0, 6.28, k), r.uniform(.1, 1.0, k)], 1))
        self.B = np.concatenate(B)
        self.q = q = 10
        nb = len(self.B)
        o1, o2 = n * S * 3, n * S * 3 + nb * q * 3
        octa = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
        F = [(grid_faces(S, 3, True)[None] + np.arange(n)[:, None, None] * S * 3).reshape(-1, 4),
             (grid_faces(q, 3)[None] + o1 + np.arange(nb)[:, None, None] * q * 3).reshape(-1, 4),
             (octa[None] + o2 + np.arange(nb)[:, None, None] * 6).reshape(-1, 3)]
        self.o = mesh_obj("kelp", np.zeros((o2 + nb * 6, 3)), F, mat)
        u = r.uniform(0, 1, nb)
        set_attr(self.o, "kq", np.concatenate([np.full(o1, .25), np.repeat(u, q * 3), np.full(nb * 6, .7)]))

    def pose(self, t):
        n, S = len(self.root), self.S
        L_ = lambda i, s: kelp_line(self.root[i], self.h[i], self.ph[i], self.splay[i], s, t)
        c = L_(np.repeat(np.arange(n), S), np.tile(np.linspace(0, 1, S), n))
        a = np.array([0, 2.094, 4.189])
        V1 = (c[:, None] + np.stack([np.cos(a), np.sin(a), 0 * a], 1)[None] * .013).reshape(-1, 3)
        bi, bs, ba, bl, bp, bd = self.B.T
        root = L_(bi.astype(int), bs)
        q = np.linspace(0, 1, self.q)
        ang = ba[:, None] + (.45 * np.sin(t * .75 + bp)[:, None] + .3) * q
        lift = bd[:, None] + .35 * np.sin(t * .7 + bp * 2)[:, None] * q - 1.5 * q ** 1.3        # held up by the float, tip hanging
        L = bl[:, None]
        rad = np.cumsum(np.cos(lift), 1) / self.q * L
        up = np.cumsum(np.sin(lift), 1) / self.q * L + .022 * np.sin(q * 12 + bp[:, None] - t * 2.0)
        e = np.stack([np.cos(ang), np.sin(ang)], -1)
        mid = np.stack([root[:, None, 0] + rad * e[..., 0], root[:, None, 1] + rad * e[..., 1], np.minimum(root[:, None, 2] + up, -.12)], -1)
        wd = .078 * np.minimum(1, (q * 5) ** .8 + .08) * (1 - q ** 2.2) ** .8 * (.75 + .35 * L)
        side = np.stack([-e[..., 1], e[..., 0], .45 * np.sin(q * 9 + bp[:, None])], -1) * wd[..., None]
        rip = np.stack([0 * wd, 0 * wd, .022 * np.sin(q * 26 + bp[:, None] * 3)], -1)           # frilled edges
        V2 = np.stack([mid - side + rip, mid, mid + side - rip], 2).reshape(-1, 3)
        oc_ = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.5], [0, 0, -1.5]]) * .022
        V3 = (mid[:, :1] + oc_[None]).reshape(-1, 3)
        set_verts(self.o, np.concatenate([V1, V2, V3]))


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

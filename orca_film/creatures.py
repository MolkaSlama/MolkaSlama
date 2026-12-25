"""Fish schools and fractal terrain - all plain numpy geometry."""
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


# ------------------------------------------------------------------ terrain
def fbm(n, beta=2.2, seed=0):
    """Tileable fractal noise, zero mean / unit std."""
    r = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]) * n
    f[0, 0] = 1
    a = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * f ** (-beta / 2) * (f > .5)).real
    return (a - a.mean()) / a.std()

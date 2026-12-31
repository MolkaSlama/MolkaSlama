"""Land scenes, a worked example: we drift into the animal's eye, then see the world through it
in one unbroken take. Every builder returns update(frame) and render settings."""
import numpy as np
from common import *
from scipy.interpolate import PchipInterpolator
import animal
from creature import Creature
from land import GOLD, Grass, Ground, conifers, hills, open_land

MEM_GB = 3.7                                                  # one render process; decides how many run side by side
HERO_FUR = .75                                                # share of animal.FUR; each render process holds its own copy
EYE_H = animal.EYES["pos"][2]                                                   # height of its eyes above the ground, m
LANE = lambda y: 2.2 * np.sin(np.asarray(y, float) * .055)    # the trail it follows


LOOK = (1.45, .84, (.004, .003, .004), (1.04, 1.0, .95))      # exposure, saturation, lift, gain


def rel_dir(yaw, pitch):
    """Direction from yaw (0 = +Y, positive = right) and pitch, radians."""
    return np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])


def place(seed=3, count=170, near=5.0):
    """The one place of this film. Both shots use it, so cuts never change the scenery."""
    haze = open_land(GOLD, fill=1.5)
    g = Ground(haze, amp=1.5, lane=LANE)
    hills(haze, gap=.45)
    r = np.random.default_rng(seed)
    xy = []
    while len(xy) < count:
        x, y = r.normal(0, 34), r.uniform(-15, 130)
        if x > -2 and y < 60 and r.uniform() < .85:                 # let the sun reach the trail
            continue
        if abs(x - LANE(y)) > near + .05 * abs(y - 60) and all((x - a) ** 2 + (y - b) ** 2 > 7 for a, b in xy):
            xy.append((x, y))
    conifers(haze, g, xy)
    return haze, g


def walker(name, haze, path, n, fur=1.0, lod=0, phase=0.0):
    """An animal that follows path(distance) -> (x, y, z of the ground) with planted feet."""
    skin, hair, eye = animal.materials(fog=haze)
    c = Creature(name, animal, skin, fur=int(getattr(animal, "FUR", 0) * fur), fur_mat=hair, eye_mat=eye, lod=lod, seed=len(name))
    v = animal.gait(0)[2]

    def m(f):
        s = v * f / FPS
        p, q = np.array(path(s)), np.array(path(s + .15))
        return body_matrix(p, q - p)
    bake(c.o, m, n)
    c.go = lambda t: c.pose(*animal.gait(t + phase)[:2])
    c.at = m
    return c


# ================================================================== 1  THE EYE
def eye(n):
    """It comes trotting towards us out of the grass, and we drift into its eye."""
    haze, g = place()
    path = lambda s: (float(LANE(s)), s, float(g.height(LANE(s), s)))
    a = walker("hero", haze, path, n, fur=HERO_FUR)
    E = animal.EYES
    e0, d0 = np.array(E["at"]) * [1, -1, 1], np.array(E["dir"], float) * [1, -1, 1]     # its right eye: the sunlit side
    d0 /= np.linalg.norm(d0)
    T = n / FPS

    def cam(f):
        t = max(f, 0) / FPS; k = np.clip(t / T, 0, 1)
        a.G = a.frames(*animal.gait(t)[:2])                          # bones only: posing a million hairs is slow
        M = np.array(a.at(f))
        e = M[:3, :3] @ a.point(E["bone"], e0) + M[:3, 3]
        R = M[:3, :3] @ a.G[E["bone"]][0]
        s, z = smooth(0, .62, k), smooth(.55, 1, k)
        far = np.array([lerp(3.4, .30, s ** .7), lerp(-1.15, -.42, s), lerp(-.10, .06, s)])      # ahead, beside, above
        off = far * (1 - z) + d0 * E["r"] * 2.6 * z
        pos = e + (M[:3, :3] * (1 - z) + R * z) @ off
        pos[2] = max(pos[2], float(g.height(pos[0], pos[1])) + .10)
        hand = .012 * (1 - z) * np.array([np.sin(t * 1.7), np.sin(t * 1.3), np.sin(t * 2.1)])
        tgt = e + M[:3, :3] @ np.array([-.16, .04, -.03]) * (1 - smooth(.2, .6, k))
        return look_matrix(pos + hand, tgt - pos)
    c = camera(cam, n, 38)
    c.data.dof.use_dof = True
    gr = Grass(haze, g, (-14, 14, -4, 34), count=150000, height=.30, keep=lambda x, y: np.abs(x - LANE(y)) > .55 + .25 * np.sin(y * 3))

    def update(f):
        t = f / FPS
        a.lids(1 - .98 * float(np.exp(-((f - .62 * n) / 2.6) ** 2)))                      # one slow blink
        a.go(t); gr.pose(t)
        M = np.array(a.at(f)); e = M[:3, :3] @ a.point(E["bone"], e0) + M[:3, 3]
        ds = float(max(.012, np.linalg.norm(e - np.array(c.matrix_world.translation)) - E["r"]))
        c.data.dof.focus_distance = ds
        c.data.dof.aperture_fstop = 2.8 + 14 * float(smooth(.8, .05, ds))
        set_value("pupil", .40 + .30 * float(smooth(.75 * n, n, f)))
    return update, dict(samples=20, rays=None, grade=LOOK, crisp=.14, sun=haze.sun)


# ================================================================== 2  THE RUN
def run(n):
    """Through its eyes, one take: with a companion on the trail, then ahead alone, to the light."""
    haze, g = place()
    T = n / FPS
    v = animal.gait(0)[2]
    tq = np.linspace(-1, T + 1, 900)
    sp = PchipInterpolator([-1, 5, 8, 16, 20, T + 1], [v, v, v * 1.9, v * 1.9, v * .5, 0])(tq)
    s = np.concatenate([[0], np.cumsum((sp[1:] + sp[:-1]) / 2 * np.diff(tq))]); s -= np.interp(0, tq, s)
    S = lambda t: np.interp(t, tq, s)
    mate = walker("mate", haze, lambda q: (float(LANE(q + 2.6)) - 1.0, q + 2.6, float(g.height(LANE(q + 2.6) - 1.0, q + 2.6))), n, fur=.6, phase=.21)
    yaw = PchipInterpolator([-1, 1, 3.5, 6, 9, 14, 18, T + 1], [-.42, -.42, -.30, .15, -.20, .25, .30, .42])
    pit = PchipInterpolator([-1, 5, 9, 14, 18, T + 1], [-.03, -.03, -.06, .02, .08, .10])

    def cam(f):
        t = f / FPS; y = S(t)
        k = np.interp(t, tq, sp) / v
        w = 2 * np.pi * 1.9 * 2 * t
        x = float(LANE(y)); h = float(LANE(y + .4) - LANE(y - .4)) / .8
        z = float(g.height(x, y)) + EYE_H + .010 * k * np.sin(w)
        return look_matrix((x + .012 * k * np.sin(w / 2), y, z), rel_dir(np.arctan(h) + float(yaw(t)), float(pit(t)) + .010 * k * np.cos(w)), -.10 * h * k + .010 * np.sin(w / 2))
    camera(cam, n, 21)
    L = float(S(T)) + 14
    gr = Grass(haze, g, (-13, 13, -3, L), count=int(9500 * L), height=.42, keep=lambda x, y: np.abs(x - LANE(y)) > .30)

    def update(f):
        t = f / FPS
        gr.pose(t, push=(float(LANE(S(t))), float(S(t)), .35)); mate.go(t)
    return update, dict(samples=16, rays=None, grade=LOOK, crisp=.14, sun=haze.sun)


BUILD = dict(eye=eye, run=run)

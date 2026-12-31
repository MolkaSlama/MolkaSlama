"""Look at one animal before filming it: four sides, face, eye and six phases of its movement.
usage: python portrait.py SPEC [out.png] [--view side,front,...] [--size 480] [--samples 24] [--fur 1]
SPEC is a module next to this file (animal.py -> animal) offering materials() and optionally gait(t)."""
import argparse, importlib, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from ocean import world, sun_light
from creature import Creature
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("spec"); ap.add_argument("out", nargs="?", default=os.path.join(OUT, "portrait.png"))
ap.add_argument("--view", default="side,front,back,top,face,eye"); ap.add_argument("--size", type=int, default=480)
ap.add_argument("--samples", type=int, default=24); ap.add_argument("--fur", type=float, default=1.0); ap.add_argument("--cols", type=int, default=3)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
sc = reset()
spec = importlib.import_module(a.spec)
skin, fur, eye = spec.materials()
t0 = time.time()
c = Creature("animal", spec, skin, fur=int(getattr(spec, "FUR", 0) * a.fur), fur_mat=fur, eye_mat=eye)
print(f"built in {time.time() - t0:.1f}s, {len(c.P)} vertices; size (x,y,z) {np.ptp(c.P, 0).round(3)}, lowest z {c.P[:, 2].min():.3f}")
lo, hi = c.P.min(0), c.P.max(0); mid, S = (lo + hi) / 2, np.linalg.norm(hi - lo)
world(lambda N, d: N.mix(N.step(-.3, .9, N.xyz(d)[2]), (.16, .17, .18), (.62, .68, .76)))
sun_light(3.2, (1, .93, .82), .15, (.45, .65, .75))
m, N = material("floor"); output(N, N.n("ShaderNodeBsdfDiffuse", {"Color": (.30, .30, .30, 1)}))
z0 = lo[2] - (.0005 if abs(lo[2]) < .02 * S else .6 * S)              # swimmers and fliers hang in the air
mesh_obj("floor", np.array([[-40, -40, z0], [40, -40, z0], [40, 40, z0], [-40, 40, z0]]) * [S, S, 1], np.array([[0, 1, 2, 3]]), m)
cd = bpy.data.cameras.new("c"); cam = link(bpy.data.objects.new("c", cd)); sc.camera = cam; cd.clip_start = .001
sc.render.engine = "CYCLES"; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True; sc.cycles.use_light_tree = False
sc.cycles_curves.shape = "RIBBONS"; sc.cycles.max_bounces = 4
sc.render.resolution_x, sc.render.resolution_y = a.size, int(a.size * .7); sc.view_settings.view_transform = "AgX"
E = getattr(spec, "EYES", None)
if E:
    ep, ed, er = np.array(E["pos"], float), np.array(E["dir"], float), E["r"]; ed /= np.linalg.norm(ed)
ims = []
for v in a.view.split(","):
    if v.startswith("move"):                                       # move0.35 = the gait at t = .35 s
        g = spec.gait(float(v[4:] or 0)); c.pose(g[0], g[1]); v = "quarter" if z0 < -.3 * S else "side"
    d = dict(side=(.12, 1, .12), left=(.12, 1, .12), right=(.12, -1, .12), front=(1, .22, .12), back=(-1, .45, .25), top=(-.05, .1, 1), below=(.1, .3, -1), quarter=(1, .9, .45)).get(v)
    tgt, dist, cd.lens = mid, S * 1.72, 60
    if v in ("face", "eye"):
        tgt = ep * ([1, .3, 1] if v == "face" else 1); d = (.75, .62, .10) if v == "face" else ed
        dist = er * (52 if v == "face" else 13)
    bpy.data.objects['floor'].hide_render = v == 'below'
    d = np.array(d, float); d /= np.linalg.norm(d)
    cam.matrix_world = look_matrix(np.array(tgt) + d * dist, -d)
    p = os.path.join(OUT, f"_p{len(ims)}.png"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    ims.append(Image.open(p).convert("RGB"))
w, h = ims[0].size; k = min(a.cols, len(ims))
o = Image.new("RGB", (w * k, h * -(-len(ims) // k)))
for i, im in enumerate(ims):
    o.paste(im, (i % k * w, i // k * h))
o.save(a.out); print("wrote", a.out)

"""Look at one animal before filming it: four sides, face, eye and six phases of its movement.
usage: python portrait.py SPEC [out.png] [--view side,front,...] [--size 480] [--samples 24] [--fur 1]
SPEC is a module next to this file (animal.py -> animal) offering materials() and optionally gait(t)."""
import argparse, importlib, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from ocean import world, sun_light, water_groups, Gobo
from creature import Creature
from PIL import Image
import post

ap = argparse.ArgumentParser()
ap.add_argument("spec"); ap.add_argument("out", nargs="?", default=os.path.join(OUT, "portrait.png"))
ap.add_argument("--view", default="side,front,back,top,face,eye"); ap.add_argument("--size", type=int, default=480)
ap.add_argument("--samples", type=int, default=24); ap.add_argument("--fur", type=float, default=1.0); ap.add_argument("--crisp", type=float, default=.25, help="share of the undenoised picture: sharp hair, fine grain"); ap.add_argument("--exposure", type=float, default=.95); ap.add_argument("--studio", action="store_true", help="plain grey set"); ap.add_argument("--cols", type=int, default=3)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
sc = reset()
spec = importlib.import_module(a.spec)
wet = getattr(spec, "SET", "") == "water" and not a.studio            # swimmers are shown in their element
fog = tint = None
if wet:
    fog, tint, wcol = water_groups(dict(down=(.002, .020, .045), mid=(.018, .150, .225), up=(.16, .50, .58), glow=(.6, .75, .6)), .035, (.30, .45, .84))
skin, fur, eye = spec.materials(fog, tint)
t0 = time.time()
c = Creature("animal", spec, skin, fur=int(getattr(spec, "FUR", 0) * a.fur), fur_mat=fur, eye_mat=eye)
print(f"built in {time.time() - t0:.1f}s, {len(c.P)} vertices; size (x,y,z) {np.ptp(c.P, 0).round(3)}, lowest z {c.P[:, 2].min():.3f}")
lo, hi = c.P.min(0), c.P.max(0); mid, S = (lo + hi) / 2, np.linalg.norm(hi - lo)
if a.studio:
    world(lambda N, d: N.mix(N.step(-.3, .9, N.xyz(d)[2]), (.16, .17, .18), (.62, .68, .76)))
elif wet:
    world(wcol); Gobo(z=1.6 * S, size=12 * S, tile=.62 * S, frames=1).pose(0)
else:                                                             # a clearing, far out of focus
    def wood(N, d):
        z = N.xyz(d)[2]
        n1, n2 = N.noise(d, 3.2, 2, .5), N.noise(N.v("ADD", d, (3, 1, 7)), 9, 2, .5)
        trees = N.mix(N.step(.35, .65, n1), (.030, .042, .018), (.13, .15, .055))
        trees = N.mix(N.m("MULTIPLY", N.step(.60, .74, n2), N.step(.0, .4, z)), trees, (1.1, 1.0, .72))      # sky between leaves
        c = N.mix(N.step(.25, .75, N.m("ADD", z, N.m("MULTIPLY", N.m("SUBTRACT", n1, .5), .8))), trees, (1.15, 1.30, 1.50))
        return N.mix(N.step(-.16, -.30, z), c, N.mix(n1, (.05, .055, .02), (.11, .11, .04)))
    world(wood)
sun_light(*((46.0, (1, .97, .84), .02, (.30, .45, .84)) if wet else (6.0, (1, .86, .66), .02, (.45, .65, .75) if a.studio else (-.10, .75, .52))))
m, N = material("floor"); pos = N.n("ShaderNodeNewGeometry", out="Position")
sh = N.n("ShaderNodeBsdfDiffuse", {"Color": (.30, .30, .30, 1) if a.studio else N.mix(N.noise(pos, 14, 8, .7), (.022, .026, .008), (.075, .075, .025))})
if not a.studio:                                                  # the meadow melts into the blurred wood
    r_ = N.n("ShaderNodeVectorMath", {0: pos}, out="Value", operation="LENGTH")
    sh = N.n("ShaderNodeMixShader", {0: N.step(3.5 * S, 7 * S, r_), 1: sh, 2: N.n("ShaderNodeBsdfTransparent")})
output(N, sh)
z0 = lo[2] - (.0005 if abs(lo[2]) < .02 * S else .6 * S)              # swimmers and fliers hang in the air
floor = mesh_obj("floor", np.array([[-40, -40, z0], [40, -40, z0], [40, 40, z0], [-40, 40, z0]]) * [S, S, 1], np.array([[0, 1, 2, 3]]), m)
if not a.studio and abs(lo[2]) < .02 * S:                        # grass around its feet
    from land import Grass

    class Flat:
        height = staticmethod(lambda x, y: np.zeros_like(np.asarray(x, float)))
    R = 5.5 * S
    grass = Grass(lambda N, sh: sh, Flat, (-R, R, -R, R), count=300000, height=.10 * S, width=.0011 * S, cols=((.035, .045, .010), (.22, .19, .06)), keep=lambda x, y: np.hypot(x, y) < R)
cd = bpy.data.cameras.new("c"); cam = link(bpy.data.objects.new("c", cd)); sc.camera = cam; cd.clip_start = .001
sc.render.engine = "CYCLES"; sc.cycles.samples = a.samples; sc.cycles.use_denoising = True; sc.view_layers[0].cycles.denoising_store_passes = True; sc.view_layers[0].use_pass_z = True; sc.cycles.use_light_tree = False
sc.cycles_curves.shape = "RIBBONS"; sc.cycles.max_bounces = 8; sc.cycles.transmission_bounces = 6; sc.cycles.diffuse_bounces = 2; sc.cycles.transparent_max_bounces = 12
sc.render.resolution_x, sc.render.resolution_y = a.size, int(a.size * .7); sc.view_settings.view_transform = "Standard"
im_ = sc.render.image_settings; im_.media_type = "MULTI_LAYER_IMAGE"; im_.file_format = "OPEN_EXR_MULTILAYER"; im_.color_depth = "16"
E = getattr(spec, "EYES", None)
if E:
    ep, ed, er = np.array(E["pos"], float), np.array(E["dir"], float), E["r"]; ed /= np.linalg.norm(ed)
ims = []
for v in a.view.split(","):
    if v.startswith("move"):                                       # move0.35 = the gait at t = .35 s
        g = spec.gait(float(v[4:] or 0)); c.pose(g[0], g[1]); v = "quarter" if z0 < -.3 * S else "side"
    d = dict(side=(.12, 1, .12), glide=(.80, 1, .32), left=(.12, 1, .12), right=(.12, -1, .12), front=(1, .22, .12), back=(-1, .45, .25), top=(-.05, .1, 1), below=(.1, .3, -1), quarter=(1, .9, .45)).get(v)
    tgt, dist, cd.lens = mid, S * (1.9 if wet else 2.6), 90
    if v in ("face", "eye"):
        tgt = ep * ([1, .3, 1] if v == "face" else 1); d = (.80, .55, .06) if v == "face" else ed
        dist = er * (95 if v == "face" else 20)
    floor.hide_render = wet or v == 'below'
    d = np.array(d, float); d /= np.linalg.norm(d)
    cam.matrix_world = look_matrix(np.array(tgt) + d * dist, -d)
    cd.dof.use_dof = not a.studio; cd.dof.focus_distance = dist - (er if v in ("eye", "face") else 0); cd.dof.aperture_fstop = {"face": 8.0, "eye": 16}.get(v, 8)
    p = os.path.join(OUT, f"_p{len(ims)}.exr"); sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    x = post.bloom(post.load(p, a.crisp)[0], amt=.10)
    x = post.filmic(x * a.exposure) ** (1 / 2.2); x = x * .7 + .3 * x * x * (3 - 2 * x)
    ims.append(Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)))
w, h = ims[0].size; k = min(a.cols, len(ims))
o = Image.new("RGB", (w * k, h * -(-len(ims) // k)))
for i, im in enumerate(ims):
    o.paste(im, (i % k * w, i // k * h))
o.save(a.out); print("wrote", a.out)

"""Render raw linear frames (EXR: colour + depth) of one shot with Cycles.
usage: python render.py SHOT [--frames 0,24,48 | a-b] [--scale .5] [--samples N]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
import shots

ap = argparse.ArgumentParser()
ap.add_argument("shot"); ap.add_argument("--frames"); ap.add_argument("--scale", type=float, default=1)
ap.add_argument("--samples", type=int); ap.add_argument("--dir", default="raw"); ap.add_argument("--force", action="store_true")
ap.add_argument("--threads", type=int); ap.add_argument("--persist", type=int, default=1); ap.add_argument("--part", default="0/1", help="i/n: render every n-th frame")
ap.add_argument("--blend", action="store_true", help="also save a .blend of the last frame")
a = ap.parse_args()
n = shot_len(a.shot)
s = reset()
update, cfg = shots.BUILD[a.shot](n)
s.render.fps = FPS
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.samples = a.samples or cfg["samples"]
s.cycles.use_adaptive_sampling = True
s.cycles.adaptive_threshold = .02
s.cycles.use_denoising = True
s.cycles.denoiser = "OPENIMAGEDENOISE"
s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
s.cycles.use_light_tree = False                    # few lights: plain sampling is 2.5x faster
s.cycles_curves.shape = "RIBBONS"                    # fur and grass
s.cycles.max_bounces = 5
s.cycles.diffuse_bounces = 1
s.cycles.glossy_bounces = 2
s.cycles.transmission_bounces = 3
s.cycles.transparent_max_bounces = 24
s.cycles.sample_clamp_indirect = 12
s.cycles.sample_clamp_direct = 40
s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
s.render.use_motion_blur = True
s.render.motion_blur_shutter = .32
s.render.use_persistent_data = bool(a.persist)
s.render.resolution_x, s.render.resolution_y = int(W * a.scale), int(H * a.scale) // 2 * 2
if a.threads:
    s.render.threads_mode, s.render.threads = "FIXED", a.threads
s.render.resolution_percentage = 100
s.view_settings.view_transform = "Standard"
s.view_layers[0].use_pass_z = True
s.view_layers[0].cycles.denoising_store_passes = bool(cfg.get("crisp"))      # keep the noisy picture too, see post.load
im = s.render.image_settings
if hasattr(im, "media_type"):
    im.media_type = "MULTI_LAYER_IMAGE"
im.file_format = "OPEN_EXR_MULTILAYER"
im.color_depth = "16"
im.exr_codec = "ZIP"
d = os.path.join(OUT, a.dir, a.shot)
os.makedirs(d, exist_ok=True)
if not a.frames:
    fr = range(n)
elif "-" in a.frames:
    p, q = a.frames.split("-"); fr = range(int(p), int(q) + 1)
else:
    fr = [int(x) for x in a.frames.split(",")]
# meshes are rebuilt per frame, so only camera/object motion needs blurring
for o in bpy.data.objects:
    if o.type in ("MESH", "CURVES"):                    # CURVES: millions of hairs, twice the memory for nothing
        o.cycles.use_deform_motion = False
i_, n_ = map(int, a.part.split("/"))
for f in list(fr)[i_::n_]:
    p = os.path.join(d, f"{f:04d}.exr")
    if os.path.exists(p) and not a.force:
        continue
    t0 = time.time()
    s.frame_set(f)
    update(f)
    c = s.camera
    t1 = time.time()
    s.render.filepath = p + ".tmp.exr"
    bpy.ops.render.render(write_still=True)
    json.dump(dict(m=[list(r) for r in c.matrix_world], lens=c.data.lens, rays=cfg.get("rays"), grade=cfg.get("grade"), crisp=cfg.get("crisp"), sun=[float(x) for x in cfg.get("sun", getattr(shots, "SUN", (0, 0, 1)))]), open(p[:-4] + ".json", "w"))
    os.replace(p + ".tmp.exr", p)
    print(f"[{a.shot}] {f} prep {t1 - t0:.1f}s render {time.time() - t1:.1f}s", flush=True)
if a.blend:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, a.shot + ".blend"), compress=True)

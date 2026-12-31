"""Contact sheet of a shot, graded like the final film, in about a minute.
usage: python preview.py SHOT 0,40,80 | 0-391:24 [out.png] [--scale .25] [--samples 4] [--cols 4]"""
import argparse, json, os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from common import *
from PIL import Image
import post

ap = argparse.ArgumentParser()
ap.add_argument("shot"); ap.add_argument("frames"); ap.add_argument("out", nargs="?")
ap.add_argument("--scale", default=".25"); ap.add_argument("--samples", default="4"); ap.add_argument("--cols", type=int, default=4)
a = ap.parse_args()
if "-" in a.frames:
    r, _, st = a.frames.partition(":"); x, y = map(int, r.split("-")); fr = list(range(x, y + 1, int(st or 1)))
else:
    fr = [int(x) for x in a.frames.split(",")]
d = os.path.join(OUT, "test", a.shot); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
if "from ocean" in open(os.path.join(here, "shots.py")).read():
    subprocess.run([sys.executable, "-c", "import ocean; ocean.caustics()"], cwd=here, check=True)     # cached after the first time
nw = min(workers(), len(fr))
ps = [subprocess.Popen([sys.executable, os.path.join(here, "render.py"), a.shot, "--frames", ",".join(map(str, fr)), "--part", f"{i}/{nw}", "--threads", str(-(-os.cpu_count() // nw)),
                        "--scale", a.scale, "--samples", a.samples, "--dir", "test"], stdout=open(os.path.join(d, f"log{i}"), "w"), stderr=subprocess.STDOUT) for i in range(nw)]
bad = [i for i, p in enumerate(ps) if p.wait()]
logs = [open(os.path.join(d, f"log{i}"), errors="ignore").read() for i in range(nw)]
if bad or not os.path.exists(f"{d}/{fr[-1]:04d}.exr"):
    sys.exit("\n".join(logs[(bad or [0])[0]].splitlines()[-12:]))
print("\n".join(l for t in logs for l in t.splitlines() if l.startswith("[" + a.shot))[-900:])
ims = []
for f in fr:
    p = f"{d}/{f:04d}"; meta = json.load(open(p + ".json")); i, z = post.load(p + ".exr", meta.get("crisp") or 0)
    ims.append(Image.fromarray((post.finish(i, z, meta, a.shot, f) * 255).astype("uint8")))
w, h = ims[0].size; c = min(a.cols, len(ims))
o = Image.new("RGB", (w * c, h * -(-len(ims) // c)))
for i, m in enumerate(ims):
    o.paste(m, (i % c * w, i // c * h))
out = a.out or os.path.join(OUT, f"sheet_{a.shot}.png"); o.save(out); print("wrote", out)

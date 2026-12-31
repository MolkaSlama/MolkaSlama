"""Build the whole film: python make_film.py [output.mp4]
Renders with Cycles, grades, synthesises the sound and cuts it together in
Blender's sequencer. Safe to interrupt: finished frames are kept and skipped.

environment: ORCA_OUT      work directory           (default ./build)
             ORCA_SCALE    render scale, 1 = 1920px (default 0.75)
             ORCA_WORKERS  parallel processes       (default: as many as cores and memory allow)"""
import os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
OUT = os.path.abspath(os.environ.get("ORCA_OUT", os.path.join(here, "build")))
os.environ["ORCA_OUT"] = OUT
SCALE = os.environ.get("ORCA_SCALE", "0.75")
sys.path.insert(0, here)
from common import SHOTS, workers                               # noqa: E402
NR, NW = workers(), os.cpu_count()                      # rendering is limited by memory too
TH = str(-(-NW // NR))
SPP = dict(breach=12, swim=7, plunge=7)                # samples per pixel; OpenImageDenoise cleans up
LAST = dict(plunge=46)                                 # last visible frame, when a shot ends in black
PLAN = [(s, LAST.get(s, n - 1), SPP.get(s, 10)) for s, n in SHOTS]


def parallel(cmds):
    ps = [subprocess.Popen(c) for c in cmds]
    if any([p.wait() for p in ps]):
        sys.exit("a worker failed")


py = sys.executable
if "from ocean" in open("shots.py").read():               # shared light pattern of the waves, computed once
    subprocess.run([py, "-c", "import ocean; ocean.caustics()"], check=True)
for shot, last, spp in PLAN:
    parallel([[py, "render.py", shot, "--frames", f"0-{last}", "--part", f"{i}/{NR}", "--threads", TH,
               "--scale", SCALE, "--samples", str(spp)] for i in range(NR)])
parallel([[py, "post.py", "all", "raw", "graded", f"{i}/{NW}"] for i in range(NW)])
subprocess.run([py, "sound.py"], check=True)
subprocess.run([py, "edit.py", "graded", *sys.argv[1:2]], check=True)

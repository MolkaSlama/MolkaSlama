"""Build the whole film: python make_film.py [output.mp4]
Renders with Cycles, grades, synthesises the sound and cuts it together in
Blender's sequencer. Safe to interrupt: finished frames are kept and skipped.

environment: ORCA_OUT      work directory           (default ./build)
             ORCA_SCALE    render scale, 1 = 1920px (default 0.75)
             ORCA_WORKERS  parallel processes       (default: CPU cores)"""
import os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
OUT = os.path.abspath(os.environ.get("ORCA_OUT", os.path.join(here, "build")))
os.environ["ORCA_OUT"] = OUT
SCALE = os.environ.get("ORCA_SCALE", "0.75")
NW = int(os.environ.get("ORCA_WORKERS", os.cpu_count()))
# shot, last frame that is visible, samples per pixel (OpenImageDenoise cleans up)
PLAN = [("breach", 95, 10), ("eye", 103, 8), ("pod", 137, 7), ("rise", 43, 7), ("kelp", 95, 7), ("sonar", 113, 7), ("plunge", 46, 7)]


def parallel(cmds):
    ps = [subprocess.Popen(c) for c in cmds]
    if any([p.wait() for p in ps]):
        sys.exit("a worker failed")


py = sys.executable
subprocess.run([py, "-c", "import ocean; ocean.caustics()"], check=True)
for shot, last, spp in PLAN:
    parallel([[py, "render.py", shot, "--frames", f"0-{last}", "--part", f"{i}/{NW}", "--threads", "1",
               "--scale", SCALE, "--samples", str(spp)] for i in range(NW)])
parallel([[py, "post.py", "all", "raw", "graded", f"{i}/{NW}"] for i in range(NW)])
subprocess.run([py, "sound.py"], check=True)
subprocess.run([py, "edit.py", "graded", *sys.argv[1:2]], check=True)

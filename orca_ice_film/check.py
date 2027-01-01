"""Verify a finished film: length, streams, loudness, single-frame glitches, contact sheet.
usage: python check.py film.mp4 [sheet.png]      (needs ffmpeg)"""
import re, subprocess, sys
import numpy as np

f = sys.argv[1]; sheet = sys.argv[2] if len(sys.argv) > 2 else f.rsplit(".", 1)[0] + "_sheet.png"
run = lambda *c: subprocess.run(c, capture_output=True, text=True)
print(run("ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,nb_read_frames,duration", "-of", "csv", f).stdout.strip())
e = run("ffmpeg", "-hide_banner", "-i", f, "-af", "ebur128=peak=true", "-vn", "-f", "null", "-").stderr
print("loudness", re.findall(r"I:\s+(-?[\d.]+) LUFS", e)[-1:], "LUFS (aim for -14 to -17), peak", re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", e)[-1:], "dBFS (stay below -0.5)")
w, h = 480, 270
a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout, np.uint8).reshape(-1, h, w).astype(float)
d = np.array([np.abs(a[i] - (a[i - 1] + a[i + 1]) / 2).mean() for i in range(1, len(a) - 1)])
m = [np.median(d[max(0, i - 4):i + 5]) for i in range(len(d))]
print("frames that jump (cuts, flashes and blinks are fine, anything else is a glitch):", [i + 1 for i in range(len(d)) if d[i] > 2.2 * m[i] + .6])
n = max(1, len(a) // 48)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f, "-vf", f"select='not(mod(n,{n}))',scale=480:-1,tile=6x8", "-vsync", "0", "-frames:v", "1", sheet], check=True)
print("wrote", sheet)

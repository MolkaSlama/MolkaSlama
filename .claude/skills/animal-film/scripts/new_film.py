"""Start a film about another animal.
usage: python new_film.py NAME [folder] [--like legs|turtle|orca] [--title "THROUGH THE EYES OF A"] [--land]
Copies the engine into folder (default ./NAME_film), sets the title and file name, and puts the nearest
worked example in place as animal.py. --land also replaces the ocean scenes with the land ones."""
import argparse, os, re, shutil, sys

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("folder", nargs="?"); ap.add_argument("--like", default="legs", choices=("legs", "turtle", "orca"))
ap.add_argument("--title"); ap.add_argument("--land", action="store_true")
a = ap.parse_args()
slug = re.sub(r"\W+", "_", a.name.lower()).strip("_")
dst = os.path.abspath(a.folder or slug + "_film")
if os.path.exists(dst) and os.listdir(dst):
    sys.exit(f"{dst} exists and is not empty: choose another folder")
shutil.copytree(os.path.join(root, "engine"), dst, ignore=shutil.ignore_patterns("__pycache__", "build"), dirs_exist_ok=True)
if a.like != "orca":
    shutil.copy(os.path.join(root, "examples", a.like + ".py"), os.path.join(dst, "animal.py"))
p = os.path.join(dst, "common.py"); s = open(p).read()
s = s.replace('FILM = "orca_film"', f'FILM = "{slug}_film"')
s = s.replace('TITLE = ("THROUGH THE EYES OF AN", "ORCA")', f"TITLE = {(a.title or 'THROUGH THE EYES OF ' + ('AN' if slug[0] in 'aeiou' else 'A'), a.name.upper())!r}")
if a.land:
    shutil.copy(os.path.join(root, "examples", "shots_land.py"), os.path.join(dst, "shots.py"))
    shutil.copy(os.path.join(root, "examples", "sound_land.py"), os.path.join(dst, "sound.py"))
    s = re.sub(r"SHOTS = \[.*?\]", 'SHOTS = [("eye", 120), ("run", 552)]', s)
open(p, "w").write(s)
print(f"created {dst}\nnext: edit animal.py, then: python portrait.py animal   (look at build/portrait.png)")

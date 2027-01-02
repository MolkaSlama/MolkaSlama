# Through the Eyes of an Orca

A 28-second film (1920×1080, 24 fps, stereo) made entirely with Python code in
Blender. No AI video model, no stock footage, no downloaded models, textures or
sound samples: geometry, light, water, animation, music and sound effects are
all computed by the scripts in `orca_film/`.

**Watch:** [`orca_film.mp4`](orca_film.mp4)

| Time | Shot | What happens |
|---|---|---|
| 0:00 | The eye | An orca appears out of the haze, comes alongside and looks at us; we drift into its eye |
| 0:04 | The swim | One unbroken take: beside mother, calf and bull into a forest of giant kelp, down between the stalks to the sea floor, then straight up to the light |
| 0:20 | The breach | Alone in the air, he discovers the world above: sun, gulls, mountains, a sail far out |
| 0:24 | The plunge | Back into the kelp forest with the family; the eyes close |

## Build it

```bash
python3.13 -m venv venv
venv/bin/pip install -r orca_film/requirements.txt    # includes Blender as a module (bpy)
venv/bin/python orca_film/make_film.py film.mp4
```

It renders on the CPU (about 3 hours on 4 cores) and can be interrupted and
resumed. `ORCA_SCALE=0.25` gives a quick preview.

## Second film: the coral reef

**Watch:** [`orca_reef_film.mp4`](orca_reef_film.mp4) (30 seconds, code in `orca_reef_film/`)

The same orca in a tropical sea. One unbroken take over a coral reef: a turtle alongside, manta rays passing
overhead against the sun, a whale shark coming out of the blue, moon jellies on the way up. Then a leap in front
of green islands, and home again beside a manta.

```bash
venv/bin/python orca_reef_film/make_film.py reef.mp4      # about 2 h 20 on 4 cores, 16 GB of memory
```

## Third film: under the ice

**Watch:** [`orca_ice_film.mp4`](orca_ice_film.mp4) (30 seconds, code in `orca_ice_film/`)

The orca under the Antarctic pack ice. One unbroken take: a seal at his side, emperor penguins diving in through a
crack of light, the blue wall of a drowned iceberg, a humpback whale passing below, then up to the one opening.
He leaps alone in front of icebergs and penguins in the low sun, and goes home under the ice. His family (a mother, her calf and a bull) swims with him on the way
and waits for him after the leap. The song is the one from the reef film.

```bash
venv/bin/python orca_ice_film/make_film.py ice.mp4      # several hours on 4 cores; stop and restart as you like
```

## Make one with another animal

This repository contains a Claude Code skill, [`animal-film`](.claude/skills/animal-film/SKILL.md). Open the
repository in Claude Code and type

```
/animal-film wolf in a snowy forest
```

It comes with a general animal builder (skeleton, skin, fur, eyes, walking, swimming), land and ocean
scenery, sound blocks, and a finished sea turtle and a neutral four-legged mannequin to start from.

## How it works

| File | Role |
|---|---|
| `common.py` | Timeline, mesh and shader-node helpers |
| `orca.py` | Orca anatomy lofted from body-section curves, markings, swimming motion |
| `ocean.py` | Ray-traced caustics, waves, underwater fog and colour absorption, bubbles |
| `creatures.py` | Giant kelp forest, sea floor, fractal terrain |
| `shots.py` | The four scenes with camera and animation |
| `render.py` | Cycles rendering to EXR |
| `post.py` | God rays marched through the caustic field, bloom, eyelids, colour grade |
| `spray.py` | Splash water: droplets with gravity and air drag, lit by the low sun |
| `sound.py` | Synthesised orca calls, echolocation, water, heartbeat and score |
| `edit.py` | Final cut, titles and sound in Blender's Video Sequencer |

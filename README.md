# Through the Eyes of an Orca

A 28-second film (1920×1080, 24 fps, stereo) made entirely with Python code in
Blender. No AI video model, no stock footage, no downloaded models, textures or
sound samples: geometry, light, water, animation, music and sound effects are
all computed by the scripts in `orca_film/`.

**Watch:** [`orca_film.mp4`](orca_film.mp4)

| Time | Shot | What happens |
|---|---|---|
| 0:00 | The eye | An orca appears out of the haze, comes alongside and looks at us; we drift into its eye |
| 0:04 | The pod | Its eyelids open: mother and calf on the left, the bull surges past on the right |
| 0:10 | The hunt | Through the kelp forest and a bursting school of herring |
| 0:14 | Under the ice | The family crosses beneath the pack ice, sunlight falling through the leads |
| 0:18 | The rise | Straight up through a school of herring, towards the light |
| 0:20 | The breach | Alone in the air, he discovers the world above: sun, gulls, mountains, a sail far out |
| 0:24 | The plunge | Back into the blue with the family; the eyes close |

## Build it

```bash
python3.13 -m venv venv
venv/bin/pip install -r orca_film/requirements.txt    # includes Blender as a module (bpy)
venv/bin/python orca_film/make_film.py film.mp4
```

It renders on the CPU (about 3 hours on 4 cores) and can be interrupted and
resumed. `ORCA_SCALE=0.25` gives a quick preview.

## How it works

| File | Role |
|---|---|
| `common.py` | Timeline, mesh and shader-node helpers |
| `orca.py` | Orca anatomy lofted from body-section curves, markings, swimming motion |
| `ocean.py` | Ray-traced caustics, waves, underwater fog and colour absorption, bubbles |
| `creatures.py` | Fish schools, kelp, rocks, pack ice |
| `shots.py` | The seven scenes with camera and animation |
| `render.py` | Cycles rendering to EXR |
| `post.py` | God rays marched through the caustic field, bloom, eyelids, colour grade |
| `spray.py` | Splash water: droplets with gravity and air drag, lit by the low sun |
| `sound.py` | Synthesised orca calls, groaning ice, water, heartbeat and score |
| `edit.py` | Final cut, titles and sound in Blender's Video Sequencer |

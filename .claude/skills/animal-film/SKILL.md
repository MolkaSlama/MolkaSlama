---
name: animal-film
description: Make a short realistic film "through the eyes of an animal" (wolf, lion, shark, turtle, eagle, horse, any species) entirely in Python and Blender, with synthesised sound and no AI video model. Use it whenever the user wants a video, animation, scene or 3D model of an animal built in code, asks for "the same film with another animal", "la même vidéo avec un loup / un dauphin", wants to change or extend one of these films, or wants a new species modelled, even if they only name the animal.
---

# Animal film

Produces a 28 s film (1920x1080, 24 fps, stereo) in which we enter an animal's eye and see its world.
Geometry, fur, light, movement, voice and music are all computed. The user asked for exactly that,
so never bring in an AI video model, stock footage, downloaded models, textures or sound samples.

Request: $ARGUMENTS

Reply in the language the user writes in, short and in plain words. They judge pictures, not code:
send images early and often.

## What makes these films good

Learned from the user's own feedback on the orca film; treat it as the brief unless they say otherwise.

- **Realistic from the first second.** The film opens on a real-looking animal in a finished world.
  No abstract intro, no scenery assembling itself.
- **One place, one long take.** Jumping between settings felt random. Pick one habitat and let one
  continuous camera move carry the middle of the film. Build the place in one function that every shot calls.
- **A logical little story.** Its eye, its family or a companion, travelling through the habitat, then a
  moment *alone* when it discovers the world in beautiful sunlight, then a return or a rest.
- **The camera is the animal.** Eye height, head bob at step rate, lean into turns, eyelids at the edges.
  In the discovery moment nobody else is in frame.

## Steps

Paths below are relative to this skill's folder, `${CLAUDE_SKILL_DIR}`.

1. **Settle the idea.** If the animal is missing, ask for it. Otherwise choose place and story yourself,
   say them in two or three sentences, and carry on; the user can redirect you when they see pictures.

2. **Create the project and tools.**
   ```bash
   python3 ${CLAUDE_SKILL_DIR}/scripts/new_film.py wolf wolf_film --like legs --land
   python3.13 -m venv venv && venv/bin/pip install -r wolf_film/requirements.txt
   ```
   `--like legs` for anything on four legs (a neutral mannequin: reshape it completely, it is no species), `--like turtle` for flippers, fins or bare skin, `--like orca` for whales
   and dolphins (keeps `orca.py`). `--land` for scenes on land; without it you get the ocean scenes, which
   still star the orca until you replace it. The `bpy` wheel needs the Python version named in its error
   message if 3.13 does not fit. Put the venv and `build/` in `.gitignore`.

3. **Build the animal** in `animal.py`. Read `references/creature-kit.md` first: it lists the builder's
   pieces and has recipes for body plans (dog-like, hoofed, big cat, bird, fish, whale, turtle).
   Write down real proportions before typing numbers (body length, shoulder height, leg and head length,
   eye position, pupil shape, coat zones). Wrong proportions are what makes an animal look fake.
   ```bash
   venv/bin/python wolf_film/portrait.py animal                                      # four sides, face, eye
   venv/bin/python wolf_film/portrait.py animal --view move0,move0.1,move0.2,move0.3   # the gait
   ```
   Look at every picture with the Read tool and compare it with what you know of the species. Expect three
   to six rounds. Do not start on scenes before the face and the eye hold up in close-up, because the film
   opens there. Then send the portrait to the user.
   Judge it next to your memory of a wildlife photograph, not next to the previous version: the user turned down
   the first animals as "not real". Work on `face` until it could pass for a photo, then the whole body.
   Set `SET = "water"` in animal.py for a swimmer's portrait.

4. **Stage the scenes** in `shots.py` and set `SHOTS` in `common.py` (frames must add up to 672 for 28 s).
   Read `references/film-craft.md` for staging, light, POV motion, sound and the traps already met.
   Check with contact sheets, first a few frames, then every 12th to 24th frame to judge the motion:
   ```bash
   venv/bin/python wolf_film/preview.py run 0,150,300,450
   venv/bin/python wolf_film/preview.py run 0-551:24
   ```
   Send the user a good sheet before the long render: changing course is cheap now and costs hours later.

5. **Compose the sound** in `sound.py` from the blocks in `synth.py`. Footfalls, wing or tail beats must use
   the same rate as the gait. Give the animal its own voice with `call()`.

6. **Render.** Time one frame at full settings first and tell the user how long it will take
   (frames x seconds / cores). Run in the background; finished frames are kept, so rerun the same command
   if it is cut off.
   ```bash
   venv/bin/python wolf_film/make_film.py wolf_film.mp4        # ORCA_SCALE=0.75 by default
   ```
   After changing a shot delete only `build/raw/<shot>`; everything else is reused.

7. **Check, then deliver.** `venv/bin/python wolf_film/check.py wolf_film.mp4` reports length, loudness and
   glitches and writes a contact sheet. Look at the sheet. You cannot hear the result, so say so and ask
   how the sound feels. Send the mp4, and commit it with the code if the project is a git repository.

## Files in a project

| File | Role |
|---|---|
| `animal.py` | The species: bones, body parts, coat, eyes, gait. **Written anew for each film** |
| `shots.py` | The scenes. **Rewritten for each film** |
| `sound.py` | The score. **Rewritten for each film** |
| `common.py` | Title, file name, timeline, mesh and shader helpers |
| `creature.py` | Turns `animal.py` into a skinned, furred, moving animal |
| `land.py` / `ocean.py`, `creatures.py` | Sky, ground, grass, spruces, hills / waves, caustics, fog, bubbles, kelp |
| `synth.py` | Sound blocks and mastering |
| `portrait.py`, `preview.py`, `check.py` | Look before you render |
| `render.py`, `post.py`, `edit.py`, `make_film.py` | Rendering, grading and eyelids, cut and titles, everything in order |
| `orca.py`, `spray.py` | The orca, and simulated splashes for a leap out of water |

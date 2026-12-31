# Staging, rendering and finishing

Contents: 1 timeline, 2 shot builders, 3 through its eyes, 4 land, 5 water, 6 sound, 7 render time, 8 traps

## 1 Timeline

`SHOTS` in `common.py`; 672 frames = 28 s. Shapes that worked: eye 104, one long take 392, discovery 96,
return 80 (orca); eye 120, one long take 552 (land example). `TITLE_AT` is the frame where the title appears.
Hide cuts in a blink, in darkness inside the pupil, or in a flash of light.

## 2 Shot builders

`def shot(n): ...; return update, dict(samples=, rays=None, grade=(exposure, saturation, lift rgb, gain rgb), sun=)`.
Create everything once; `update(f)` only poses. Move objects with `bake(obj, frame -> matrix, n)` so motion blur works.
Paths come from `PchipInterpolator` keys over time for speed, height and gaze: it never overshoots.
`post.py` holds what depends on shot names: `lid_opening` (blinks), god rays for water, flashes, fades. Add your
shots there. A `grade` in the settings overrides its table.

## 3 Through its eyes

- Camera at true eye height, lens 18 to 24 mm. A cat sees the grass from inside, a giraffe from above.
- Head bob at step rate but tiny (about 1 cm, .01 rad). Real animals stabilise their heads; more makes viewers sick.
- Lean into turns, look around with intent: at the companion, the path, then the light. Turn the gaze slower than 60 degrees/s.
- For the eye entrance: ease from 3 m to a few centimetres, slow blink at 60 %, focus on the near surface of the
  eye, stop the lens down as it closes in, widen the pupil, end in black.
- Something close must pass by (grass, leaves, bubbles): it gives speed and scale.

## 4 Land

`open_land(GOLD | DAY | COLD)` returns `haze`: pass it as `fog` to every material or things look pasted in.
`Ground(lane=...)` keeps a trail level so planted feet stay on it. `Grass`, `conifers`, `hills` as in `shots_land.py`.
Keep the sun low and ahead of the POV, on the visible side of the animal in the opening, and leave a gap in the trees
towards the sun, otherwise everything sits in shade. Desert, savanna, snow, jungle: change ground colours, grass height
and colour, and replace the conifers with your own plants built from `tube()` trunks, `Strands` and leaf meshes. Instance
a few models many times (same mesh data, new object).

## 5 Water

`shots.py` of the orca is the reference: `open_water()`, `forest()` (kelp that avoids everyone's path), bubbles, `breach()` for a
leap with `spray.py`. Pass both `fog` and `tint` to `materials()`: water swallows red light. Animals in a group need separate lanes;
check distances over the whole shot, tails swing wide. A camera near the surface must stay above or below the waves.

## 6 Sound

`Mix.add(sound, time, gain, pan)`, `seg()` for automation, `reverb`, then `master(mix, arc)` and `write()`. Under water everything is low-passed and
reverberant; on land it is dry and wide. Layers: place (wind, sea), body (steps, breath, heart), voices, sparse music that opens
from minor to major at the discovery. Leave a tenth of a second of near silence before the big moment. Aim for about -15 LUFS.

## 7 Render time

- 4 cores, scale .75, 7 to 10 samples with the denoiser: 35 to 60 s per frame and core, so 1.5 to 3 h per film.
- `use_light_tree = False` (already set) made dense plants 2.5 times faster. Each frame also has a fixed cost of
  several seconds, so tiny previews do not get proportionally faster.
- Run one process per core with `--threads 1` (make_film does). Never grade while a render is still writing.
- Sandboxes often stop a command after two hours: rerun it, finished frames are skipped.

## 8 Traps

- White speckles on leaves or fur: lower specular, raise roughness, before raising samples.
- `update(f)` must depend only on f: frames are rendered out of order by several processes. Seed every random generator.
- Changing `SHOTS` lengths shifts the numbering of graded frames: delete `build/graded` and rerun `post.py`.
- Changed `animal.py` or `shots.py`? Old frames in `build/raw/<shot>` are silently reused until you delete them.
- Check animals against the ground, plants and each other on a sheet with every 12th frame, not on three stills.

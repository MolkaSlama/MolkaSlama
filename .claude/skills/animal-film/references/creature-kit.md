# Building a species with creature.py

Contents: 1 the spec, 2 pieces, 3 bones, 4 coat and fur, 5 eyes, 6 movement, 7 body-plan recipes, 8 when it looks wrong

`examples/fox.py` (fur, legs) and `examples/turtle.py` (bare patterned skin, flippers) are complete and
tested. Start from the nearer one and change numbers before inventing structure.

## 1 The spec

`animal.py` is a module in metres. **+X is forward, +Z up, the left side is +Y.** Land animals stand on
z = 0; swimmers and fliers have their body centre at the origin.

| Name | Meaning |
|---|---|
| `BONES` | `name: (parent, head, tail, radius)`, parents before children; wrap in `pair()` and write only `.L` bones |
| `parts()` | list of closed pieces; they are fused into one skin |
| `paint(P, N)` | dict of masks 0..1 per vertex: `dict(white=..., black=...)` |
| `HAIR(P, N)` | `(length in m, comb direction)` per vertex; only with fur |
| `EYES` | `dict(bone, pos, dir, r, open=(half width, half height in degrees), tilt, sink)` for the left eye |
| `sculpt(P, N)` | optional fine detail: mouth line, nostrils, toes, scale seams |
| `materials(fog, tint)` | returns `(skin, fur or None, eyeball)` |
| `gait(t)` | returns `(turn, move, speed in m/s)` |
| `FUR`, `VOXEL`, `RELAX` | strand count, skin resolution, smoothing passes |

`VOXEL` should be about 1/250 of the body length. Any part thinner than about 2.5 voxels turns ragged:
thicken the ear or fin a little rather than lowering VOXEL for the whole body.

## 2 Pieces

- `tube(points, half_widths, half_heights, ref)`: trunk, neck, skull with muzzle, legs, tail. `ref` is the
  direction the widths are measured along (default sideways). Taper both ends so they close.
- `blade(root, tip, chord, lead, trail, thick, bow)`: ears, fins, flukes, flippers, wings. `chord` points to
  the leading edge; `lead` and `trail` give the outline at equal steps from root to tip.
- `ball(centre, radii)`: cheeks, nose, haunches, joints.
- `both(part)` adds the mirrored twin, `mirror(part)` returns only the twin.

Overlap pieces generously; the fusion makes smooth joins. Fur adds its own length to the outline, so make a
furred body thinner than the silhouette you want.

## 3 Bones

Each vertex follows the nearest bones measured in units of bone `radius`: give a thick limb a big radius.
Left limbs never pull right ones. Standard names make `quadruped()` work for any four-legged animal:
`body hips chest neck head`, `upper fore pastern hand`, `thigh shin hock paw` (each `.L`), `tail1 tail2 ...`.
Hind knees point forward, hocks backward; elbows backward. The rest pose decides which way joints bend.

## 4 Coat and fur

`coat_material(base, layers, ...)`: `base` and each layer are `(dark, light)` linear RGB, layers paint over in
order using the masks. Real "black" is about .01 to .04, "white" .5 to .75; pure values look like plastic.
Use darker colours for the skin than for the fur above it. `near(P, a, b, r=...)` makes a soft patch
around a line and `smooth(a, b, x)` a soft edge; use `np.abs(y)` to paint both sides at once.
Spots, stripes and scales: distances to scattered points (`cKDTree`), sines along the body, see turtle.

Hair length: face 4 to 13 mm, body 20 to 40, ruff and tail longer, legs about 7, nose and eyelids 0.
Comb backwards on the trunk, down on the legs, towards the tip on the ears. 170 000 strands suit a fox in
close-up; use a fraction for distant animals (`fur=.4 * FUR`). Feathers are not strands: build wing and
tail feathers as rows of overlapping thin `blade()`s or flat meshes, and use short strands only for down.

## 5 Eyes

`pos` is roughly on the surface; the builder slides the eye along `dir` until it sits in the head and opens a
socket. `sink` 1 is deep, .7 bulging. `eyeball_material(iris, size, pupil, shape)`:

| | size | shape | |
|---|---|---|---|
| dog, wolf, bear, big cats | .8 | 1 | round pupil, amber to brown |
| fox, small cats | .86 | 2.6 | vertical slit |
| horse, deer, sheep, goat | .9 | .4 | horizontal bar, very dark iris, eyes on the side |
| eagle, owl | .95 | 1 | bright yellow to orange, heavy brow, eyes forward |
| shark | .9 | 1 to 2 | near-black or pale grey |
| whales, seals, turtles | .8 | 1 | dark brown |

`creature.lids(0..1)` closes the eyes. `creature.point("head", p)` tells where a head point is now.

## 6 Movement

- `quadruped(spec, t, rate, stride, lift, gait)` with "walk", "trot" or "gallop". It returns the speed at
  which the feet do not slide: move the animal at exactly that speed. Rate falls with size: fox trot 1.9
  cycles/s, wolf 1.6, horse walk .9, elephant walk .5. Stride is about 70 to 90 % of leg length for a walk.
- `wave(t, rate, amp, chain, axis)`: `"yaw"` for fish, sharks, snakes, crocodiles; `"pitch"` for whales, dolphins,
  seals. Give the body a chain of 5 to 8 bones from chest to tail tip.
- Flippers and wings: turn shoulder, elbow and tip with growing delay, as `turtle.gait` does. Wings also fold on
  the upstroke. Big birds mostly glide.
- `rot(roll, pitch, yaw)` in radians: positive pitch is nose down, positive yaw is left. Turns are local to the parent.

## 7 Body plans

- **Dog-like, big cats**: fox spec. Wolf: 1.9x bigger, deeper chest, bigger head, legs 55 % of shoulder height,
  shorter ears. Cats: rounder skull, short muzzle, long low back, tail thin.
- **Hoofed**: longer cannon bones (`pastern`, `hock`), hoof as a short tapered tube, no toes, deep narrow chest,
  long neck, mane as long HAIR on the crest, body hair 5 to 8 mm.
- **Elephant, rhino**: pillar legs (upper and lower nearly straight), no fur, wrinkles in `sculpt` with stretched noise,
  trunk as a bone chain, ears as big thin blades with their own bones.
- **Fish, shark**: one trunk tube flattened sideways, vertical tail blade, `wave(axis="yaw")`, belly pale and back
  dark (countershading). Keep the head almost still.
- **Whale, dolphin**: use `orca.py` as reference, or a trunk tube with horizontal flukes and `wave(axis="pitch")`.
- **Bird**: trunk and head tubes, wings with three bones, feathers as separate overlapping blades, feet tucked
  in flight.

## 8 When it looks wrong

- *Toy-like*: head too big or legs too thick. Check the ratio shoulder height : body length : head length.
- *Staring*: iris fully visible all round. Lower `open`, raise `sink`, darken the iris.
- *Limb collapses when bent*: bone heads are not inside the joint, or the radius is too small.
- *Colours bleed onto a neighbour*: the mask is a simple slab or ellipse; add a second condition (see the neck in `turtle._shell`).
- *Bald patches*: `HAIR` length under .8 mm grows nothing; check the masks that multiply it.

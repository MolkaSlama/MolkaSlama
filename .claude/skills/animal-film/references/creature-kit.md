# Building a species with creature.py

Contents: 1 the spec, 2 pieces, 3 bones, 4 coat and fur, 5 eyes, 6 movement, 7 body-plan recipes, 8 when it looks wrong

`examples/legs.py` (neutral four-legged mannequin with fur) and `examples/turtle.py` (a finished sea turtle: bare patterned
skin, flippers) are tested. Start from the nearer one; legs.py has the right structure but no species' proportions or coat.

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
- `blade(root, tip, chord, lead, trail, thick, bow)`: fins, flukes, flippers, wings. `chord` points to
  the leading edge; `lead` and `trail` give the outline at equal steps from root to tip.
- `cup(root, tip, face, width, depth, thick)`: a hollow ear, open towards `face`.
- `ball(centre, radii)`: cheeks, nose, haunches, joints.
- `both(part)` adds the mirrored twin, `mirror(part)` returns only the twin.

Overlap pieces generously; the fusion makes smooth joins. Fur adds its own length to the outline, so make a
furred body thinner than the silhouette you want.

Build the head from measurements of the real species (nose to eye, eye to ear, muzzle width, eyeball size): look them up or
recall them, and write them in the docstring. `legs.H(forward, side, up)` places everything relative to the eyes, so the whole
head can move or tilt with one number. A real head has a braincase, a step in front of the eyes, a narrow bridge, cheek
muscles, brows, whisker pads and a separate lower jaw.

## 3 Bones

Each vertex follows the nearest bones measured in units of bone `radius`: give a thick limb a big radius.
Left limbs never pull right ones. Standard names make `quadruped()` work for any four-legged animal:
`body hips chest neck head`, `upper fore pastern hand`, `thigh shin hock paw` (each `.L`), `tail1 tail2 ...`.
Hind knees point forward, hocks backward; elbows backward. The rest pose decides which way joints bend.

## 4 Coat and fur

The user rejected the first animals of this kit because they "do not look real". What made the difference, in
order of effect: single hairs visible against the light, more than one colour per hair, an eye with lids and
depth, a head built from real measurements, and an outdoor picture instead of a grey set.

**Fur.** `fur_material(base, layers, ...)` is used for the strands and `coat_material` for the skin below. The
`Fur` class makes dense wavy underfur plus long straight guard hairs that gather in locks. Each hair is grey at the
root, coloured in the middle, and where the `tick` mask is high a share of them ends in black. `base` and each
layer are `(dark, light)` linear RGB, painted in order by the masks; single hairs mix across the borders, so do not
soften masks too much. Hair scatters light and looks much paler than its colour value: a strong rusty red needs
`(.135, .030, .0045)` to `(.36, .105, .016)`, black about .003 to .014, white about .4 to .7.

- Give at least four zones: darker back, plain flank, pale belly and throat, dark points. One flat colour is a toy.
- Skin (`dim` in legs.py): close to the coat but a little greyer, `rough=.95`, so a thin spot never shines.
  Only the nose is moist: `gloss=("nose", roughness, specular)`.
- Lengths: muzzle 4 mm, forehead 6 to 12, cheeks 35, body 43, breast 56, tail 90, ears 6 outside and 10 to 22 inside,
  legs 6 to 10. Nose and lid margin 0. Short fur is automatically denser.
- Comb backwards on the trunk, down on the legs, away from the nose on the head, up on the ears.
- `FUR = 1200000` for a close-up of a medium animal. Each render process then needs about 3.7 GB; `MEM_GB` in shots.py
  tells the engine, which starts fewer processes. Use `fur=.6` or less for animals further away.
- `WHISKERS()` returns `(bone, root, direction, length)` for the left side; also use it for brow hairs.
- Horse, cow, seal: same class with 5 to 12 mm hair. Feathers are not strands: build wing and tail feathers as rows of
  overlapping thin `blade()`s or flat meshes, and use short strands only for down.

**Bare skin, scales, shell.** Patterns painted per vertex look like a cartoon because the mesh is coarser than the
pattern. Use masks only for zones and draw everything small in the shader: `coat_material(..., detail=fn)` where
`fn(N, pos, col, rough)` returns `(colour, height in metres, roughness)`. `pos` is the rest position, so the
pattern stays on the skin when it bends. `scales(N, pos, size)` gives polygonal scales. Always give relief as well as
colour, uneven seams, and some dirt: algae, scratches, worn edges (see `_detail` in turtle.py).

`near(P, a, b, r=...)` makes a soft patch around a line, `smooth(a, b, x)` a soft edge; `np.abs(y)` paints both sides.
Stripes and spots of a furred animal: masks from sines or scattered points; the hairs break up their edges.

## 5 Eyes

`pos` is roughly on the surface; the builder slides the eye along `dir` until it sits in the head and opens a
socket. `sink` 1 is deep, .8 bulging. The skin is refined there and rises
into lids round an almond opening (`open`, `tilt`); the iris lies behind a clear cornea. `lid_edge(P, EYES)` is the distance from
the lid margin: use it for the dark rim (about 1.5 mm) and to shorten the fur towards the eye. `eyeball_material(iris, size, pupil, shape)`:

| | size | shape | |
|---|---|---|---|
| dog, wolf, bear, big cats | .8 | 1 | round pupil, amber to brown |
| small cats | .86 | 2.6 | vertical slit |
| horse, deer, sheep, goat | .9 | .4 | horizontal bar, very dark iris, eyes on the side |
| eagle, owl | .95 | 1 | bright yellow to orange, heavy brow, eyes forward |
| shark | .9 | 1 to 2 | near-black or pale grey |
| whales, seals, turtles | .8 | 1 | dark brown |

`creature.lids(0..1)` closes the eyes. `creature.point("head", p)` tells where a head point is now.

## 6 Movement

- `quadruped(spec, t, rate, stride, lift, gait)` with "walk", "trot" or "gallop". It returns the speed at
  which the feet do not slide: move the animal at exactly that speed. Rate falls with size: wolf trot 1.6
  cycles/s, horse walk .9, elephant walk .5. Stride is about 70 to 90 % of leg length for a walk.
- `wave(t, rate, amp, chain, axis)`: `"yaw"` for fish, sharks, snakes, crocodiles; `"pitch"` for whales, dolphins,
  seals. Give the body a chain of 5 to 8 bones from chest to tail tip.
- Flippers and wings: turn shoulder, elbow and tip with growing delay, as `turtle.gait` does. Wings also fold on
  the upstroke. Big birds mostly glide.
- `rot(roll, pitch, yaw)` in radians: positive pitch is nose down, positive yaw is left. Turns are local to the parent.

## 7 Body plans

- **Dog-like, big cats**: start from legs.py. Wolf: deep narrow chest, bigger head, legs 55 % of shoulder height,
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

- *Plastic*: skin shows through or shines. More strands, longer hair there, rougher and greyer skin.
- *Painted-looking fur*: the denoiser smeared it. Raise `crisp` (shot setting, .1 to .3; mixes the undenoised picture back) and samples.
- *Toy-like*: head too big or legs too thick. Check the ratio shoulder height : body length : head length.
- *Staring*: iris fully visible all round. Lower `open`, raise `sink`, darken the iris.
- *Limb collapses when bent*: bone heads are not inside the joint, or the radius is too small.
- *Colours bleed onto a neighbour*: the mask is a simple slab or ellipse; add a second condition (see the neck in `turtle._shell`).
- *Bald patches*: `HAIR` length under .8 mm grows nothing; check the masks that multiply it.

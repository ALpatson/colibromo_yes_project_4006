# Scene editing (`cpipe edit`)

The automatic "after" of the renovation tour: edits to a finished room (recolour a wall,
remove or swap furniture, clear a table, insert an object), with no one placing or masking
anything in 3D (decision D-027). This is Stage 3 research (PRD §10) started early.

| Phase | Command | Status |
|---|---|---|
| A. Geometry: up, floor, walls, ceiling, metric scale, previews | `cpipe edit prepare` | done |
| B. Labels for every Gaussian (text-prompted segmentation, voting) | `cpipe edit label` | done |
| C. Edits: recolor (done, limited on plain walls: D-030), remove, clear, insert, swap | `cpipe edit recolor ...` | in progress |
| D. Before/after in the viewer | | planned |

Everything is written under the run folder's `edits/`. The run's `scene.ply` and
`cameras.json` are only read; the manifest gets an `edits` section.

```
data/runs/<room>/edits/
├── scene_frame.json      up, floor, walls, ceiling, scale, floor-frame transform (prepare)
├── labels.npy            per Gaussian: class, confidence, views, object id (label)
├── objects.json          classes, counts, objects with boxes in metres (label)
├── masks/<frame>.npz     cached segmentation of each frame (label)
└── checks/prepare/, checks/label/   check images
```

## Phase B: `cpipe edit label`

Needs an NVIDIA GPU (4 GB is enough) and the optional packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e "pipeline[edit-ml]"
cpipe edit label --run data/runs/myRoom2                       # ~5 min for 60 frames
cpipe edit label --run ... --classes "wall,floor,table,chair" --frames 40
```

It runs `prepare` first if needed, segments the frames with Grounding DINO tiny + SAM 2.1
small (the models download once, about 1 GB, into the Hugging Face cache), then gives every
Gaussian a class by voting across frames, and splits furniture into objects (D-029).
Changing the classes or thresholds re-segments; other settings only redo the voting.

**Classes** (`--classes`, setting `label.classes`): the detector names everything with the
closest word in the list, so give common things their own word. The defaults: wall, floor,
ceiling, door, window, table, chair, sofa, bed, stove, cabinet, countertop, objects on table,
fridge, painting.

**`objects.json`**, per object: `id`, `class`, `instance` (1 = largest of its class),
`num_gaussians`, `confidence` (mean agreement), `size` [length, depth, height], `yaw_deg`,
`bottom` / `top` above the floor, `touches_floor`, `centre_floor_frame`, `centre_scene`, and
`unit` (`m`, or `units` when the room has no metric scale). Also the Gaussians per class and
the number left unknown.

**Check images** (`edits/checks/label/`): the filmed frame, its segmentation, and the splat
coloured by class (grey = unknown), with `legend.png`.

**Limits:** the detector confuses similar things (a free-standing table as "countertop"); a
thin object can split into several (table legs); 10-15% of Gaussians stay unknown. Edits check
confidence and sizes before acting.

## Phase C: edits

Every edit writes `edits/<name>/`: `scene.ply` (the run's own is never written),
`labels.npy`, `edit.json` (what was asked and changed, warnings) and `before_after/` previews
from the filmed poses that see the change best. `--from <name>` starts from an earlier edit.
An edit refuses (nothing written) for an unknown target, or fewer than 200 or too uncertain
(mean confidence < 0.55) Gaussians.

```bash
cpipe edit recolor --run data/runs/myRoom2 --target wall --color "#9CAF88" --name sage-walls
cpipe edit recolor --run ... --target chair --instance 1 --color "#202020" --from sage-walls
```

**recolor:** keeps each Gaussian's shading (lightness relative to the target's mean) and takes
the hue from the new colour; turns the view-dependent colour down. Only the paint changes:
Gaussians close (ΔE 20) to the main colour of their wall, so things on it keep theirs. Limit
(D-030): plain walls in a splat are a few huge hazy Gaussians around the wall, so on myRoom2
the walls barely change; that needs re-optimising the splat on repainted images.

## Phase A: `cpipe edit prepare`

```bash
cpipe edit prepare --run data/runs/myRoom2            # skipped if up to date
cpipe edit prepare --run data/runs/myRoom2 --force --views 6
cpipe edit prepare --run ... --set scale.heights_m.middle=1.2 --set frame.min_opacity=0.3
```

Takes 10-20 s for a 277k-Gaussian Brush room, about 1 min for a 2.8M-Gaussian gsplat room
(mostly the check images). How it works (details and results: D-028):

- **Up and floor:** up starts from the cameras' average up vector (phones are held upright).
  The floor is the lowest horizontal plane below every camera that spans the room; its normal
  refines up (myRoom2: by 2.8°). A table top is also horizontal and below the cameras, but it
  does not reach the walls and is not the lowest.
- **Ceiling:** the highest such plane above every camera, if enough of it was filmed.
- **Walls:** vertical planes with the cameras on their room side. Parallel planes in front of
  a wall (kitchen unit fronts) are kept as `vertical_surfaces`, useful later to align built-in
  appliances.
- **Scale (metres per unit) with a confidence:** from each filming pass's camera height above
  the floor (videos named `bottom` / `middle` / `up`, nominal 0.7 / 1.4 / 2.0 m, setting
  `scale.heights_m`), cross-checked with the ceiling height (2.2-3.2 m). If the passes
  disagree, a typical 2.5 m ceiling is used (confidence medium). Every assumption shows up as
  a warning. Expect "medium" until Phase B adds objects of known size.
- **Floor frame:** `to_floor_frame` / `to_metric_floor_frame` map scene coordinates to a frame
  with the floor at y = 0, +y up and +x along the longest wall. Not applied to `scene.ply`.

### `scene_frame.json`

| Key | Meaning |
|---|---|
| `up` | unit vector, scene coordinates (`up_from_cameras`, `up_correction_deg` for comparison) |
| `floor`, `ceiling` | planes `normal . p = offset` (normals point up), with the number of Gaussians on them; `ceiling` is null if not found |
| `walls`, `vertical_surfaces` | vertical planes (normals into the room), `from_point` / `to_point` on the floor, length and height range |
| `scale` | `metres_per_unit`, `confidence` (high / medium / low / none), `source`, per-pass heights, `ceiling_height_m`, `warnings` |
| `to_floor_frame`, `to_metric_floor_frame` | 4x4 row-major transforms |
| `room_size_units`, `inlier_tolerance`, `band_inside` | the tolerances used (plane membership: one tolerance behind a plane to three in front of it) |
| `flat_gaussian_alignment` | diagnostic: how flat Gaussians lie on the planes, for both quaternion orders |
| `fingerprint`, `settings`, `checks` | what it was made from (redone when scene.ply, cameras.json or settings change), check images |

### Check images (`edits/checks/prepare/`)

- `floor_plan.png`: the room from above in the floor frame (colour = height), walls, cameras,
  a 1 m bar.
- `<frame>.jpg`: the filmed frame, a CPU preview of the splat from the same camera, and the
  fitted planes (floor green, ceiling blue, one colour per wall).

The CPU preview (`edit/render.py`) projects each Gaussian's 2D ellipse with its base colour
(no view-dependent colour, no lens distortion), hides what is behind opaque Gaussians, and
draws big Gaussians in coarser layers. It is rough but runs anywhere; for a faithful render
of a filmed pose use the viewer's snapshot mode (`?run=runs/<room>&snap=<frame>`).

## Splat files (`utils/splat.py`)

`Splat.read(path)` keeps the file's header and all properties; `write(path)` gives back the
same bytes when nothing changed (only the vertex count is updated). Values are decoded and
encoded by name: `xyz`, `opacity` (sigmoid of the stored logit), `scales` (exp of the stored
logs), `quats` (unit w, x, y, z), `rgb` (0.5 + 0.2821 · f_dc), `sh_rest` (coefficient x
channel; stored channel-major). `subset`, `empty` and `concat` (by property name, so Brush and
gsplat files can be joined) build new splats. Meant to be reused by Step 3 (cleanup,
compression).

## Limits so far

- Scale confidence is at best "medium" without labelled passes filmed at the nominal heights.
- A glossy floor mirroring the room below it could be taken for the floor (not seen yet).
- Plain walls and floors are often a hazy layer of semi-transparent Gaussians in front of the
  real surface; plane membership allows for it with an asymmetric band.

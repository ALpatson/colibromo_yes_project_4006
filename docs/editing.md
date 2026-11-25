# Scene editing (`cpipe edit`)

The automatic "after" of the renovation tour: edits to a finished room (recolour a wall,
remove or swap furniture, clear a table, insert an object), with no one placing or masking
anything in 3D (decision D-027). This is Stage 3 research (PRD §10) started early.

| Phase | Command | Status |
|---|---|---|
| A. Geometry: up, floor, walls, ceiling, metric scale, previews | `cpipe edit prepare` | done |
| B. Labels for every Gaussian (text-prompted segmentation, voting) | `cpipe edit label` | planned |
| C. Edits: recolor, remove, clear, insert, swap | `cpipe edit recolor ...` | planned |
| D. Before/after in the viewer | | planned |

Everything is written under the run folder's `edits/`. The run's `scene.ply` and
`cameras.json` are only read; the manifest gets an `edits` section.

```
data/runs/<room>/edits/
├── scene_frame.json      up, floor, walls, ceiling, scale, floor-frame transform (prepare)
└── checks/prepare/       floor_plan.png + filmed frame | CPU preview | fitted planes
```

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

# Decision log

Short, ADR-style. Newest decisions at the bottom. Never delete an entry: mark it **Superseded by D-xxx** instead.

Each entry: **Context** (why a decision was needed), **Decision**, **Consequences**.

---

## D-001 · Initial tech stack (PRD §5) · 2026-10-08

**Context:** Stage 1 must go from phone video → Gaussian Splatting scene → phone viewer, with a backend for uploads and long GPU jobs. The team knows Django; the client wants a mobile experience.

**Decision:**

| Layer | Choice | Notes |
|---|---|---|
| 3D reconstruction | Nerfstudio `splatfacto` (gsplat) | Camera poses via COLMAP through `ns-process-data`; GLOMAP may be evaluated later. |
| GPU runtime | Linux + NVIDIA GPU (≥ 16 GB VRAM), CUDA, PyTorch, Docker (CUDA base image) | Machine not chosen yet (PRD §11 Q1). |
| Frame extraction | FFmpeg | |
| Post-processing | Python (numpy, plyfile) | |
| Compression | SPZ preferred; `.ksplat` / `.splat` fallbacks | Final choice in Step 3, based on what the viewer loads reliably. |
| Web viewer | Vite + TypeScript + three.js + Spark | Fallback: GaussianSplats3D or PlayCanvas. |
| Backend | Django + Django REST Framework | |
| Jobs | Celery + Redis | Training takes 10–60 min. |
| Database | PostgreSQL (SQLite only for local dev) | |
| Storage | MinIO locally, any S3-compatible service later | Presigned URLs. See D-002 for the image. |
| Mobile | React Native + Expo (dev build), TypeScript | `react-native-vision-camera`, `react-native-webview`. |
| Orchestration | Docker Compose | |
| AI APIs | OpenRouter, **not used in Stage 1** | Reserved for Stage 3. |
| Tooling | Git + GitHub, pre-commit, Ruff + Black, ESLint + Prettier, pytest, vitest/jest | |

**Consequences:** two separate machines: dev laptops (no GPU) and a GPU host for the worker. The pipeline must be runnable in Docker and as a library.

---

## D-002 · Use `pgsty/minio` instead of the official MinIO image · 2026-10-08

**Context:** The PRD specifies MinIO for local S3-compatible storage. On 2026-10-08 the official `minio/minio` and `minio/mc` images could not be pulled anonymously from Docker Hub or Quay (registry returns 401 Unauthorized; for comparison, `redis` returns 200). MinIO Inc. stopped publishing free community images in 2025.

**Options considered:** `pgsty/minio` (community fork of the same MinIO server, "Silo", by Pigsty, AGPLv3); RustFS (different S3-compatible server); SeaweedFS (S3 gateway, no console).

**Decision:** use `pgsty/minio:RELEASE.2026-08-04T00-00-00Z` and `pgsty/mc:RELEASE.2026-09-16T00-00-00Z`, pinned. Same server, CLI and environment variables as MinIO, so the rest of the PRD stays valid.

**Consequences:**
- Third-party maintainer: pin tags and re-check before upgrading.
- All app code must talk plain S3 (boto3) and never MinIO-specific APIs, so storage can be swapped (RustFS, SeaweedFS, AWS S3, …) by changing configuration only.
- Storage data uses a bind mount (`MINIO_DATA_DIR`, default `./data/minio`), so each developer chooses which disk holds the videos. Postgres and Redis use named Docker volumes (small, and Postgres has permission issues on Windows bind mounts).

---

## D-003 · Pin TypeScript 6.0 for linting · 2026-10-08

**Context:** TypeScript 7.0 is the latest release, but `typescript-eslint` 8.71.1 (latest) only supports `typescript >=4.8.4 <6.1.0`.

**Decision:** pin `typescript@6.0.3` in the root tooling `package.json`. The viewer and mobile packages should use the same major until typescript-eslint supports 7.x.

**Consequences:** revisit when typescript-eslint adds TS 7 support.

---

## D-004 · JS/TS lint tools run from a root `package.json` · 2026-10-08

**Context:** pre-commit's isolated Node environments cannot reliably resolve ESLint flat-config imports (`typescript-eslint`, `@eslint/js`) from the repo root, and editors (VS Code ESLint/Prettier extensions) need the tools in `node_modules`.

**Decision:** ESLint and Prettier are pinned in a private root `package.json` (+ lockfile). The pre-commit hooks call them via `npx --no-install` (`language: system`). Developers run `npm install` once at the root.

**Consequences:** one extra setup command; editor and pre-commit use the same versions. Prettier formats only JS/TS/JSON/CSS/HTML; Markdown and YAML are left as written (so the PRD isn't reformatted).

---

## D-005 · Train with gsplat's `simple_trainer.py` instead of Nerfstudio `splatfacto` · 2026-10-08

**Context:** PRD §5 specifies Nerfstudio `splatfacto`. Checks on 2026-10-08:
- Nerfstudio is dormant: last release v1.1.5 (2024-11), last commit 2025-07. It pins `gsplat==1.4.0`.
- On Google Colab (Python 3.13, PyTorch 2.11, CUDA 13.0), `pip install nerfstudio==1.1.5` downgrades `numpy` and `protobuf` (breaking Colab packages), and compiling gsplat 1.4.0 was killed (out of memory).
- gsplat (the library splatfacto is built on) is actively maintained (commits in 2026-09). gsplat 1.5.3 compiled and rendered on Colab (with `MAX_JOBS=2`).

**Decision:** train with gsplat v1.5.3's official `examples/simple_trainer.py` (`default` strategy = original 3DGS densification, same algorithm family as splatfacto). Its requirements are installed except the `numpy<2.0.0` pin (Colab ships numpy 2; downgrading breaks Colab packages) and `fused-bilagrid` (only for an optional feature). *Correction 2026-10-09:* the COLMAP reader it uses (a pycolmap fork) **does** have one numpy-2 incompatibility, missed in the first check; it is patched automatically, see D-009.

**Consequences:**
- No `ns-train` / `ns-export` / `ns-eval`. Export = the PLY gsplat writes; evaluation in Step 2 will use gsplat's eval mode (`--ckpt`) instead of `ns-eval`.
- gsplat normalises the scene (`normalize_world_space`); we recompute that 4x4 transform with gsplat's own parser and store it in the manifest (needed for future "after" variants).
- The training script is not part of the gsplat wheel: the GPU machine needs a gsplat checkout (`GSPLAT_EXAMPLES_DIR`).
- If gsplat changes its example script, pin/adjust the version in one place (notebook + Dockerfile).

---

## D-006 · Call COLMAP directly instead of `ns-process-data` · 2026-10-08

**Context:** PRD R1.2 suggests COLMAP through Nerfstudio's `ns-process-data`. With D-005 Nerfstudio is not installed, and installing it (with PyTorch) on CPU laptops just to run COLMAP would cost several GB.

**Decision:** run `colmap feature_extractor`, `sequential_matcher` (video frames are ordered; exhaustive matching is optional) and `mapper` from the pipeline. Frames are extracted by our own FFmpeg step (blur filtering, downscaling), not by COLMAP.

**Consequences:** COLMAP renamed options between 3.x and 4.x (`SiftExtraction.use_gpu` became `FeatureExtraction.use_gpu`), so the pipeline reads `colmap <command> --help` and uses whichever name exists. Verified with COLMAP 4.2.1 (Windows); Colab/Docker use Ubuntu 24.04's packaged COLMAP. The output layout (`images/`, `sparse/0/`) is what gsplat reads.

---

## D-007 · Google Colab as the GPU until a GPU machine is chosen · 2026-10-08

**Context:** no Linux + NVIDIA machine yet (PRD §11 Q1); the team laptop has an AMD Radeon 760M (no CUDA), so training cannot run locally.

**Decision:** CPU steps (validate, frames, COLMAP) run anywhere, `--until poses` on laptops. Training runs on Google Colab's free T4 GPU through `pipeline/notebooks/colab_run.ipynb`. gsplat and fused-ssim have no prebuilt wheels for Colab's Python 3.13 / PyTorch 2.11, so the notebook compiles them once and caches the wheels on the user's Google Drive.

**Consequences:**
- Videos must be on Google Drive: only the team's own test rooms until Colibrimo approves (privacy, PRD §9).
- Free Colab sessions can disconnect; timings on a T4 will not match the PRD's 45 min target GPU.
- The Dockerfile (R1.8) is written for a future GPU machine but **untested**.

---

## D-008 · Presets ship inside the Python package · 2026-10-08

**Context:** PRD §6 shows `pipeline/presets/`. Presets must be available when the pipeline is installed with `pip install git+...` (Colab, Docker), where only the package is installed.

**Decision:** presets live in `pipeline/colibrimo_pipeline/presets/` (package data). Custom presets can be any YAML file passed with `--preset path/to/file.yaml`.

**Consequences:** none for users; the folder differs from the PRD's tree.

---

## D-009 · Automatic workarounds for gsplat v1.5.3's example trainer · 2026-10-09

**Context:** the first Colab training runs failed before training started:
1. `No module named 'datasets.colmap'`: gsplat's `examples/datasets/` has no `__init__.py`, so the HuggingFace `datasets` package preinstalled on Colab was imported instead.
2. `OverflowError: Python integer -1 out of bounds for uint64`: the pycolmap fork pinned by gsplat v1.5.3 (`rmbrualla/pycolmap@cc7ea4b`) has `INVALID_POINT3D = np.uint64(-1)`, which numpy 2 rejects. (This is why gsplat pins `numpy<2`; gsplat's main branch has since moved to the official `pycolmap` and numpy 2, but there is no release with that yet.)

**Decision:** `colibrimo_pipeline/gsplat_compat.py`, called by the `train` step, (1) adds an empty `examples/datasets/__init__.py` and (2) replaces that one line with `np.uint64(np.iinfo(np.uint64).max)` (same value and type). Both are idempotent and logged. Verified on 2026-10-09 by running gsplat v1.5.3's real COLMAP loader with numpy 2.4 on the room1 COLMAP model (108 images loaded, transform computed); regression tests in `pipeline/tests/test_gsplat_compat.py`.

**Consequences:**
- The pipeline edits files of a third-party checkout/package; acceptable for a pinned version, removable once gsplat releases the main-branch loader.
- Known, not fixed: the same pycolmap fork reads binary files with native `struct` `'L'` (4 bytes on Windows, 8 on Linux), so gsplat v1.5.3 training cannot read COLMAP models on **Windows**. Irrelevant for now (training needs Linux + NVIDIA: Colab, Docker).

---

## D-010 · Several videos per room · 2026-10-13

**Context:** the best room so far (myRoom2) came from three videos filmed at three heights (`bottom.mp4`, `middle.mp4`, `up.mp4`), merged by hand. The pipeline only accepted one video.

**Decision:**
- `cpipe run` takes `--video` several times and/or `--videos <folder>` (every `.mp4/.mov/.m4v/.mkv/.avi/.webm`, sorted by name); `run_pipeline()` takes one path or a list. Each video is named after its file (`bottom`), reduced to letters, digits, `-`, `_`; two videos with the same name are rejected.
- Durations: the 20 s **minimum applies to all videos together**, the 5 min **maximum to each video** (a short extra pass must not fail a run; one very long video is still suspicious).
- `frames.target_count` is shared between the videos **in proportion to their duration** (largest-remainder rounding, so the total is exact), each video keeping at least `frames.min_per_video` (20). The sharpest-frame selection and the static-video check run per video.
- Frames are named after their video, `bottom_00000.jpg`, **also for a single video** (`room1_00000.jpg` instead of `frame_00000.jpg`), so there is one naming rule and every frame knows its source. `frames.json` (run folder) lists each frame's file, video, index and timestamp; the manifest has a per-video summary.
- COLMAP uses one shared camera when all videos have the same resolution/orientation, otherwise one camera per frame (warning in `validate`).

**Consequences:** manifest input is now `input.videos` (list) and `validate` writes `input/videos.json` (was `input/video_info.json`). Run folders from before this change still resume: `extract_frames` reads the old single-video metadata.

---

## D-011 · Matcher chosen automatically (`poses.matcher: auto`) · 2026-10-13

**Context:** sequential matching only compares each frame with its neighbours in time, so frames from different videos are never matched and COLMAP splits the room into one model per video.

**Decision:** new default `poses.matcher: auto`:
- one video: `sequential` (as before);
- several videos: `sequential` with `SequentialMatching.loop_detection=1`, which also matches visually similar frames far apart in time (e.g. the same wall seen in another video).

`exhaustive` (every pair) stays available with `--set poses.matcher=exhaustive`; it also connects the videos but is about twice as slow (measurements below). A first version of this decision chose exhaustive matching up to 400 frames (`poses.exhaustive_max_frames`); the measurements below replaced that with loop detection for every multi-video run, and the setting was removed before being pushed.

Option names checked with COLMAP 4.2.1's `sequential_matcher --help` (`SequentialMatching.loop_detection`, `SequentialMatching.vocab_tree_path`). Loop detection needs a vocabulary tree: per COLMAP's tutorial, "A default tree will be automatically downloaded and cached" when no path is given (internet needed the first time); `poses.vocab_tree_path` can point to a local one. The chosen matcher and the reason are recorded in the manifest (`poses.info.matcher_reason`).

**Measured (2026-10-13, myRoom2, 3 videos, `balanced` = 300 frames, COLMAP 4.2.1 CUDA on an NVIDIA T500 4 GB, `poses.use_gpu=true`):**

| | Exhaustive | Sequential + loop detection (default) |
|---|---|---|
| Feature extraction | 36 s | 56 s |
| Matching | ~35 min | 13 min |
| Mapper | 6.5 min | 6.3 min |
| **Total `poses`** | **~41 min** | **20 min** |
| Frames registered | 300 / 300 | 296 / 300 (99%) |
| Models | 1 | 1 |
| Frames per video in the model (bottom / middle / up) | 121 / 106 / 73 | 117 / 106 / 73 |
| 3D points | 25,106 | 20,233 |

Both connect all three heights in one model. (Exhaustive wall-clock time was longer because the laptop slept for about an hour; the table excludes that pause.)

**Consequences:** multi-video runs need internet the first time (vocabulary tree download). For comparison, COLMAP's own `automatic_reconstructor` (data type video, ~255 frames) took about 3 min on the same videos; it uses its own extraction/matching settings, which were not compared in detail. If `poses` stays the bottleneck, that comparison is the next thing to look at.

---

## D-012 · Tone-map HDR videos (iPhone) to SDR when extracting frames · 2026-10-13

**Context:** iPhones film in HDR by default (HEVC 10-bit, HLG transfer `arib-std-b67`, BT.2020, plus a Dolby Vision record). Extracted as is, the frames come out grey and washed out, and the splat inherits those colours. iPhone `.MOV` files also hold 2 audio and 6 data streams besides the video.

**Decision:**
- `validate` records each video's `pix_fmt`, `color_transfer`, `color_primaries`, `color_space` and flags it as HDR when the transfer is `arib-std-b67` (HLG) or `smpte2084` (PQ).
- `extract_frames` always reads only the main video stream (`-map 0:v:0`) and, for HDR, inserts the chain that worked in manual tests between frame sampling and downscaling:
  `zscale=tin=<transfer>:min=<matrix>:pin=<primaries>:t=linear:npl=100, format=gbrpf32le, zscale=p=bt709, tonemap=tonemap=hable:desat=0, zscale=t=bt709:m=bt709:r=tv, format=yuv420p`.
  Transfer, matrix and primaries come from ffprobe (BT.2020 if missing). Settings: `frames.hdr_tonemap` (default `true`), `frames.tonemap` (`hable`), `frames.hdr_peak_nits` (100).
- If the FFmpeg build lacks `zscale`/`tonemap` (they need libzimg), the step fails with a clear message instead of silently producing washed-out frames.

**Verified (2026-10-13, FFmpeg 9.0.2 gyan.dev full build):** `room1.MOV` (iPhone 16, HLG, portrait) is detected as HDR; 12 frames extracted with and without tone-mapping. Tone-mapped frames have normal colours (red door, wood tables, white walls; mean saturation 68 vs 41, darker blacks: 1st percentile 14.5 vs 24.6). Portrait rotation is still applied (720x1280). A synthetic HLG-tagged clip covers this in the tests (skipped if FFmpeg lacks libx264 or zscale).

**Consequences:** the setting is a boolean on purpose: YAML reads `off` as `false`, so an `auto`/`off` choice broke `--set frames.hdr_tonemap=off`. Tone-mapped colours are an approximation of what the phone shows (hable keeps highlights soft; white walls come out very slightly warm); `frames.tonemap=mobius` is an alternative if colours look off.

---

## D-013 · Brush as a second trainer (`train.trainer: brush`) · 2026-10-13

**Context:** gsplat training needs Linux + an NVIDIA GPU with CUDA (D-005, D-007), so the team trains on Colab. Brush (https://github.com/ArthurBrussee/brush) trains Gaussian Splats through wgpu/Vulkan on NVIDIA, AMD and Intel GPUs, on Windows too; it already produced the team's best room (myRoom2) by hand on a laptop with an NVIDIA T500 4 GB.

**Decision:**
- `train.trainer: gsplat | brush` (default `gsplat`, unchanged). Brush is found through `train.brush_exe`, then `CPIPE_BRUSH`, then `brush_app` on PATH.
- Flags checked with `brush_app.exe --help` (v0.3.0, prints `brush-cli 0.3.0`): the dataset folder (`colmap/`, with `images/` + `sparse/0/`) is a **positional argument** (there is no `train` subcommand); `--total-steps`, `--sh-degree`, `--max-resolution` (default: `frames.max_long_side`, i.e. no further downscaling), `--max-splats` (new `train.max_splats`), `--seed 42`, and `--export-every <total-steps> --export-path train/ --export-name export_{iter}.ply` so only the final splat is written (`{iter}` is replaced by Brush, verified: `export_100.ply`). No `--with-viewer`, so it runs headless.
- `RUST_LOG=info` is set so Brush logs the GPU it uses (`cubecl_wgpu::runtime Using adapter AdapterInfo { name: ..., device_type: ..., backend: ... }`); the pipeline records it in the manifest (`steps.train.info.gpu`) and warns if it is not a discrete GPU.
- Brush trains on all frames (`test_every` only applies to gsplat).
- **Scene transform:** Brush does not normalise the scene: its PLY stays in COLMAP's coordinates (seen in the viewer prototype: COLMAP camera positions sit inside the Brush splat). This is **checked on every run**: COLMAP's sparse points lie on the room's surfaces, where the splat has its Gaussians, so in the same coordinates each COLMAP point has a splat right next to it. The check samples 1,000 COLMAP points and 50,000 splats (fixed seed, < 1 s) and requires the median nearest-splat distance to be below 1.5% of the scene size (median interquartile range of the COLMAP points). If it passes, `train/transform.json` and the manifest record the identity matrix with the check's numbers; if not, the step stops rather than record a wrong transform.
  A first version compared per-axis medians/spreads of both point sets; on myRoom2 one spread ratio came out at 1.50 (limit 1.6) because splats fill walls more evenly than sparse points, too close to the limit to trust, so it was replaced before being pushed.
- Brush is started in a persistent working folder (`~/.cache/colibrimo-pipeline/brush`) because it writes its GPU kernel-tuning cache (`target/autotune`) there; the PLY goes to `train/` through `--export-path`.

**Measured (2026-10-13, myRoom2 exhaustive run: 3 videos, 300 frames; Brush v0.3.0, `max_splats` 1,000,000, `max_resolution` 1280, SH degree 3, 30,000 steps):** Brush used the **NVIDIA T500** (`DiscreteGpu`, Vulkan) after setting `brush_app.exe` to High performance. Training took **58 min 50 s**; growth stopped at step 15,000 with **282,405 splats** (well under the 1,000,000 cap); `scene.ply` is **66.6 MB**. Coordinate check: median nearest-splat distance 0.0072 x scene size (threshold 0.015); the same splat moved by 10% of the scene size gives 0.064, rotated by 10 degrees 0.029.

**Consequences:** the team laptop can run the whole pipeline locally (no Colab needed for Brush). On laptops with two GPUs, Windows may give Brush the integrated one; set `brush_app.exe` to "High performance" in Windows Settings > System > Display > Graphics (the pipeline warns when this happens). gsplat stays the default for Linux GPU machines and Docker.

---

## D-014 · Unused COLMAP models leave `colmap/sparse/` · 2026-10-13

**Superseded by D-018:** `colmap/unused_models/` was still inside the folder Brush scans.

**Context:** COLMAP's mapper can split a capture into several models. The pipeline kept the largest as `sparse/0` and renamed the others `sparse/unused_N`. gsplat reads `sparse/0` explicitly, but **Brush loaded a small leftover model** instead of the real one when others were still inside the folder (manual test).

**Decision:** `poses` keeps only the largest model in `sparse/` (as `0`) and moves the others to `colmap/unused_models/model_N` (kept for debugging; cleared when `poses` re-runs). `train` with Brush also moves anything other than `0` out of `sparse/` before training, so run folders made before this change work too (idempotent, never overwrites).

**Consequences:** `colmap/sparse/` always contains exactly one model; `poses.info.other_model_sizes` still lists the other models' sizes.

---

## D-015 · `cameras.json`: camera poses for the viewer, in scene.ply's coordinates · 2026-10-13

**Context:** the viewer prototype levels the room from the cameras' "up" direction (phones are held upright), takes the eye height from the `middle_*` cameras and limits the walk area to where the cameras were. It read COLMAP's binary files through its own conversion script. The poses must be in the same coordinates as the splat, which differs between trainers (gsplat normalises, Brush does not).

**Decision:** `export` also writes `cameras.json`: for every registered frame its `name`, source `video`, `frame_index` and `time_s` (from `frames.json`; for older run folders the video is taken from the frame name), `position` (camera centre), `rotation_wxyz` (world-from-camera quaternion), `up` and `forward` unit vectors, and `camera_id`; plus `intrinsics` per COLMAP camera, `videos` (frames per video) and the `transform_4x4` used. Poses are converted from COLMAP's camera-from-world (`C = -Rᵀt`, axes = rows of R) and mapped with the run's scene transform `M = [sQ | m]`: `C' = sQC + m`, axes `Q·axis`. A small `images.bin` / `cameras.bin` reader lives in `utils/colmap_model.py` (camera model ids from COLMAP's `models.h`).

**Verified (2026-10-13, myRoom2, Brush/identity):** 300 cameras (bottom 121, middle 106, up 73); positions, up and forward identical (max difference 0.0) to the viewer prototype's independent JavaScript converter on the same `images.bin`. The gsplat case is covered by a test with a known scale + rotation + translation (a point in front of a camera stays in front of it at the scaled distance).

**Consequences:** the viewer only needs `scene.ply` + `cameras.json` from a run folder; no COLMAP files.

---

## D-016 · `cpipe ui`: a local web page for the pipeline (developer tool, not Step 5) · 2026-10-13

**Context:** testing captures means running long `cpipe run` commands with several options (videos, Brush settings, COLMAP on the GPU), watching the logs and resuming after failures. The team wants to do that by dropping videos on a page. The real service for this is PRD **Step 5** (Django + DRF API, Celery worker, MinIO storage), which is not started yet and is much bigger.

**Decision:** a small **local developer tool**, `cpipe ui`, inside the pipeline package:
- Python standard library only (`http.server` + a background thread; one HTML page with plain JavaScript): no new dependency, no database, no login.
- It calls `run_pipeline()` as a library: videos in `data/uploads/<room>/`, runs in `data/runs/<room>/`, one run at a time. Defaults: Brush, `max_splats` 1,000,000, `max_resolution` 1280 (a 4 GB GPU), COLMAP on the GPU when it is a CUDA build; `--set` overrides.
- Progress is read only from the run folder (`manifest.json` + Brush's `Refine iter` lines in `logs/train.log`), so the pipeline itself is unchanged. Resume = calling `run_pipeline()` again on the same folder (its resumability skips finished steps).
- Privacy: it listens on **127.0.0.1 only** (phones and other computers cannot connect), and rejects requests whose `Host`/`Origin` is not this computer (protection against DNS rebinding and cross-site requests from other web pages). Uploaded file and room names are reduced to safe characters; only video extensions are accepted.
- "Open in viewer" copies `scene.ply` + `cameras.json` into the viewer prototype's `public/runs/<room>/` (`--viewer`, `CPIPE_VIEWER_DIR`, or `~/3DViewing`) and opens `http://localhost:5173/?run=runs/<room>`.
- `Manifest.save()` now retries its atomic rename briefly: on Windows it fails while another reader (this page) has `manifest.json` open.

**Update 2026-10-14:** each uploaded video can be labelled bottom / middle / up on the page (default from the file name, e.g. `middle_take2.mp4`; saved in `uploads/<room>/labels.json`, files are not renamed). The label becomes the video's name in the run (`run_pipeline()` accepts named videos), so frames, `cameras.json` and the viewer's eye height (`middle`) work for files named by date. Changing the videos or labels of a room makes the next **Start** a fresh run (`force`), because the old frames carry the old names; **Resume** still reuses finished steps. The page shows each video's resolution/orientation/fps/codec and warns about mixed orientations and a missing "middle".

**Consequences:** **Step 5 replaces this tool** (uploads from the phone, jobs in a queue, storage, several users); nothing in the backend should build on it. No cancel button (stop the server with Ctrl+C; a running Brush process may need ending in Task Manager). Runs stop if the laptop sleeps or the server is closed; they can be resumed.

---

## D-017 · One COLMAP camera per video when the videos differ (never one per frame) · 2026-10-14

**Context:** D-010 used one shared camera when all videos have the same resolution/orientation, and otherwise `ImageReader.single_camera=0`, i.e. **one camera model per frame** (300 unknown focal lengths instead of a few), which is wrong in principle. It showed up in the NewRoom run (Samsung, two portrait passes + one landscape, 300 frames): 68 of 300 frames placed (23%), 5 models split along the walk (not by video), as many camera models as frames, and repeated "Matrix not positive definite" warnings in the mapper. The camera setting was suspected, but the measurements below show it was **not** the cause of that failure.

**Decision:** when the videos differ, `poses` runs COLMAP's `feature_extractor` once per video, with `--image_list_path` (that video's frames, from `frames.json`, written to `colmap/image_lists/<video>.txt`) and `ImageReader.single_camera 1`: one camera per video. Frames stay in the flat `colmap/images/` folder, so gsplat, Brush and `cameras.json` are unaffected (`ImageReader.single_camera_per_folder` would have needed sub-folders). Same-looking videos keep one shared camera. Never one camera per frame. `validate` now names each video's orientation and resolution in its warning and recommends filming all passes the same way (landscape); `cpipe ui` shows it before the run.

**Measured on NewRoom (2026-10-14, COLMAP 4.2.1 CUDA, T500, `balanced`, 300 frames):**

| Run | Cameras | Matcher | Frames placed | Models (sizes) |
|---|---|---|---|---|
| 3 videos, before (one camera per frame) | 300 | sequential + loop detection | 68 (23%) | 5 (68, 26, 25, 25, 20) |
| 3 videos, after (one camera per video) | 3 | sequential + loop detection | 68 (23%) | 5 (68, 26, 25, 20, 3) |
| 2 portrait videos only (one shared camera) | 1 | exhaustive (90 min) | 101 (34%) | 5 (101, 70, 65, 34, 10) |
| Manual method, no pipeline: plain FFmpeg `fps=2` (515 frames, no sharpest-frame selection), `colmap automatic_reconstructor --data_type video --quality medium --dense 0 --single_camera_per_folder 1` (6 min) | 3 | automatic (video: sequential + loop detection) | 136 of 515 (26%) | 8 (136, 52, 46, 43, 35, 19, 16, 14) |

So the camera models were **not** what broke NewRoom: with one shared camera and exhaustive matching, 280 of 300 frames are placed but in 5 pieces. Each piece mixes the videos and covers a stretch of the walk; in both portrait videos the walk breaks at the same moments (about 17 s, 35 s, 49 s and 62-66 s of an 80 s lap, i.e. at the room's corners), where frames are blurrier and overlap less (4-6 verified neighbours per frame vs 11-17 for myRoom2). The manual COLMAP method that worked on myRoom/myRoom2 fails the same way on these videos (largest model 26% of frames, 8 pieces), so the pipeline is not the cause. **Cause: the capture, most likely turning too fast at the corners**; the camera fix did **not** rescue NewRoom. Fix: re-film.

**Consequences:** the per-video camera is still kept: one camera per frame is wrong in principle and slows the mapper down. COLMAP is called once per video for feature extraction (same total work). Videos filmed with different settings still cost reconstruction quality: the capture guide asks for one orientation, 30 fps and H.264, and slow turns at the corners.

---

## D-018 · Leftover COLMAP models go outside `colmap/`; Brush checks it sees exactly one model · 2026-10-14

**Context:** run "testnew" (one iPhone HDR video): COLMAP placed 260 of 300 frames in the main model plus two small leftover models (18 and 2 frames), which D-014 had moved to `colmap/unused_models/`. Brush **scans the whole dataset folder** (`colmap/`, "Mounted VFS with 319 files") and mixed them: it logged "Loading colmap dataset with **18** images" (leftover `model_1`) and "Starting from colmap points **1285**" (leftover `model_2`). It trained 30,000 steps on that and produced 2,341 splats in the wrong coordinates; the coordinate check (D-013) rejected it correctly (median nearest-splat distance 1.16 x scene size, threshold 0.015). myRoom2 never showed it because COLMAP made a single model there.

**Decision:** leftover models go to `<run>/colmap_unused/` (next to `colmap/`, not inside it). Before training, Brush's step moves leftovers of older layouts out (`colmap/sparse/unused_N`, `colmap/unused_models/`) and then checks that the only COLMAP model anywhere under `colmap/` is `sparse/0`; otherwise it stops with a clear message before starting Brush. The coordinate check is unchanged. Existing run folders on the team laptop (Bathroom, NewRoom, NewRoom-fixed, NewRoom-portrait, testnew) were cleaned the same way on 2026-10-14.

**Verified:** testnew re-trained after the fix: Brush now logs "Loading colmap dataset with 260 images" and "Starting from colmap points 18568". Result: coordinate check 0.0109 x scene size (< 0.015), 668,690 Gaussians in 5525 s, `scene.ply` 157.8 MB, `cameras.json` with 260 cameras.

**Consequences:** the run folder layout has a new `colmap_unused/`; nothing else reads it.

---

## D-019 · Optionally continue with a partial room (`poses.allow_partial`) · 2026-10-14

**Context:** when COLMAP places fewer than `poses.min_registered_ratio` (70%) of the frames, `poses` stops (PRD R1.7). For a quick look at a capture that failed (e.g. NewRoom: 68-71 of 300 frames in the largest model), the team wants to continue with the frames that were placed, knowing the room will be incomplete.

**Decision:**
- New setting `poses.allow_partial`, **off by default** (R1.7 unchanged). When on and the ratio is below the limit, `poses` succeeds with a warning ("PARTIAL ROOM ...") instead of failing, as long as at least `poses.min_registered_frames` (20) frames are placed.
- The run is clearly marked: `steps.poses.info.partial` and `warning`, and a top-level `partial_room` in the manifest (frames placed / total / ratio / limit).
- No second COLMAP run: every COLMAP attempt is saved in `<run>/poses_attempt.json` (its result, the settings it depends on, and the frames it used). Continuing with the same frames and settings reuses that result; changed settings or frames recompute it. Without the option, the failure message says how to continue.
- `cpipe ui`: a "Continue anyway (partial room)" button appears only when `poses` failed for that reason with at least 20 frames placed; it asks for confirmation, resumes with `allow_partial`, and the result is marked "PARTIAL ROOM: N of M frames".

**Verified (2026-10-14, NewRoom-fixed):** without the option the run stops (71 of 300 frames, 24%); continuing reuses COLMAP's result in under a second and records `partial_room` (71/300).

**Consequences:** a partial room has missing parts and holes; it is a preview, not a substitute for re-filming. Only the largest COLMAP model is used (the other pieces stay in `colmap_unused/`).

## D-020 · Train on Google Colab after COLMAP on the laptop · 2026-10-15

**Context:** Brush on the laptop's 4 GB NVIDIA T500 takes about an hour for myRoom2 (58 min, 282,405 splats). The team wants to train with gsplat on a free Colab T4 instead, keeping COLMAP on the laptop (faster there, CUDA build). The old notebook could not continue a laptop run: `cpipe run` always needed the videos (not on Colab), it installed `main`, and the gsplat path's scene transform (which `cameras.json` uses) had only been unit-tested.

**Decision:**
- `cpipe run --output <run>` without `--video` continues a run folder with the inputs its manifest records (paths kept as recorded, e.g. Windows paths); videos are only read if validate or extract_frames must run again. The manifest records `until`.
- The `train` step runs the coordinate check (D-013) for gsplat too, after applying the recorded gsplat transform to COLMAP's points, and fails if it does not pass: a wrong transform would make `cameras.json` miss `scene.ply`. `cpipe check --output <run>` repeats it on a finished run and checks `cameras.json` (one camera per placed frame, same transform).
- Hand-over by zip (`colibrimo_pipeline/colab.py`): `<room>_for_colab.zip` holds only the outputs of validate/extract_frames/poses plus the manifest; the notebook returns `<room>_colab_result.zip` (scene.ply, cameras.json, manifest.json, transform, logs). Files go through Drive (`MyDrive/colibrimo/runs/<room>/`), uploaded and downloaded by hand: no Drive API, no credentials in the tool.
- Import (`cpipe ui`) is refused, with nothing changed, unless the result's `poses.finished_at` equals the room's (trained from this COLMAP result) and `cpipe check` passes. The manifest records `imported_result` (time, check).
- `cpipe ui`: "Stop after COLMAP (train on Colab)" (remembered by Resume), "Export for Colab", "Import Colab result", "Train on this laptop instead".
- The notebook installs the `step-1-pipeline` branch until it is merged.

**Verified (2026-10-15, laptop only):** myRoom2 exported (108 MB, 310 files, 10 s); the unzipped copy continued with `--output` only: validate, extract_frames and poses were reused, train started (stopped there: no gsplat on Windows). `cpipe check` passes on myRoom2 (0.0072) and testnew (0.0109). The gsplat path is covered with a fake trainer (transform applied, wrong transform caught). **Verified on Colab (2026-10-15, myRoom2, Tesla T4):** gsplat `default`, 30,000 steps in 1,825 s (30.4 min), 732,121 splats, 172.8 MB; coordinate check after gsplat's transform 0.0102 (pass); `cameras.json` 300 cameras; imported on the laptop with all checks passing.

**Consequences:** frames of a room go to Google Drive: only our own test rooms until Colibrimo approves (privacy note in the notebook and docs). The zip includes COLMAP's database (112 MB for myRoom2, compressed): not needed by gsplat, but it is a recorded output of `poses`, so without it Colab would redo COLMAP.

## D-021 · Score every training run on held-out frames; benchmark one change at a time · 2026-10-20

**Context:** the Colab gsplat run of myRoom2 had better colours than Brush, but more gaps and bubble-like blobs. Its settings (manifest + log): `default` strategy, 1600x900 frames, `test_every 8`. In gsplat v1.5.3 (`examples/datasets/colmap.py`) `test_every 8` keeps frames 0, 8, 16, ... (sorted by name) **out of training**: 38 of 300 frames were never trained on, and nothing was scored (`--eval_steps -1`). Quality was judged by eye only.

**Decision:**
- Every gsplat run scores its exported splat on the held-out frames (`colibrimo_pipeline/evaluate.py`, run in the GPU environment): PSNR, SSIM, LPIPS (AlexNet) as in gsplat's own evaluation, against the frames as gsplat's loader undistorts them; results in `steps.train.info.evaluation` and `<run>/eval/eval.json`; side-by-side images (real | rendered) for 5 fixed frames, plus the same views rendered with the plain COLMAP camera for comparing with the web viewer. The scorer renders `scene.ply` itself, so any trainer is scored the same way: a splat trained elsewhere (Brush on Windows) is scored with `cpipe evaluate` on Colab. Brush holds out the same frames (it trains on a copy of the dataset without them).
- `train.test_every: 0` trains on all frames, for a room's final result. gsplat v1.5.3 cannot do that (frame 0 is always held out), so `gsplat_compat` patches the two split lines (idempotent, logged, like D-009). `cpipe ui` keeps training Brush on all frames (`test_every 0`): the laptop cannot score.
- Typed training options instead of `extra_args`: `train.strategy: mcmc` with `train.max_splats` as MCMC's budget, `train.antialiased`, `train.bilateral_grid` (gsplat v1.5.3's `use_bilateral_grid`: per-frame colour/exposure correction). Their flag spelling is read from `simple_trainer.py --help` before training, so a wrong name fails at once.
- Benchmark (`bench.py`, `colab_benchmark.ipynb`): variants change one setting at a time from the baseline; `fullres` re-extracts the same frames at the video's resolution and scales COLMAP's cameras (poses identical), so it needs no new COLMAP run. Results and images go to `docs/benchmarks.md`; images that show a room stay outside the repository.
- A splat retrained on the laptop drops the manifest's `imported_result` (the page said "Trained on Google Colab" after a local retrain).

**Verified (2026-10-20, laptop):** full-resolution copy of myRoom2: 300 frames re-extracted at 1920x1080, worst frame 44.4 dB against the original downscaled (same frames), poses identical, cameras scaled by 1.2. Brush on 262 frames (38 held out) started on the NVIDIA T500. Notebook variant command run up to training (frames and COLMAP reused). Pending: the Colab benchmark itself.

**Consequences:** default runs train on 262 of 300 frames for myRoom2 until the settings are chosen; a final result should use `test_every 0`. Defaults are unchanged until the benchmark is reviewed.

## D-022 · The viewer prototype moves into the repository's `viewer/` · 2026-10-21

**Context:** the web viewer (first-person walk, tour hotspots, automatic levelling from the camera poses, snapshot mode) was built as a personal prototype in a separate folder outside git, so the team could not run it. The repository's `viewer/` was the Step 0 placeholder for Step 4.

**Decision:** the prototype becomes `viewer/` as the starting point for Step 4: source, scripts, configs and README only. Room data stays out of git (`viewer/.gitignore`: `public/runs/`, `public/splats/`, `public/colmap/`): splats show private interiors and weigh 60-700 MB; `cpipe ui` → *Open in viewer* copies a run into `public/runs/<room>/` locally. The default `public/config.json` names no room. `npm test` (type check + vitest 5.0.3 unit tests) runs in CI's viewer job; the repo's ESLint/Prettier hooks apply. `cpipe ui` now finds `viewer/` by default (then `~/3DViewing`, then `CPIPE_VIEWER_DIR` overrides both).

**Consequences:** Step 4 starts from working code instead of the placeholder; the README's planned `?src=<url>` loading and `postMessage` embedding for the mobile app are still to do.

## D-023 · Measure quality against training time with scored checkpoints · 2026-10-26

**Context:** an end user cannot wait an hour for a room, so the question for Step 2 is the best quality *within a time budget*, not the best quality at any cost. The myRoom2 benchmark (Colab T4, 2026-10-21, `data/bench/myRoom2_results/`, outside git) found the default gsplat settings best of the variants tested (baseline 29.7 dB PSNR in 30 min; MCMC, full resolution, anti-aliasing and the bilateral grid were no better and mostly slower; MCMC 2M ran out of the T4's memory). It did not measure how quality grows with training steps.

**Decision:** `train.checkpoint_steps` (gsplat only, e.g. `[7000, 15000]`): gsplat v1.5.3 saves the splat and its stats at those steps as well as at the end (`--save_steps` / `--ply_steps` take several values), and the train step scores each saved splat on the same held-out frames (`eval/step_<N>/`). Each checkpoint records its training time and peak GPU memory from gsplat's own `stats/train_step<N-1>_rank0.json` (`ellipse_time`, `mem`), so one run gives the quality-vs-time curve; the final splat also records `gpu_peak_mem_gb` (PRD R2.2). Benchmark variant `steps-curve` (= baseline + checkpoints at 7k and 15k); the results table gets one row per checkpoint and a GPU memory column. Brush ignores the setting with a warning (it scores only its final splat, on Colab).

**Consequences:** checkpoint splats stay in `train/ply/` (about 100-170 MB each on Colab, not in the result zip; the scores travel in `manifest.json`). Not yet verified on Colab: that this gsplat version accepts several values for `--save_steps`/`--ply_steps` (tyro list options, as for `--eval_steps`).

## D-024 · The coordinate check compares with every splat, not a sample · 2026-10-28

**Context:** MeetingRoom3 (1,400 frames, 933 placed) trained on Colab with gsplat (2,858,063 splats) failed the coordinate check: 0.0167 against the 0.015 limit. The check compared 1,000 COLMAP points with a random sample of 50,000 splats. Measured on that splat (Colab, 2026-10-28), from 1,000 COLMAP points: 0.0165 with the 50,000-splat sample, **0.0050 with all splats**, 0.4793 without the scene transform. The splat was correct; the sample thinned the splats out, which grows with the number of splats. The same check of the laptop's Brush splat of that room (1M splats) gave 0.0131, now 0.0043.

**Decision:** `identity_check` compares with every splat (brute force in chunks of about 50 million distances; about 6 s for 1M splats on the laptop). The limit stays 0.015, which is stricter than before since correct splats now score lower; wrong transforms still score far above it (tests: rescale, shift, 10 and 90 degree rotations).

**Consequences:** big rooms no longer fail a correct splat. The 0.0072 / 0.029 / 0.064 calibration in D-013 was measured with the sample.

## D-025 · The mobile app starts against the laptop (`cpipe ui --phone`), before the Step 5 backend · 2026-11-24

**Context:** Step 6 (mobile app) needs the Step 5 backend (scenes, uploads, jobs), which does not exist yet; about 3½ weeks of the project remain. The laptop already runs the whole pipeline through `cpipe ui`, but that page only listens on 127.0.0.1 (D-016), so a phone cannot reach it.

**Decision:** `cpipe ui --phone [PORT]` (default 8766) also starts a small API for the app, on the local network, with the PRD Step 5 `/api/v1/` paths where possible (`docs/api.md`). It is a separate server: the page and its `/api/*` routes stay on 127.0.0.1 only. Every route except `health` needs a pairing code (8 characters, kept in `data/phone_code.txt`, printed at start-up; 10 wrong codes in a minute lock everyone out for that minute). Both servers share one Runner, so there is still one run at a time. Differences from Step 5: a scene is a room folder and has one job (its run); videos are uploaded straight to the laptop (`PUT /scenes/{id}/videos/{file}`) instead of through presigned URLs; `GET /variants/{id}/` copies the splat into the viewer and returns its URL on the laptop's dev server (`npm run dev`, which already listens on the network). The viewer posts `loaded`, `progress` and `error` to the app's WebView (PRD R4.6, `docs/viewer.md`).

**Consequences:** the app works on a phone on the same Wi-Fi as the laptop while `cpipe ui --phone` and the viewer run, and anyone on that network who has the code can upload and start runs; networks that isolate devices (some school/office Wi-Fi) need a phone hotspot instead. The splat is sent at full size (60-170 MB) until Step 3 compresses it. When the backend exists, only the app's base URL and the upload call change.

## D-026 · The app runs in Expo Go and films with `expo-camera`, not `react-native-vision-camera` · 2026-11-25

**Context:** PRD R6.1 plans an Expo *dev build* because `react-native-vision-camera` needs native code. A dev build for iPhone needs a Mac or a paid Apple developer account (EAS); the team develops on Windows, and the app must be tested on an iPhone and an Android phone with little time left.

**Decision:** the app only uses modules included in Expo Go (SDK 58): `expo-camera` (`CameraView`, `mode="video"`, 1080p; H.264 on iOS since HEVC slows frame extraction), `expo-image-picker` (gallery, the original file), `expo-file-system/legacy` `createUploadTask` (raw PUT with progress, streamed natively), `expo-keep-awake` during uploads, `react-native-webview` for the viewer. Phones open it by scanning the QR code from `npx expo start --lan`.

**Consequences:** no build or developer account needed. Lost for now: exposure/focus lock and frame-rate control while filming (vision-camera features; the capture guide's manual lock in the phone's own camera app, then *Choose*, still works). A dev build can be added later without changing the screens.

## D-031 · Renovation experiment: edit every frame in 2D, retrain on the same poses · 2026-10-29

**Context:** the PRD leaves renovation to a later stage (§2.2, §10), but the team wanted to see early what a renovated room could look like, from a text the user types. Tried by hand on Room4 (Brush, 300 frames) on 28-29 Oct with Google's `gemini-3-pro-image` ("Nano Banana Pro"; the key in `.env` was a Google key, not an OpenRouter one).

**Decision:** an experimental `colibrimo_pipeline/renovate.py`, used by `cpipe renovate` and card 4 of `cpipe ui`:
- **Preview first:** one frame is renovated from the text and shown before and after; only when the person approves does the whole room go (about $0.14 and 15-20 s per frame, 4 calls in parallel).
- **Reference image:** every other frame is edited with the approved preview as a second image ("same room, already renovated"). Without it the model chose a different floor and colour in each frame; with it the floor colour and plank layout matched across views.
- **Same poses:** each result is resized back to the frame's size under the same name, and the run's COLMAP model is reused, so the "after" scene (`runs/<room>/after/`, a normal run folder trained from `train`) shares the "before" scene's coordinates. The viewer loads both into the same levelled group and switches with a Before / After button (or B); walk area, hotspots and eye height still come from the original scene. URL: `?run=runs/<room>&after=runs/<room>/after`.
- **View check:** the model sometimes straightens, reframes or zooms a frame (mostly the low, tilted pass). Each renovated frame is compared with its original by the correlation of their edge maps; frames below 0.6 are moved to `after/rejected/` and removed from the model with `colmap image_deleter` (from the original model, so a different threshold can be applied again). Room4: reframed frames scored below 0.45; frames that kept their view scored 0.95-1.0 for a recolouring and 0.6-0.8 when objects were removed or replaced, which is why the first threshold (0.8, chosen on the recolouring) was lowered.
- At least `poses.min_registered_frames` frames must be kept, or the renovation stops before training.
- API key: `GEMINI_API_KEY`, from the environment or the repository's `.env`; never logged.

**Consequences:** renovating a room costs roughly $20-45 and an hour of training on the laptop. Known limits, seen on Room4: new objects (a chair) are not always placed at the same spot in every view, which can blur or double them in 3D; glass is hard for splatting; the model may change things the text did not ask for (it removed a stool in one preview). The frames are sent to Google, so this is only for rooms whose owner agreed. This is a measure of the 2D-per-frame approach, not the Stage 3 research plan (3D-consistent editing).

## D-032 · Renovation: style presets, locked objects, Flash, colour check, fog cleanup, and the app's Renovate button · 2026-12-03

**Context:** D-031's renovation worked on Room4 but only from a free text, from the laptop, and with views that did not always agree. A teammate's style tests (464 frames of a kitchen renovated one by one in the Scandinavian style, plus Japandi and Modern minimalist on one view, Dec 2026) gave a good prompt but showed the problem of editing frames independently: frames 100 and 101, taken from nearly the same place, got different objects (a no-smoking sign became two "HYGGE" posters), and about half the frames failed our view check. Tests on room Fgg (2026-12-03, about 15 Gemini images) compared the models.

**Decision:**
- **Style presets** (`renovate.STYLES`: Japandi, Scandinavian, Modern minimalist) from the teammate's prompt: each existing piece is replaced by one of the same type at the same place. The person's own text can be added and wins over the style. `make_preview(..., style=)`, `cpipe renovate --style`, a Style menu on the laptop page, style cards in the app.
- **Locked rules** in every prompt: no object added or removed (no new posters, signs or text), architecture and camera untouched, and walls stay flat (no panelling or mouldings). Without the flat-walls rule the Scandinavian style panelled every wall, whose new lines made the views hard to check and to keep aligned.
- **Models:** both the preview and the frames use `gemini-3.1-flash-image` ("Nano Banana 2", about 10-15 s an image). On Fgg, Flash kept the camera view (edge score 0.42-0.81) where `gemini-3-pro-image` reframed its own preview (0.21) and, given the preview as reference, returned the reference's view instead of the frame's (-0.05 to 0.19). `PRO_MODEL` stays in the code for a prettier, less faithful preview. Ids checked against the models list of the team's key.
- **Colour check** (`colour_drift`): after every frame is renovated, each frame's colour change (renovated minus original, 4x4 grid, YCbCr) is compared with the median of a window of 5 neighbouring frames of the same pass; frames more than 12 away are dropped like those that fail the view check. On Room4-after-v2 (154 frames) and the teammate's 463 frames: median 2.7-2.8, 95% below 7.4-8.2; the 4 frames above 12 had been reframed or repainted (all also caught by the view check, so this is a second net, mostly for recolourings that keep the outlines).
- **Fog cleanup** (`clean_fog`) of the trained renovated splat: splats below 0.02 opacity and splats alone in their cell of a 100x100x100 grid over the room are removed (Room4/after: 5.8% and 10%). The trained file stays as `after/scene_raw.ply`; the result goes to `renovation.json` (`fog`).
- **The key** is read as `GEMINI_API_KEY`, else `OPENROUTER_API_KEY` (the team's `.env` named the same Google key that way).
- **The app** gets a Renovate button on a ready room (style cards with a sample picture, optional text, one view half before / half after, then the whole room after a confirmation), and the room's screen follows the renovation (views, then training). Phone API: `POST /scenes/{id}/renovation/preview/`, `GET` the same path for the picture, `POST /scenes/{id}/renovation/`, and `renovation` in the scene (docs/api.md).

**Consequences:** cheaper and faster than D-031 (Flash instead of Pro for every image). Still a 2D-per-frame method: new objects can differ between views and blur in 3D, and a narrow room filmed close up (Fgg) keeps fewer frames than an open one. The thresholds (colour 12, fog 0.02 and 1/100) were measured on two rooms only. Not yet run end to end from the phone on a whole room with real Gemini calls; the cleanup's visual effect was not yet compared in the viewer.

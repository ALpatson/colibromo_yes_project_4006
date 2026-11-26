# Changelog

One entry per PRD step (newest first). Dates are YYYY-MM-DD.

## 2026-11-26 · Stage 3: scene editing, Phase B labels

- `cpipe edit label --run <run>`: segments 60 filmed frames on the laptop's GPU (Grounding DINO tiny + SAM 2.1 small, cached), gives every Gaussian a class by depth-tested voting across frames plus the Phase A planes, spreads labels to Gaussians too transparent to vote, and splits furniture into objects with boxes in metres: `edits/labels.npy`, `edits/objects.json`, check images (D-029).
- Optional extras `edit` (scipy) and `edit-ml` (transformers, torchvision; CUDA torch from the PyTorch index). scipy joins the dev extra for CI.
- myRoom2: 14% of Gaussians unknown; the detector needs its own word for common things (fridge, painting).
- Mobile app: a video filmed in the app keeps its room and height in its file name and returns to its row by itself.

## 2026-11-25 · Stage 3 (early start): scene editing, Phase A geometry

- `cpipe edit prepare --run <run>`: up, floor, walls (and unit fronts), ceiling and metric scale with a confidence, fitted to the splat; `edits/scene_frame.json` with a floor-frame transform (not applied to scene.ply), and check images (floor plan; filmed frame | CPU preview | fitted planes). Run files are only read (D-027, D-028, `docs/editing.md`).
- `utils/splat.py`: read and write every splat property by name, byte for byte (Brush and gsplat), decoded opacity, scales, quaternions, colours and SH; reusable by Step 3.
- Checked on myRoom2 (Brush) and MeetingRoom3 (gsplat): quaternions are (w, x, y, z); nominal filming heights don't match how the rooms were filmed, so the scale comes from a typical ceiling height (medium confidence) for now.
- 266 CPU tests.

## 2026-11-24 · Step 6 (start): mobile app against the laptop

- `mobile/`: Expo SDK 58 app (Expo Router, runs in Expo Go): the laptop's rooms with their status, the laptop connection (address + pairing code), and the 3D room in a full-screen WebView with loading progress.
- `cpipe ui --phone`: a separate API on the local network with the Step 5 `/api/v1/` paths (scenes, video upload, jobs, variants), protected by a pairing code; the page stays on 127.0.0.1 (D-025, `docs/api.md`).
- Viewer: posts `loaded`, `progress` and `error` to the app's WebView (PRD R4.6, `docs/viewer.md`).
- 254 CPU tests.
- 2026-11-25: new scan flow: name a room, film each height in the app or choose videos from the gallery, upload with progress (streamed natively, screen kept awake), start processing and follow it live, then open the room in 3D. Expo Go modules only (D-026). `cpipe ui --viewer-port` for when 5173 is taken.

## 2026-10-28 · Step 1: coordinate check fix

- Fix (D-024): the coordinate check compares COLMAP's points with every splat instead of a 50,000-splat sample, which failed a correct splat of a large room (MeetingRoom3 on Colab, 2.9M splats: 0.0165 sampled, 0.0050 with all). The 0.015 limit is unchanged.

## 2026-10-26 · Step 2: quality against training time

- `train.checkpoint_steps` (gsplat): one run also saves and scores the splat at earlier steps, with the training time and peak GPU memory at each (D-023). The final splat records `gpu_peak_mem_gb` (PRD R2.2).
- Benchmark variant `steps-curve` (baseline + checkpoints at 7k and 15k); the results table has one row per checkpoint and a GPU memory column.
- `docs/benchmarks.md`: myRoom2 results from the 21 Oct Colab runs (baseline best: 29.7 dB in 29 min; MCMC, full resolution, anti-aliasing, bilateral grid no better).
- 244 CPU tests. Not yet run on Colab.

## 2026-10-21 · Step 4 (start): viewer prototype in the repository

- `viewer/`: the first-person room viewer prototype (Vite + TypeScript + three.js + Spark): automatic levelling, eye height and walk area from the camera poses, walk/tour modes with hotspots, debug panel, snapshot mode for the quality check (D-022). Room data stays out of git.
- `npm test` in `viewer/` (type check + vitest), run by CI.
- `cpipe ui` → *Open in viewer* uses the repository's `viewer/` by default.

## 2026-10-20 · Step 2 (start): measured training quality

- Every gsplat run scores its exported splat on held-out frames (PSNR, SSIM, LPIPS) and saves side-by-side images of 5 fixed frames (D-021); `cpipe evaluate` scores a splat trained elsewhere (e.g. Brush). Brush holds out the same frames.
- `train.test_every: 0` trains on all frames (final result); gsplat v1.5.3 needed a small patch for it.
- New training options: `train.strategy: mcmc` (+ `train.max_splats` budget), `train.antialiased`, `train.bilateral_grid`.
- Benchmark tooling: `bench.py` (variants, full-resolution copy with the same poses, results table, viewer comparison) and `pipeline/notebooks/colab_benchmark.ipynb` (resumable across Colab sessions). `docs/benchmarks.md`.
- Fix: retraining on the laptop no longer shows "Trained on Google Colab".

## 2026-10-15 · Step 1: train on Google Colab after COLMAP on the laptop

- `cpipe run --output <run>` without `--video` continues a run folder with the videos its manifest records (D-020).
- gsplat's `train` step runs the coordinate check after applying gsplat's scene transform; new `cpipe check --output <run>` (coordinate check, cameras.json count and transform).
- Colab notebook: installs the `step-1-pipeline` branch, trains `<room>_for_colab.zip` from Drive with gsplat, prints `cpipe check`, writes `<room>_colab_result.zip` to Drive.
- `cpipe ui`: "Stop after COLMAP (train on Colab)", "Export for Colab" (zip path and size), "Import Colab result" (checked before it replaces anything), "Train on this laptop instead".
- Docs: step-by-step Colab section in `docs/pipeline.md`. Not yet verified on Colab itself.

## 2026-10-13 · Step 1: pipeline improvements from manual tests

- Several videos per room (D-010): `--video` repeatable, `--videos <folder>`; per-video validation and metadata; frames shared by duration and named after their video (`bottom_00000.jpg`); `frames.json` records each frame's source video and timestamp.
- `poses.matcher: auto` (D-011): sequential + loop detection for several videos (myRoom2: all 3 videos in one model in 20 min, vs ~41 min with exhaustive, still available); one COLMAP camera per frame when the videos' resolutions differ.
- HDR videos (D-012): `validate` detects HLG/PQ (iPhone); `extract_frames` reads only the main video stream and tone-maps HDR to SDR with zscale + tonemap (`frames.hdr_tonemap`, `frames.tonemap`); clear error if FFmpeg lacks zscale.
- Brush as a second trainer (D-013): `train.trainer: brush` (Windows, any GPU), found via `train.brush_exe` / `CPIPE_BRUSH`; flags from `brush_app --help` v0.3.0 (`train.max_splats`, `train.max_resolution`); logs and records the GPU adapter; checks on every run that the splat is in COLMAP's coordinates and records the identity transform.
- Unused COLMAP models move to `colmap/unused_models/` (D-014), so trainers only ever see `sparse/0`.
- `export` writes `cameras.json` (D-015): every frame's name, source video, timestamp, position and orientation in scene.ply's coordinates (gsplat transform applied), plus intrinsics; `images.bin` / `cameras.bin` readers in `utils/colmap_model.py`.
- Docs: `docs/capture-guide.md` rewritten from the myRoom2 tests (three heights, walk along the walls facing in, slow turns, locked exposure/focus, nobody moving, iPhone HDR); `docs/pipeline.md` test overview; READMEs updated. 132 CPU tests.
- `cpipe ui` (D-016): local web page (127.0.0.1 only, standard library only) to upload a room's videos, run the pipeline with Brush, follow each step and Brush's progress, resume after a failure, and open the result in the viewer prototype. A developer tool; the Step 5 backend will replace it. `Manifest.save()` retries its rename on Windows while the page reads the file.
- One COLMAP camera per video when videos differ in resolution/orientation (D-017), instead of one per frame (correct in principle; it did not rescue the failed NewRoom capture, see D-017). `validate` and `cpipe ui` warn about mixed orientations; `cpipe ui` labels videos bottom / middle / up (names in the run, `run_pipeline()` accepts named videos) and shows each video's resolution/orientation/fps/codec. Capture guide: one orientation, 30 fps, H.264 on Samsung.
- Fix (D-018): leftover COLMAP models now go to `<run>/colmap_unused/`, outside `colmap/`. Brush scans all of `colmap/` and had mixed two leftover models in run "testnew" (2,341 splats, rejected by the coordinate check). Before training, Brush's step moves old leftovers out and checks that `colmap/sparse/0` is the only model.
- Partial rooms (D-019): `poses.allow_partial` (off by default) continues with the placed frames when COLMAP places fewer than 70% (at least `poses.min_registered_frames`, 20), reusing COLMAP's result from `poses_attempt.json`; marked `partial_room` in the manifest. `cpipe ui`: "Continue anyway (partial room)" button.

## 2026-10-08 · Step 1: reconstruction pipeline CLI (in progress)

- `pipeline/`: Python package `colibrimo-pipeline` with the `cpipe` CLI, also usable as a library (`run_pipeline`).
- Steps: `validate` (ffprobe), `extract_frames` (FFmpeg + blur filter + static-video check), `poses` (COLMAP, version-aware options, 70% registration threshold), `train` (gsplat `simple_trainer.py`), `export` (`scene.ply` + scene transform).
- Presets `fast` / `balanced` / `quality` (YAML) + CLI overrides (`--frames`, `--steps`, `--set`).
- `manifest.json` per run (inputs, resolved config, tool versions, git commit, per-step timings/results), combined + per-step logs, resumability (`--force`, `--from-step`, `--until`).
- Google Colab notebook for GPU training (gsplat/fused-ssim compiled once, cached on Drive).
- Dockerfile for a GPU machine (written, not tested).
- 61 CPU tests (incl. real FFmpeg runs on synthetic videos); CI installs FFmpeg and runs them.
- Decisions D-005 to D-008: gsplat instead of Nerfstudio, COLMAP called directly, Colab as GPU, presets inside the package.
- Not yet verified: a full run on a real room video (COLMAP + training on Colab).

## 2026-10-08 · Step 0: repository and tooling setup

- Monorepo layout from PRD §6 (files at the repo root), placeholder READMEs per package.
- Root README: purpose, architecture, prerequisites, quick start, team conventions (branch/PR workflow).
- `.gitignore`, `.gitattributes` (LF line endings).
- Pre-commit: Ruff + Black (Python), ESLint 10 + Prettier 3 (JS/TS, pinned in root `package.json`), general file checks incl. 1 MB max file size.
- `docker-compose.yml`: PostgreSQL 18, Redis 8, MinIO (`pgsty/minio` fork) + one-shot bucket creation.
- `.env.example` with every variable documented.
- `docs/decisions.md` started (PRD §5 decisions + Step 0 deviations: MinIO image, TypeScript pin).
- GitHub Actions CI: pre-commit lint job + one test job per package (skip until code exists).

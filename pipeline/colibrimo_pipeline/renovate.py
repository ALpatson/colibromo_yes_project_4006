"""Renovate a trained room from a text description (experiment, D-031).

Not part of the Stage 1 scope (PRD §2): started early as an experiment, see
docs/renovation.md. It uses Google's Gemini image model, so the room's frames
are sent to Google: only use it on rooms whose owner agreed to that.

Everything goes into the room's run folder, under ``after/``:

1. ``make_preview``: renovate one frame from the text. The person checks it;
   once approved it is the reference for every other frame, which keeps the
   new colours and objects consistent between views.
2. ``renovate_frames``: copy the run's training inputs to ``after/``, renovate
   every training frame (same file name, resized back to the original size)
   and drop the frames where the model moved the camera (edge check). The
   COLMAP camera poses are reused, so the "after" scene is trained in the same
   coordinates as the "before" one and the viewer can switch between them.
3. Train ``after/`` like any run folder: ``run_pipeline(None, after, config,
   from_step="train")`` (done by ``cpipe renovate`` and the UI), then
   ``clean_fog`` removes its transparent and lonely splats.

D-032 added the style presets, the locked rules, Flash for every image and the
colour check.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from colibrimo_pipeline.colab import files_for_colab
from colibrimo_pipeline.errors import PipelineError
from colibrimo_pipeline.manifest import MANIFEST_NAME
from colibrimo_pipeline.utils.proc import find_tool

# Models (D-032), ids checked against the models list of the team's key on
# 2026-12-03. Measured on room Fgg (Scandinavian, Dec 2026): Flash kept the
# camera view (edge score 0.42-0.81) where Pro reframed its preview (0.21) and,
# given the preview as reference, output the reference's view instead (-0.05-0.19).
# So both use Flash; PRO_MODEL stays for a prettier but less faithful preview.
PRO_MODEL = "gemini-3-pro-image"  # "Nano Banana Pro"
FRAME_MODEL = "gemini-3.1-flash-image"  # "Nano Banana 2"
PREVIEW_MODEL = FRAME_MODEL
MODEL = PREVIEW_MODEL
API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
KEY_NAME = "GEMINI_API_KEY"
# The team's .env first named the same Google key OPENROUTER_API_KEY: read it too.
KEY_NAMES = (KEY_NAME, "OPENROUTER_API_KEY")
REPO_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

AFTER_DIR = "after"
STATUS_FILE = "renovation.json"
PREVIEW_FILE = "preview.png"
REJECTED_DIR = "rejected"
IMAGES = Path("colmap") / "images"
SPARSE = Path("colmap") / "sparse" / "0"

# Edge correlation between a frame and its renovated version (1 = same outlines).
# Room4 (Oct 2026): frames the model reframed or straightened scored below 0.45;
# frames that kept their view scored 0.95-1.0 for a recolouring, and 0.6-0.8
# when objects were removed or replaced (their outlines change too).
MIN_ALIGNMENT = 0.6
# Colour check (D-032): how far a frame's colour change (renovated - original, on a
# 4x4 grid, YCbCr 0-255) is from its neighbours' in the same pass. Measured on
# Room4-after-v2 (154 frames) and a 463-frame Scandinavian test (Dec 2026): median
# 2.7-2.8, 95% below 7.4-8.2; the 4 frames above 12 were reframed or repainted.
MAX_COLOUR_DRIFT = 12.0
COLOUR_GRID = 4
WORKERS = 4
ATTEMPTS = 5

# Style presets (D-032), from the team's style tests (resultats_style, Dec 2026).
STYLES = {
    "japandi": "Japandi",
    "scandinavian": "Scandinavian",
    "modern_minimalist": "Modern minimalist",
}
STYLE_RULES = (
    "Reimagine the room in the {style} style. Modernise every existing element to "
    "match the style, keeping the room's structure and the exact position of every "
    "element.\n"
    "- Furniture: replace each existing piece with a {style} piece of the SAME TYPE "
    "at the SAME POSITION.\n"
    "- Decoration: replace each decorative item with a {style} equivalent at the same "
    "place.\n"
    "- Walls, floor, ceiling: update materials, colours and finishes to the {style} "
    "palette.\n"
    "- Built-in fixtures (kitchen units, bathroom vanities): update their finish to "
    "the style, at the same place."
)
# Sent with every image: what must not change (the team's "locked" prompt).
LOCKED_RULES = (
    "Locked, unless the renovation above explicitly asks to change it:\n"
    "- The set of visible objects: do not add or remove anything (furniture, "
    "fixtures, decorations, posters, signs, papers, lights, plants, textiles). Same "
    "number of items at the same positions. Do not add any text or lettering.\n"
    "- The architecture: walls, windows, doors, beams, ceiling height and slope stay "
    "untouched. Walls stay flat surfaces: change their paint or material, but add no "
    "panelling, mouldings, tile patterns or other new lines on them.\n"
    "- The camera: same angle, field of view, lens distortion, framing and "
    "perspective; do not straighten, crop, zoom or move it.\n"
    "- The lighting direction.\n"
    "Photorealistic, natural lighting, no watermark."
)

PREVIEW_PROMPT = "Renovate this room photo.\n{renovation}\n\n" + LOCKED_RULES
FRAME_PROMPT = (
    "Edit the FIRST image (the photo to renovate). The output must show exactly the "
    "same viewpoint, framing and composition as that first photo: every wall, window, "
    "door, piece of furniture and the floor stay at the same position in the picture. "
    "Do NOT output the reference image or its viewpoint. The second image (reference) "
    "shows the same room already renovated, seen from a different angle: use it only "
    "to see how the renovated surfaces and objects look, and copy their colours, "
    "materials and designs exactly.\n"
    "Renovation to apply, exactly as in the reference:\n{renovation}\n"
    "Keep every new or changed object where the matching old object stands in the "
    "first photo. If something is not visible in the first photo, do not add it.\n\n"
    + LOCKED_RULES
)

# Fog cleanup of the renovated splat (D-032): measured on Room4/after (227k
# splats): 5.8% below opacity 0.02, 10% alone in a cell of 1/100 of the room.
FOG_MIN_OPACITY = 0.02
FOG_CELLS = 100
RAW_SCENE = "scene_raw.ply"

# (photo, prompt, reference or None) -> edited image bytes; swapped out in tests.
EditFn = Callable[[Path, str, "Path | None"], bytes]


class RenovationError(PipelineError):
    """The renovation could not be done (message meant for the person using it)."""


# ---- API key and Gemini call -----------------------------------------------------------


def read_api_key(env_files: list[Path] | None = None) -> str:
    """GEMINI_API_KEY (else OPENROUTER_API_KEY) from the environment, else from
    ``.env`` (current folder, then the repository root). Never printed or logged."""
    files = env_files or [Path.cwd() / ".env", REPO_ENV_FILE]
    key = ""
    for wanted in KEY_NAMES:
        key = os.environ.get(wanted, "").strip()
        for path in files:
            if key:
                break
            if path.is_file():
                for line in path.read_text(encoding="utf-8-sig").splitlines():
                    name, sep, value = line.partition("=")
                    if sep and name.strip() == wanted:
                        key = value.strip().strip("'\"")
        if key:
            break
    if not key:
        raise RenovationError(
            f"No {KEY_NAME}: add it to the .env file at the repository root "
            f"({KEY_NAME}=...) or set it in the environment."
        )
    return key


def _image_part(path: Path) -> dict[str, Any]:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"inline_data": {"mime_type": mime, "data": data}}


def _post_json(
    url: str, body: dict[str, Any], headers: dict[str, str]
) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def gemini_edit(
    key: str,
    photo: Path,
    prompt: str,
    reference: Path | None = None,
    model: str = MODEL,
    post: Callable[..., dict[str, Any]] = _post_json,
) -> bytes:
    """One image edit with Gemini: returns the edited image (PNG or JPEG bytes)."""
    parts: list[dict[str, Any]] = [
        {"text": prompt},
        {"text": "Photo to renovate:"},
        _image_part(photo),
    ]
    if reference is not None:
        parts += [
            {
                "text": "Reference: the same room, already renovated, from another angle:"
            },
            _image_part(reference),
        ]
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    try:
        result = post(
            API_URL.format(model=model),
            body,
            {"x-goog-api-key": key, "Content-Type": "application/json"},
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        if exc.code == 429:
            raise RenovationError(
                "Google quota reached (HTTP 429): wait (or check billing), then resume. "
                + detail
            ) from exc
        raise RenovationError(f"Gemini HTTP {exc.code}: {detail}") from exc
    except OSError as exc:  # network, timeout
        raise RenovationError(f"Gemini request failed: {exc}") from exc
    candidates = result.get("candidates") or []
    answer = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
    for part in answer:
        data = part.get("inlineData") or part.get("inline_data")
        if data:
            return base64.b64decode(data["data"])
    reason = (
        candidates[0].get("finishReason")
        if candidates
        else result.get("promptFeedback")
    )
    raise RenovationError(f"Gemini returned no image (reason: {reason}).")


def gemini_editor(key: str, model: str = MODEL) -> EditFn:
    """An EditFn using Gemini that retries busy or failed calls with a growing wait."""

    def edit(photo: Path, prompt: str, reference: Path | None) -> bytes:
        for attempt in range(ATTEMPTS):
            try:
                return gemini_edit(key, photo, prompt, reference, model)
            except RenovationError:
                if attempt == ATTEMPTS - 1:
                    raise
                time.sleep(10 * 2**attempt)  # 10, 20, 40, 80 s
        raise AssertionError("unreachable")

    return edit


# ---- did the model keep the camera view? ------------------------------------------------


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (edges reflected), numpy only."""
    radius = int(3 * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(a, radius, mode="reflect")
    rows = np.apply_along_axis(np.convolve, 1, padded, kernel, mode="valid")
    return np.apply_along_axis(np.convolve, 0, rows, kernel, mode="valid")


def _edges(path: Path, size: tuple[int, int] = (320, 180)) -> np.ndarray:
    """Normalised, slightly blurred edge strength of a small grey version."""
    with Image.open(path) as image:
        gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    g = np.asarray(gray, dtype=np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = _blur(np.hypot(gx, gy), 1.5)
    return (mag - mag.mean()) / (mag.std() + 1e-6)


def alignment_score(original: Path, renovated: Path) -> float:
    """Correlation of the two images' outlines: colours change with a renovation,
    the outlines of walls, doors and corners should not (1 = identical)."""
    return float((_edges(original) * _edges(renovated)).mean())


def _grid_colour(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        small = image.convert("RGB").convert("YCbCr")
        small = small.resize((COLOUR_GRID, COLOUR_GRID), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32).reshape(-1)


def colour_drift(
    pairs: dict[str, tuple[Path, Path]], reach: int = 2
) -> dict[str, float]:
    """Per frame: how differently it was recoloured from its neighbours.

    ``pairs``: frame name -> (original, renovated). Frames next to each other in
    the same pass (``middle_00011`` / ``middle_00012``) see nearly the same part of
    the room, so they should be recoloured alike; a frame whose colour change is far
    from the median of its window's (itself and up to ``reach`` frames on each
    side, so one odd frame never sets the median) got a different room (0 = same
    change).
    """
    names = sorted(pairs)
    change = {n: _grid_colour(pairs[n][1]) - _grid_colour(pairs[n][0]) for n in names}
    drift = {}
    for i, name in enumerate(names):
        pass_name = name.rsplit("_", 1)[0]
        window = [
            change[names[j]]
            for j in range(max(0, i - reach), min(len(names), i + reach + 1))
            if names[j].rsplit("_", 1)[0] == pass_name
        ]
        drift[name] = (
            round(float(np.abs(change[name] - np.median(window, axis=0)).mean()), 1)
            if len(window) >= 3
            else 0.0
        )
    return drift


# ---- status (after/renovation.json) -----------------------------------------------------


def after_dir(run_dir: Path) -> Path:
    return Path(run_dir) / AFTER_DIR


def read_status(run_dir: Path) -> dict[str, Any] | None:
    path = after_dir(run_dir) / STATUS_FILE
    for _ in range(3):  # it may be replaced while we read it
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _save_status(run_dir: Path, status: dict[str, Any]) -> None:
    path = after_dir(run_dir) / STATUS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(status, indent=1), encoding="utf-8")
    partial.replace(path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_failure(run_dir: Path, message: str) -> None:
    """Mark the renovation as failed with ``message`` (shown by the UI)."""
    status = read_status(run_dir) or {}
    status.update(state="failed", error=message)
    _save_status(run_dir, status)


# ---- 1. preview -------------------------------------------------------------------------


def training_frames(run_dir: Path) -> list[Path]:
    """The run's training frames (the images COLMAP placed), sorted by name."""
    folder = Path(run_dir) / IMAGES
    frames = sorted(folder.glob("*.jpg")) if folder.is_dir() else []
    if not frames:
        raise RenovationError(
            f"{folder} has no frames: run the room up to camera poses (COLMAP) first."
        )
    return frames


def preview_candidates(run_dir: Path, count: int = 8) -> list[str]:
    """A few evenly spaced frames to choose the preview view from, preferring the
    eye-height ("middle") pass; the first one is the default."""
    names = [p.name for p in training_frames(run_dir)]
    pool = [n for n in names if n.startswith("middle_")] or names
    step = len(pool) / min(count, len(pool))
    picks = [pool[int(i * step)] for i in range(min(count, len(pool)))]
    middle = pool[len(pool) // 2]
    return [middle] + [n for n in picks if n != middle]


def describe(style: str | None, text: str) -> str:
    """The renovation as told to the model: a style's rules and/or the person's
    own words (which win over the style)."""
    parts = [STYLE_RULES.format(style=STYLES[style])] if style else []
    if text:
        parts.append(
            f"Changes asked by the owner (these win over everything else): {text}"
            if style
            else f"Renovation: {text}. Change only what this asks for."
        )
    return "\n".join(parts)


def make_preview(
    run_dir: Path,
    text: str,
    edit: EditFn,
    frame: str | None = None,
    style: str | None = None,
    model: str = PREVIEW_MODEL,
) -> dict[str, Any]:
    """Renovate one frame from a style (``STYLES``) and/or ``text`` into
    ``after/preview.png``.

    Starts a new renovation: an earlier ``after/`` folder (frames, trained
    scene) is deleted.
    """
    text = " ".join((text or "").split())
    style = style or None
    if style is not None and style not in STYLES:
        raise RenovationError(f"Unknown style '{style}': use one of {list(STYLES)}.")
    if not style and len(text) < 3:
        raise RenovationError(
            "Describe the renovation first (e.g. 'white walls, oak floor')."
        )
    names = {p.name: p for p in training_frames(run_dir)}
    frame = frame or preview_candidates(run_dir)[0]
    if frame not in names:
        raise RenovationError(f"No training frame '{frame}' in this run.")
    after = after_dir(run_dir)
    shutil.rmtree(after, ignore_errors=True)
    after.mkdir(parents=True)
    renovation = describe(style, text)
    status: dict[str, Any] = {
        "text": text,
        "style": style,
        "renovation": renovation,
        "model": model,
        "preview": {"frame": frame, "started_at": _now()},
        "state": "previewing",
    }
    _save_status(run_dir, status)
    try:
        edited = edit(names[frame], PREVIEW_PROMPT.format(renovation=renovation), None)
        Image.open(BytesIO(edited)).convert("RGB").save(after / PREVIEW_FILE)
    except Exception as exc:
        status.update(state="failed", error=str(exc))
        _save_status(run_dir, status)
        raise
    status["state"] = "preview"
    status["preview"]["finished_at"] = _now()
    _save_status(run_dir, status)
    return status


# ---- 2. every frame ---------------------------------------------------------------------


def _copy_inputs(run_dir: Path, after: Path) -> None:
    """The run's training inputs (manifest, frames, COLMAP) into ``after/``, once."""
    if (after / MANIFEST_NAME).is_file():
        return
    for path, rel in files_for_colab(run_dir):
        target = after / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _renovate_one(
    frame: Path, target: Path, prompt: str, reference: Path, edit: EditFn
) -> dict[str, Any]:
    start = time.monotonic()
    edited = edit(frame, prompt, reference)
    with Image.open(frame) as original:
        size = original.size
    Image.open(BytesIO(edited)).convert("RGB").resize(
        size, Image.Resampling.LANCZOS
    ).save(target, quality=95)
    return {
        "score": round(alignment_score(frame, target), 3),
        "seconds": round(time.monotonic() - start, 1),
    }


def _keep_aligned(
    run_dir: Path, status: dict[str, Any], min_alignment: float, min_frames: int
) -> tuple[list[str], list[str]]:
    """Remove the frames whose view moved from ``after/``: their images go to
    ``after/rejected/`` and COLMAP's ``image_deleter`` writes the model without
    them (from the run's own model, so this can be redone with another threshold)."""
    after = after_dir(run_dir)
    frames = status["frames"]
    kept = sorted(
        n
        for n, f in frames.items()
        if f["score"] >= min_alignment and f.get("colour", 0.0) <= MAX_COLOUR_DRIFT
    )
    dropped = sorted(n for n in frames if n not in set(kept))
    if len(kept) < min_frames:
        raise RenovationError(
            f"Only {len(kept)} of {len(frames)} renovated frames kept their view; "
            f"at least {min_frames} are needed to train."
            + (
                " The model moved the camera too often: try a simpler description "
                "or another preview view."
                if dropped
                else ""
            )
        )
    images, rejected = after / IMAGES, after / REJECTED_DIR
    rejected.mkdir(exist_ok=True)
    for name in dropped:
        if (images / name).is_file():
            (images / name).replace(rejected / name)
    for name in kept:  # kept again after a change of threshold
        if (rejected / name).is_file():
            (rejected / name).replace(images / name)

    sparse = after / SPARSE
    shutil.rmtree(sparse, ignore_errors=True)
    if not dropped:
        shutil.copytree(Path(run_dir) / SPARSE, sparse)
        return kept, dropped
    sparse.mkdir(parents=True)
    names_file = after / "rejected_frames.txt"
    names_file.write_text("\n".join(dropped) + "\n", encoding="utf-8")
    result = subprocess.run(
        [
            find_tool("colmap"),
            "image_deleter",
            "--input_path",
            str(Path(run_dir) / SPARSE),
            "--output_path",
            str(sparse),
            "--image_names_path",
            str(names_file),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RenovationError(f"COLMAP image_deleter failed: {result.stderr[-500:]}")
    return kept, dropped


def renovate_frames(
    run_dir: Path,
    edit: EditFn,
    workers: int = WORKERS,
    min_alignment: float = MIN_ALIGNMENT,
    min_frames: int = 20,
) -> dict[str, Any]:
    """Renovate every training frame into ``after/`` with the preview as reference.

    Resumable: frames already renovated (in ``renovation.json``) are skipped.
    Progress is saved after each frame, so the UI can show it.
    """
    status = read_status(run_dir)
    after = after_dir(run_dir)
    reference = after / PREVIEW_FILE
    if not status or not reference.is_file():
        raise RenovationError(
            "Make a preview first: it is the reference for every frame."
        )
    _copy_inputs(run_dir, after)
    frames = status.setdefault("frames", {})
    todo = [p for p in training_frames(run_dir) if p.name not in frames]
    status.update(state="renovating", total=len(frames) + len(todo), error=None)
    _save_status(run_dir, status)

    renovation = status.get("renovation") or describe(None, status["text"])
    prompt = FRAME_PROMPT.format(renovation=renovation)
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _renovate_one, p, after / IMAGES / p.name, prompt, reference, edit
            ): p
            for p in todo
        }
        for future in as_completed(futures):
            try:
                frames[futures[future].name] = future.result()
            except Exception as exc:  # not recorded: a resume tries it again
                errors.append(f"{futures[future].name}: {exc}")
            _save_status(run_dir, status)
    if errors:
        status.update(
            state="failed",
            error=f"{len(errors)} frame(s) failed, resume to retry them. First: {errors[0]}",
        )
        _save_status(run_dir, status)
        raise RenovationError(status["error"])

    # Colour check: needs every frame, so it runs once they are all renovated.
    images, rejected = after / IMAGES, after / REJECTED_DIR
    originals = {p.name: p for p in training_frames(run_dir)}
    pairs = {
        name: (
            originals[name],
            images / name if (images / name).is_file() else rejected / name,
        )
        for name in frames
        if name in originals
    }
    for name, drift in colour_drift(pairs).items():
        frames[name]["colour"] = drift

    try:
        kept, dropped = _keep_aligned(run_dir, status, min_alignment, min_frames)
    except PipelineError as exc:
        status.update(state="failed", error=str(exc))
        _save_status(run_dir, status)
        raise
    status.update(
        state="renovated",
        kept=len(kept),
        rejected=dropped,
        min_alignment=min_alignment,
        max_colour_drift=MAX_COLOUR_DRIFT,
        finished_at=_now(),
    )
    _save_status(run_dir, status)
    return status


# ---- 3. fog cleanup of the trained renovated scene --------------------------------------


def clean_fog(run_dir: Path) -> dict[str, Any]:
    """Remove the "fog" of the renovated splat (``after/scene.ply``): almost
    transparent splats and splats alone in their cell of a 100x100x100 grid over
    the room. The trained file is kept as ``after/scene_raw.ply`` (cleaning again
    starts from it). Recorded in ``renovation.json`` as ``fog``."""
    after = after_dir(run_dir)
    scene, raw = after / "scene.ply", after / RAW_SCENE
    if not raw.is_file():
        shutil.copy2(scene, raw)
    header, fields, count, offset = _ply_layout(raw)
    data = np.fromfile(raw, dtype=np.dtype(fields), count=count, offset=offset)
    opacity = 1 / (1 + np.exp(-data["opacity"].astype(np.float64)))
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    low, high = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
    cell = max(float(np.linalg.norm(high - low)) / FOG_CELLS, 1e-9)
    _, inverse, counts = np.unique(
        np.floor((xyz - low) / cell).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    alone = counts[inverse.ravel()] <= 1
    keep = (opacity >= FOG_MIN_OPACITY) & ~alone
    partial = scene.with_name(scene.name + ".part")
    with open(partial, "wb") as out:
        out.write(
            re.sub(
                rb"element vertex \d+",
                b"element vertex %d" % keep.sum(),
                header,
                count=1,
            )
        )
        data[keep].tofile(out)
    partial.replace(scene)
    fog = {
        "before": count,
        "after": int(keep.sum()),
        "transparent": int((opacity < FOG_MIN_OPACITY).sum()),
        "alone": int(alone.sum()),
    }
    status = read_status(run_dir) or {}
    status["fog"] = fog
    _save_status(run_dir, status)
    return fog


def _ply_layout(path: Path) -> tuple[bytes, list[tuple[str, str]], int, int]:
    """Header bytes, vertex fields, vertex count and data offset of a binary
    little-endian splat PLY with one vertex element of plain properties."""
    from colibrimo_pipeline.utils.ply import _PLY_TYPES

    with open(path, "rb") as f:
        header = f.readline()
        if header.strip() != b"ply":
            raise RenovationError(f"{path} is not a PLY file.")
        fields, count = [], 0
        while line := f.readline():
            header += line
            parts = line.decode("ascii", errors="replace").split()
            if parts and parts[0] == "format" and parts[1] != "binary_little_endian":
                raise RenovationError(f"{path}: only binary_little_endian PLY.")
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts and parts[0] == "element":
                raise RenovationError(f"{path}: only one vertex element is supported.")
            elif parts and parts[0] == "property":
                fields.append((parts[2], _PLY_TYPES[parts[1]]))
            elif parts == ["end_header"]:
                return header, fields, count, f.tell()
    raise RenovationError(f"{path}: no end_header.")

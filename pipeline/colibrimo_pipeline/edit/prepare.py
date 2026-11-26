"""``cpipe edit prepare``: the room's frame (Phase A) and its check images.

Skipped when ``edits/scene_frame.json`` was made from the same scene.ply,
cameras.json and settings (``--force`` redoes it).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from colibrimo_pipeline.edit.cameras import Camera, load_cameras, pick_cameras
from colibrimo_pipeline.edit.config import EditConfig
from colibrimo_pipeline.edit.frame import (
    CEILING,
    FLOOR,
    WALL0,
    fit_frame,
    plane_membership,
)
from colibrimo_pipeline.edit.render import render, side_by_side, to_image
from colibrimo_pipeline.edit.store import (
    edits_dir,
    fingerprint,
    read_json,
    record,
    require_run,
    write_json,
)
from colibrimo_pipeline.utils.splat import Splat

log = logging.getLogger(__name__)

WALL_COLOURS = np.array(
    [[0.95, 0.6, 0.1], [0.9, 0.2, 0.6], [0.2, 0.7, 0.95], [0.6, 0.4, 0.95],
     [0.95, 0.9, 0.2], [0.3, 0.9, 0.9], [0.95, 0.4, 0.4], [0.6, 0.9, 0.3]]
)  # fmt: skip
FLOOR_COLOUR = np.array([0.2, 0.85, 0.3])
CEILING_COLOUR = np.array([0.3, 0.4, 1.0])


def prepare(
    run_dir: Path, config: EditConfig, force: bool = False, views: int = 4
) -> dict:
    """Fit the frame (or reuse it), write ``edits/scene_frame.json`` and check images."""
    run_dir = Path(run_dir)
    require_run(run_dir)
    settings = config.model_dump(mode="json", include={"frame", "scale"})
    key = fingerprint(run_dir, settings)
    path = edits_dir(run_dir) / "scene_frame.json"
    existing = read_json(path)
    if existing and existing.get("fingerprint") == key and not force:
        log.info("scene_frame.json is up to date (use --force to redo it).")
        return existing

    start = time.monotonic()
    splat = Splat.read(run_dir / "scene.ply")
    cameras = load_cameras(run_dir)
    frame = fit_frame(splat, cameras, config.frame, config.scale)
    frame["fingerprint"] = key
    frame["settings"] = settings
    frame["duration_s"] = round(time.monotonic() - start, 1)
    frame["checks"] = [
        p.relative_to(run_dir).as_posix()
        for p in write_checks(run_dir, splat, cameras, frame, views)
    ]
    write_json(path, frame)
    record(
        run_dir,
        "prepare",
        {
            "scene_frame": path.relative_to(run_dir).as_posix(),
            "metres_per_unit": frame["scale"]["metres_per_unit"],
            "scale_confidence": frame["scale"]["confidence"],
            "walls": len(frame["walls"]),
            "ceiling": frame["ceiling"] is not None,
            "warnings": frame["scale"]["warnings"],
        },
    )
    return frame


def write_checks(
    run_dir: Path,
    splat: Splat,
    cameras: list[Camera],
    frame: dict[str, Any],
    views: int,
) -> list[Path]:
    """Floor plan + for a few filmed frames: photo | preview render | fitted planes."""
    out = edits_dir(run_dir) / "checks" / "prepare"
    paths = [floor_plan(splat, cameras, frame, out / "floor_plan.png")]
    membership = plane_membership(splat.xyz, frame)
    tinted = np.clip(splat.rgb, 0, 1) * 0.35
    tinted[membership == FLOOR] = FLOOR_COLOUR
    tinted[membership == CEILING] = CEILING_COLOUR
    walls = membership >= WALL0
    tinted[walls] = WALL_COLOURS[(membership[walls] - WALL0) % len(WALL_COLOURS)]
    for cam in pick_cameras(cameras, views):
        panels = []
        photo = run_dir / "colmap" / "images" / cam.name
        if photo.is_file():
            panels.append(("filmed frame", Image.open(photo).convert("RGB")))
        panels.append(("splat (CPU preview)", to_image(render(splat, cam))))
        panels.append(
            ("floor / walls / ceiling", to_image(render(splat, cam, colors=tinted)))
        )
        paths.append(side_by_side(panels, out / f"{Path(cam.name).stem}.jpg"))
    return paths


def floor_plan(splat: Splat, cameras: list[Camera], frame: dict, path: Path) -> Path:
    """Top view in the floor frame: Gaussians by height, walls, cameras, 1 m bar."""
    m = np.array(frame["to_floor_frame"])
    rng = np.random.default_rng(0)
    xyz = splat.xyz
    pick = rng.choice(len(xyz), min(len(xyz), 300_000), replace=False)
    pick = pick[splat.opacity[pick] > 0.5]
    p = xyz[pick] @ m[:3, :3].T + m[:3, 3]
    cams = np.array([c.position for c in cameras]) @ m[:3, :3].T + m[:3, 3]
    top = frame["scale"].get("ceiling_height_units") or float(
        np.percentile(p[:, 1], 98)
    )
    keep = (p[:, 1] > -0.05 * top) & (p[:, 1] < 1.05 * top)
    p = p[keep]
    lo = np.minimum(np.percentile(p[:, [0, 2]], 1, axis=0), cams[:, [0, 2]].min(0))
    hi = np.maximum(np.percentile(p[:, [0, 2]], 99, axis=0), cams[:, [0, 2]].max(0))
    size = 900
    span = float((hi - lo).max()) * 1.1
    centre = (hi + lo) / 2

    def px(xz: np.ndarray) -> np.ndarray:
        return (xz - centre) / span * size + size / 2

    img = np.full((size, size, 3), 25, np.uint8)
    q = px(p[:, [0, 2]]).astype(int)
    ok = (q >= 0).all(1) & (q < size).all(1)
    order = np.argsort(p[ok, 1])  # higher Gaussians drawn last
    t = np.clip(p[ok, 1][order] / max(top, 1e-9), 0, 1)
    colour = np.stack([t, 0.3 + 0.4 * (1 - np.abs(t - 0.5) * 2), 1 - t], 1) * 255
    img[q[ok][order, 1], q[ok][order, 0]] = colour.astype(np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    font = ImageFont.load_default(size=16)
    for i, wall in enumerate(frame["walls"]):
        ends = np.array([wall["from_point"], wall["to_point"]]) @ m[:3, :3].T + m[:3, 3]
        a, b = px(ends[:, [0, 2]])
        colour = tuple(int(v * 255) for v in WALL_COLOURS[i % len(WALL_COLOURS)])
        draw.line([tuple(a), tuple(b)], fill=colour, width=4)
        draw.text(tuple((a + b) / 2 + 6), f"wall {i}", fill=colour, font=font)
    videos = sorted({c.video for c in cameras})
    for cam, pos in zip(cameras, px(cams[:, [0, 2]]), strict=True):
        shade = 255 - 80 * videos.index(cam.video)
        draw.ellipse(
            [pos[0] - 2, pos[1] - 2, pos[0] + 2, pos[1] + 2], fill=(shade, shade, shade)
        )
    scale = frame["scale"]
    if scale["metres_per_unit"]:
        bar = 1.0 / scale["metres_per_unit"] / span * size
        draw.line(
            [(20, size - 30), (20 + bar, size - 30)], fill=(255, 255, 255), width=4
        )
        draw.text((20, size - 55), "1 m", fill=(255, 255, 255), font=font)
    lines = [
        f"walls: {len(frame['walls'])}   ceiling: {'yes' if frame['ceiling'] else 'no'}",
        f"scale: {scale['metres_per_unit']} m/unit ({scale['confidence']})",
    ]
    if scale.get("ceiling_height_m"):
        lines.append(f"ceiling height: {scale['ceiling_height_m']} m")
    draw.text((12, 10), "\n".join(lines), fill=(255, 255, 255), font=font)
    draw.text(
        (12, size - 80 if not scale["metres_per_unit"] else size - 100),
        "colour = height (blue floor, red top); grey dots = cameras",
        fill=(200, 200, 200),
        font=font,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(path)
    return path

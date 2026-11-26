"""The edits of Phase C (D-030), each writing ``edits/<name>/``:

    scene.ply     the edited room (the run's own scene.ply is never written)
    labels.npy    the labels of the edited room's Gaussians (for chained edits)
    edit.json     what was asked, what changed, warnings
    before_after/ previews from the filmed poses that see the change best

``--from <edit>`` starts from an earlier edit instead of the run's scene.ply.
An edit refuses (EditError, nothing written) rather than produce garbage: too
few or too uncertain Gaussians for the target.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from colibrimo_pipeline.edit.cameras import Camera, load_cameras
from colibrimo_pipeline.edit.render import render, side_by_side, to_image
from colibrimo_pipeline.edit.store import (
    EditError,
    edits_dir,
    read_json,
    record,
    require_run,
    write_json,
)
from colibrimo_pipeline.utils.splat import Splat

MIN_GAUSSIANS = 200
MIN_CONFIDENCE = 0.55


# ---- shared --------------------------------------------------------------------------


def load_base(run_dir: Path, source: str | None) -> tuple[Splat, np.ndarray, dict]:
    """The splat to edit, its labels and objects.json: the run's, or an earlier edit's."""
    run_dir = Path(run_dir)
    require_run(run_dir)
    objects = read_json(edits_dir(run_dir) / "objects.json")
    if objects is None:
        raise EditError("No labels yet: run `cpipe edit label` first.")
    folder = edits_dir(run_dir) / source if source else None
    if folder is not None and not (folder / "scene.ply").is_file():
        raise EditError(f"No edit called '{source}' in {edits_dir(run_dir)}.")
    splat = Splat.read(folder / "scene.ply" if folder else run_dir / "scene.ply")
    labels = np.load((folder or edits_dir(run_dir)) / "labels.npy")
    if len(labels) != len(splat):
        raise EditError(
            "The labels do not match the splat (re-run `cpipe edit label`)."
        )
    return splat, labels, objects


def select(
    labels: np.ndarray, objects: dict, target: str, instance: int | None
) -> tuple[np.ndarray, dict | None]:
    """Gaussians of a class, or of one object of it (``instance``: 1 = largest)."""
    classes = objects["classes"]
    if target not in classes:
        raise EditError(f"Unknown target '{target}'. Classes: {', '.join(classes)}.")
    if instance is None:
        return labels["cls"] == classes.index(target), None
    matches = [
        o
        for o in objects["objects"]
        if o["class"] == target and o["instance"] == instance
    ]
    if not matches:
        have = sum(o["class"] == target for o in objects["objects"])
        raise EditError(
            f"No {target} number {instance} ({have} found; see objects.json)."
        )
    return labels["object"] == matches[0]["id"], matches[0]


def check_target(labels: np.ndarray, chosen: np.ndarray, what: str) -> float:
    count = int(chosen.sum())
    confidence = (
        float(labels["confidence"][chosen].astype(float).mean()) if count else 0.0
    )
    if count < MIN_GAUSSIANS:
        raise EditError(f"Refused: only {count} Gaussians are labelled {what}.")
    if confidence < MIN_CONFIDENCE:
        raise EditError(
            f"Refused: the {what} label is too uncertain (mean confidence "
            f"{confidence:.2f} < {MIN_CONFIDENCE})."
        )
    return confidence


def edit_name(name: str | None, default: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", name or default).strip("-")
    if not name:
        raise EditError("Empty edit name.")
    return name


def best_views(cameras: list[Camera], xyz: np.ndarray, count: int) -> list[Camera]:
    """The filmed poses that see the most of these points (in front, in frame)."""
    sample = xyz[:: max(1, len(xyz) // 5000)]
    scores = []
    for cam in cameras:
        uv, z = cam.project(sample)
        inside = (
            (z > 0)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < cam.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < cam.height)
        )
        scores.append(inside.sum())
    order = np.argsort(scores)[::-1]
    picked: list[Camera] = []
    for i in order:  # spread them out: skip poses next to one already picked
        if all(abs(i - cameras.index(p)) > 5 for p in picked):
            picked.append(cameras[i])
        if len(picked) == count:
            break
    return picked


def save_edit(
    run_dir: Path,
    name: str,
    before: Splat,
    after: Splat,
    labels: np.ndarray,
    changed_xyz: np.ndarray,
    info: dict[str, Any],
    views: int = 3,
) -> dict[str, Any]:
    folder = edits_dir(run_dir) / name
    after.write(folder / "scene.ply")
    np.save(folder / "labels.npy", labels)
    cameras = load_cameras(run_dir)
    previews = []
    for cam in best_views(cameras, changed_xyz, views):
        panels = [
            ("before", to_image(render(before, cam))),
            ("after", to_image(render(after, cam))),
        ]
        previews.append(
            side_by_side(panels, folder / "before_after" / f"{Path(cam.name).stem}.jpg")
        )
    info = {
        **info,
        "name": name,
        "scene": (folder / "scene.ply").relative_to(run_dir).as_posix(),
        "num_gaussians": len(after),
        "previews": [p.relative_to(run_dir).as_posix() for p in previews],
    }
    write_json(folder / "edit.json", info)
    record(
        run_dir, f"edit:{name}", {"op": info["op"], "edit": f"edits/{name}/edit.json"}
    )
    return info


# ---- colour (sRGB <-> CIELAB, D65) ---------------------------------------------------

_M = np.array(
    [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
     [0.0193339, 0.1191920, 0.9503041]]
)  # fmt: skip
_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (lin @ _M.T) / _WHITE
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1
    )


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
    t = np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    lin = np.clip(t @ np.linalg.inv(_M).T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def parse_colour(text: str) -> np.ndarray:
    m = re.fullmatch(r"#?([0-9A-Fa-f]{6})", text.strip())
    if not m:
        raise EditError(f"Colour '{text}': use #RRGGBB, e.g. #9CAF88.")
    return np.array([int(m.group(1)[i : i + 2], 16) / 255 for i in (0, 2, 4)])


# ---- recolor -------------------------------------------------------------------------

# How far in front of a surface its hazy paint layer reaches (metres).
SURFACE_DEPTH_M = {"wall": 0.5, "floor": 0.1, "ceiling": 0.3}


def surface_layer(xyz: np.ndarray, frame: dict, target: str) -> np.ndarray:
    """For each point, the index of the wall (or 0 for floor/ceiling) whose paint
    layer it is in, else -1: up to SURFACE_DEPTH_M in front of the plane (room
    side), a few cm behind it, and for walls within their length."""
    from colibrimo_pipeline.edit.labels import floor_frame  # noqa: PLC0415

    _, _, metres = floor_frame(frame)
    # Behind too: a wall's plane is fitted through what sticks out of it most
    # (posters), and myRoom2's largest paint Gaussians sit 13 cm behind it.
    depth, behind = metres(SURFACE_DEPTH_M[target]), metres(
        0.3 if target == "wall" else 0.05
    )
    result = np.full(len(xyz), -1, np.int16)
    if target == "floor":
        f = frame["floor"]
        d = xyz @ np.array(f["normal"]) - f["offset"]
        result[(d > -behind) & (d < depth)] = 0
    elif target == "ceiling" and frame.get("ceiling"):
        c = frame["ceiling"]
        d = c["offset"] - xyz @ np.array(c["normal"])
        result[(d > -behind) & (d < depth)] = 0
    elif target == "wall":
        up = np.array(frame["up"])
        height = xyz @ up - frame["floor"]["offset"]
        best = np.full(len(xyz), np.inf)
        for i, wall in enumerate(frame["walls"]):
            a, b = np.array(wall["from_point"]), np.array(wall["to_point"])
            direction = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            along = (xyz - a) @ direction
            d = xyz @ np.array(wall["normal"]) - wall["offset"]
            inside = (
                (d > -behind)
                & (d < depth)
                & (along > 0)
                & (along < np.linalg.norm(b - a))
            )
            inside &= (height > metres(0.05)) & (
                d < best
            )  # nearest wall wins in corners
            result[inside] = i
            best[inside] = d[inside]
    return result


def recolor(
    run_dir: Path,
    target: str,
    colour: str,
    instance: int | None = None,
    name: str | None = None,
    source: str | None = None,
    sh_keep: float = 0.2,
    max_delta_e: float = 20.0,
) -> dict[str, Any]:
    """Paint a labelled surface or object a plain colour, keeping its shading.

    Only Gaussians within ``max_delta_e`` (CIE76) of the target's median colour
    change. Each Gaussian keeps its lightness relative to the target's mean lightness
    (baked-in light and shadow stay); hue and saturation (a, b) come from the new
    colour. The view-dependent colour (f_rest) is scaled by ``sh_keep`` so the old
    colour does not show at grazing angles.
    """
    start = time.monotonic()
    rgb_new = parse_colour(colour)
    before, labels, objects = load_base(run_dir, source)
    chosen, obj = select(labels, objects, target, instance)
    what = f"{target} {instance}" if instance else target
    confidence = check_target(labels, chosen, what)

    # Walls, floor, ceiling: plain paint in a splat is a hazy layer of
    # semi-transparent Gaussians up to ~0.5 m in front of the surface, mostly
    # unlabelled; take everything in that layer that is not labelled furniture.
    group = np.zeros(len(before), np.int16)  # one main colour per group (plane)
    frame = read_json(edits_dir(run_dir) / "scene_frame.json")
    if frame and instance is None and target in SURFACE_DEPTH_M:
        layer = surface_layer(before.xyz, frame, target)
        furniture = (labels["cls"] >= 0) & ~np.isin(
            labels["cls"],
            [
                objects["classes"].index(c)
                for c in SURFACE_DEPTH_M
                if c in objects["classes"]
            ],
        )
        chosen = chosen | ((layer >= 0) & ~furniture)
        group = np.where(layer >= 0, layer, -1).astype(np.int16)
    # Only the paint: things on the surface that the detector merged into it (a
    # fire extinguisher, a tiled splashback) are far from its main colour, the
    # colour covering the most area (opacity x size) on that wall.
    index = np.nonzero(chosen)[0]
    lab = rgb_to_lab(before.rgb[index])
    scales = np.sort(before.scales[index], 1)
    area = before.opacity[index] * scales[:, 1] * scales[:, 2]
    paint = np.zeros(len(index), bool)
    for g in np.unique(group[index]):
        sel = group[index] == g
        main = [weighted_median(lab[sel, k], area[sel]) for k in range(3)]
        paint[sel] = np.linalg.norm(lab[sel] - main, axis=1) < max_delta_e
    chosen = np.zeros(len(before), bool)
    chosen[index[paint]] = True

    after = Splat(before.data.copy(), before.header)
    sub = after.subset(chosen)
    lab = lab[paint]
    target_lab = rgb_to_lab(rgb_new[None])[0]
    lab[:, 0] = np.clip(lab[:, 0] * target_lab[0] / max(lab[:, 0].mean(), 1e-6), 0, 100)
    lab[:, 1:] = target_lab[1:]
    sub.rgb = lab_to_rgb(lab)
    sub.sh_rest = sub.sh_rest * sh_keep
    after.data[chosen] = sub.data

    hex_code = "".join(f"{round(v * 255):02X}" for v in rgb_new)
    return save_edit(
        Path(run_dir),
        edit_name(name, f"recolor-{target}{instance or ''}-{hex_code}"),
        before,
        after,
        labels,
        before.xyz[chosen],
        {
            "op": "recolor",
            "target": target,
            "instance": instance,
            "object": obj,
            "colour": f"#{hex_code}",
            "from": source,
            "gaussians_changed": int(chosen.sum()),
            "gaussians_kept_off_colour": int((~paint).sum()),
            "mean_confidence": round(confidence, 3),
            "sh_rest_kept": sh_keep,
            "max_delta_e": max_delta_e,
            "duration_s": round(time.monotonic() - start, 1),
            "warnings": [],
        },
    )

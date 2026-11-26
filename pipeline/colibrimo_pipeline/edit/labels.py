"""``cpipe edit label``: a class for every Gaussian, and the room's objects (Phase B, D-029).

1. Segment a subset of the filmed frames (edit/segment.py, cached).
2. Project every Gaussian centre into each of those frames (cameras.json, with
   SIMPLE_RADIAL distortion). A coarse depth buffer of the opaque Gaussians hides
   the ones behind them, so only visible Gaussians vote for the class under them.
3. Majority vote per Gaussian; the floor / ceiling / wall planes of
   scene_frame.json add votes. Too few views or too little agreement: unknown.
4. Object classes are split into instances (Gaussians closer than a few cm, in
   metres), each with a box whose vertical axis is "up": size, yaw, floor contact.

Outputs ``edits/labels.npy`` (per Gaussian: class, confidence, views, object id)
and ``edits/objects.json``, plus check images in ``edits/checks/label/``.
"""

from __future__ import annotations

import colorsys
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from colibrimo_pipeline.edit.cameras import Camera, load_cameras, pick_cameras
from colibrimo_pipeline.edit.config import EditConfig, LabelConfig
from colibrimo_pipeline.edit.frame import CEILING, FLOOR, WALL0, plane_membership
from colibrimo_pipeline.edit.prepare import prepare
from colibrimo_pipeline.edit.render import render, side_by_side, to_image
from colibrimo_pipeline.edit.segment import (
    DETECTOR,
    NONE,
    SEGMENTER,
    Segmenter,
    cached_map,
    load_frame,
    save_map,
)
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

UNKNOWN = -1
SURFACES = ("wall", "floor", "ceiling")
LABEL_DTYPE = np.dtype(
    [("cls", "<i2"), ("confidence", "<f2"), ("views", "<u2"), ("object", "<i4")]
)


def palette(count: int) -> np.ndarray:
    """A distinct colour per class (golden-ratio hues), 0-1."""
    hues = (np.arange(count) * 0.618034) % 1
    return np.array([colorsys.hsv_to_rgb(h, 0.75, 0.95) for h in hues])


# ---- voting --------------------------------------------------------------------------


def vote(
    splat: Splat,
    views: list[tuple[Camera, np.ndarray]],
    classes: list[str],
    frame: dict[str, Any],
    config: LabelConfig,
) -> np.ndarray:
    """Per-Gaussian class (UNKNOWN = -1), confidence and number of views."""
    xyz, alpha = splat.xyz, splat.opacity
    eligible = np.nonzero(alpha >= config.min_opacity)[0]
    pts, solid = xyz[eligible], alpha[eligible] > 0.5
    n = len(classes)
    votes = np.zeros((len(eligible), n), np.uint16)
    seen = np.zeros(len(eligible), np.uint16)

    for camera, classmap in views:
        h, w = classmap.shape
        cam = camera.scaled(w / camera.width)
        uv, z = cam.project(pts)
        u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        cw = -(-w // config.depth_cell)
        cell = (v // config.depth_cell) * cw + u // config.depth_cell
        zbuf = np.full(cw * (-(-h // config.depth_cell)), np.inf)
        front = inside & solid
        np.minimum.at(zbuf, cell[front], z[front])
        visible = inside & (
            z <= zbuf[np.where(inside, cell, 0)] * (1 + config.depth_tolerance)
        )
        idx = np.nonzero(visible)[0]
        seen[idx] += 1
        cls = classmap[v[idx], u[idx]]
        hit = cls != NONE
        np.add.at(votes, (idx[hit], cls[hit].astype(np.int64)), 1)

    # The planes of scene_frame.json are evidence too (the "ceiling" prompt is
    # weak, and plain walls are often missed by the detector).
    member = plane_membership(pts, frame)
    for name, on in (("floor", member == FLOOR), ("ceiling", member == CEILING)):
        if name in classes:
            votes[on, classes.index(name)] += config.plane_votes
            seen[on] += config.plane_votes
    if "wall" in classes:
        openings = sum(
            votes[:, classes.index(c)].astype(np.int32)
            for c in ("door", "window")
            if c in classes
        )
        on = (member >= WALL0) & (openings < 0.2 * np.maximum(seen, 1))
        votes[on, classes.index("wall")] += config.plane_votes
        seen[on] += config.plane_votes

    best = votes.argmax(1)
    top = votes[np.arange(len(best)), best].astype(np.float64)
    # Agreement among the views that named something: plain paint often gets no
    # mask at all, and that is no vote against "wall".
    confidence = top / np.maximum(votes.sum(1), 1)
    known = (top >= config.min_votes) & (confidence >= config.min_agreement)
    result = np.zeros(len(splat), LABEL_DTYPE)
    result["cls"] = UNKNOWN
    result["object"] = -1
    result["cls"][eligible[known]] = best[known]
    result["confidence"][eligible] = confidence
    result["views"][eligible] = seen
    return result


def floor_frame(frame: dict[str, Any]):
    """(transform to the floor frame, its unit, metres -> that unit).

    Metric when scene_frame.json has a scale; otherwise scene units, with
    distances in metres taken as fractions of the room (room_size_units ~ 5 m).
    """
    metric = frame.get("to_metric_floor_frame")
    if metric:
        return np.array(metric), "m", lambda d: d
    room = frame["room_size_units"]
    return np.array(frame["to_floor_frame"]), "units", lambda d: d / 5 * room


def spread_labels(
    xyz: np.ndarray, labels: np.ndarray, frame: dict[str, Any], config: LabelConfig
) -> None:
    """Unknown Gaussians take the class of the nearest known one within
    ``spread_distance_m`` (most of a splat is too transparent to vote, but an edit
    must still move or delete it). Their confidence is that neighbour's."""
    from scipy.spatial import cKDTree  # optional extra "edit"

    m, _, metres = floor_frame(frame)
    p = xyz @ m[:3, :3].T + m[:3, 3]
    known = np.nonzero(labels["cls"] >= 0)[0]
    unknown = np.nonzero(labels["cls"] < 0)[0]
    if not len(known) or not len(unknown) or config.spread_distance_m <= 0:
        return
    dist, near = cKDTree(p[known]).query(
        p[unknown], distance_upper_bound=metres(config.spread_distance_m)
    )
    hit = np.isfinite(dist)
    source = known[near[hit]]
    labels["cls"][unknown[hit]] = labels["cls"][source]
    labels["confidence"][unknown[hit]] = labels["confidence"][source]


# ---- objects -------------------------------------------------------------------------


def find_objects(
    xyz: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    frame: dict[str, Any],
    config: LabelConfig,
) -> list[dict[str, Any]]:
    """Instances of the object classes, with boxes in the metric floor frame.

    Sets ``labels["object"]`` to each Gaussian's object id. Without a metric scale
    (scene_frame.json has none), sizes are in scene units and say so.
    """
    from scipy.sparse import coo_matrix  # optional extra "edit"
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    m, unit, metres = floor_frame(frame)
    eps, contact = metres(config.cluster_distance_m), metres(config.floor_contact_m)
    inverse = np.linalg.inv(m)
    objects: list[dict[str, Any]] = []
    for ci, name in enumerate(classes):
        if name in SURFACES:
            continue
        index = np.nonzero(labels["cls"] == ci)[0]
        if len(index) < config.min_object_gaussians:
            continue
        p = xyz[index] @ m[:3, :3].T + m[:3, 3]
        pairs = cKDTree(p).query_pairs(eps, output_type="ndarray")
        graph = coo_matrix(
            (np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])),
            shape=(len(p), len(p)),
        )
        _, component = connected_components(graph, directed=False)
        sizes = np.bincount(component)
        for rank, comp in enumerate(
            [c for c in np.argsort(-sizes) if sizes[c] >= config.min_object_gaussians]
        ):
            members = index[component == comp]
            q = p[component == comp]
            xz = q[:, [0, 2]] - q[:, [0, 2]].mean(0)
            _, _, vt = np.linalg.svd(xz, full_matrices=False)
            yaw = float(np.arctan2(vt[0, 1], vt[0, 0]))
            rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            local = xz @ rot.T
            lo, hi = np.percentile(local, 2, 0), np.percentile(local, 98, 0)
            bottom, top = np.percentile(q[:, 1], 2), np.percentile(q[:, 1], 98)
            centre_xz = q[:, [0, 2]].mean(0) + ((lo + hi) / 2) @ rot
            centre = np.array([centre_xz[0], (bottom + top) / 2, centre_xz[1]])
            obj_id = len(objects)
            labels["object"][members] = obj_id
            objects.append(
                {
                    "id": obj_id,
                    "class": name,
                    "instance": rank + 1,
                    "num_gaussians": int(len(members)),
                    "confidence": round(float(labels["confidence"][members].mean()), 3),
                    "size": np.round(
                        [hi[0] - lo[0], hi[1] - lo[1], top - bottom], 3
                    ).tolist(),
                    "size_axes": "length along yaw, depth, height",
                    "yaw_deg": round(float(np.degrees(yaw)), 1),
                    "bottom": round(float(bottom), 3),
                    "top": round(float(top), 3),
                    "touches_floor": bool(bottom < contact),
                    "centre_floor_frame": np.round(centre, 4).tolist(),
                    "centre_scene": np.round(
                        centre @ inverse[:3, :3].T + inverse[:3, 3], 5
                    ).tolist(),
                    "unit": unit,
                }
            )
    return objects


# ---- the command ---------------------------------------------------------------------


def label(
    run_dir: Path,
    config: EditConfig,
    force: bool = False,
    views: int = 4,
    segmenter: Callable[[Image.Image], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Segment, vote, find objects; write labels.npy, objects.json and checks.

    ``segmenter`` replaces the GPU models (tests). Skipped when up to date.
    """
    run_dir = Path(run_dir)
    require_run(run_dir)
    frame = prepare(run_dir, config, views=views)  # reused if up to date
    cfg = config.label
    classes = cfg.classes
    settings = config.model_dump(mode="json")
    key = fingerprint(run_dir, settings)
    out = edits_dir(run_dir)
    summary_path = out / "objects.json"
    existing = read_json(summary_path)
    if (
        existing
        and existing.get("fingerprint") == key
        and not force
        and segmenter is None
    ):
        log.info("labels are up to date (use --force to redo them).")
        return existing

    start = time.monotonic()
    model_key = "|".join([DETECTOR, SEGMENTER, str(cfg.image_scale), str(cfg.box_threshold),
                          str(cfg.text_threshold), ";".join(classes)])  # fmt: skip
    cameras = load_cameras(run_dir)
    chosen = pick_cameras(cameras, cfg.frames)
    maps: list[tuple[Camera, np.ndarray]] = []
    computed = 0
    for i, cam in enumerate(chosen):
        cache = out / "masks" / f"{Path(cam.name).stem}.npz"
        classmap = None if segmenter else cached_map(cache, model_key)
        if classmap is None:
            if segmenter is None:
                segmenter = Segmenter(classes, cfg.box_threshold, cfg.text_threshold)
            image = load_frame(
                run_dir / "colmap" / "images" / cam.name, cfg.image_scale
            )
            classmap = segmenter(image)
            save_map(cache, model_key, classmap)
            computed += 1
        maps.append((cam, classmap))
        if (i + 1) % 10 == 0:
            log.info("segmented %d / %d frames", i + 1, len(chosen))

    splat = Splat.read(run_dir / "scene.ply")
    labels = vote(splat, maps, classes, frame, cfg)
    spread_labels(splat.xyz, labels, frame, cfg)
    objects = find_objects(splat.xyz, labels, classes, frame, cfg)
    np.save(out / "labels.npy", labels)

    counts = np.bincount(labels["cls"][labels["cls"] >= 0], minlength=len(classes))
    summary = {
        "schema_version": 1,
        "classes": classes,
        "labels_file": "edits/labels.npy",
        "labels_dtype": "cls int16 (-1 unknown, else index in classes), confidence "
        "float16, views uint16, object int32 (-1 none, else index in objects)",
        "gaussians_per_class": {
            c: int(k) for c, k in zip(classes, counts, strict=True)
        },
        "unknown": int((labels["cls"] == UNKNOWN).sum()),
        "objects": objects,
        "frames_segmented": len(chosen),
        "frames_computed_now": computed,
        "models": [DETECTOR, SEGMENTER],
        "fingerprint": key,
        "duration_s": round(time.monotonic() - start, 1),
    }
    summary["checks"] = [
        p.relative_to(run_dir).as_posix()
        for p in write_checks(run_dir, splat, labels, classes, maps, cameras, views)
    ]
    write_json(summary_path, summary)
    record(
        run_dir,
        "label",
        {
            "objects": "edits/objects.json",
            "num_objects": len(objects),
            "unknown_fraction": round(summary["unknown"] / max(len(splat), 1), 3),
        },
    )
    return summary


def write_checks(
    run_dir: Path,
    splat: Splat,
    labels: np.ndarray,
    classes: list[str],
    maps: list[tuple[Camera, np.ndarray]],
    cameras: list[Camera],
    views: int,
) -> list[Path]:
    """Per view: photo | segmentation of that frame (if segmented) | Gaussians by class."""
    out = edits_dir(run_dir) / "checks" / "label"
    colours = palette(len(classes))
    by_class = np.full((len(splat), 3), 0.25)
    known = labels["cls"] >= 0
    by_class[known] = colours[labels["cls"][known]]
    paths = [legend(classes, colours, out / "legend.png")]
    segmented = dict((cam.name, m) for cam, m in maps)
    for cam in pick_cameras([c for c, _ in maps] or cameras, views):
        photo = Image.open(run_dir / "colmap" / "images" / cam.name).convert("RGB")
        panels = [("filmed frame", photo)]
        if cam.name in segmented:
            m = segmented[cam.name]
            small = (
                np.asarray(photo.resize((m.shape[1], m.shape[0]))).astype(float) / 255
            )
            tint = np.where(
                (m != NONE)[..., None], colours[np.minimum(m, len(classes) - 1)], small
            )
            panels.append(("segmentation", to_image(small * 0.4 + tint * 0.6)))
        panels.append(
            (
                "Gaussians by class (grey: unknown)",
                to_image(render(splat, cam, colors=by_class)),
            )
        )
        paths.append(side_by_side(panels, out / f"{Path(cam.name).stem}.jpg"))
    return paths


def legend(classes: list[str], colours: np.ndarray, path: Path) -> Path:
    from PIL import ImageDraw, ImageFont

    font = ImageFont.load_default(size=16)
    img = Image.new("RGB", (260, 24 * len(classes) + 34), (20, 20, 22))
    draw = ImageDraw.Draw(img)
    for i, (name, colour) in enumerate(zip(classes, colours, strict=True)):
        draw.rectangle(
            (10, 8 + 24 * i, 30, 26 + 24 * i), fill=tuple(int(c * 255) for c in colour)
        )
        draw.text((40, 8 + 24 * i), name, fill=(255, 255, 255), font=font)
    draw.rectangle(
        (10, 8 + 24 * len(classes), 30, 26 + 24 * len(classes)), fill=(64, 64, 64)
    )
    draw.text((40, 8 + 24 * len(classes)), "unknown", fill=(255, 255, 255), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path

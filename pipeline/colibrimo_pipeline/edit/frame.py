"""The room's frame: gravity, floor, walls, ceiling and metric scale (Phase A, D-028).

Everything is fitted to the splat's opaque Gaussians in scene.ply coordinates:

1. "Up" starts as the cameras' average up vector (phones are held upright, as in
   the viewer's levelling).
2. The floor is the plane, nearly perpendicular to up, below every camera, with
   the most Gaussians on it (RANSAC, then least squares); its normal refines up.
3. The ceiling is the same above every camera, if enough of it was filmed.
4. Walls are vertical planes: lines in the floor plan (sequential RANSAC).
5. Metric scale: each filming pass was held at a nominal height (capture guide:
   bottom ~0.7 m, middle ~1.4 m, up ~2.0 m), so metres per unit = nominal height
   / the pass's median camera height above the fitted floor. The passes and the
   ceiling height (2.2-3.2 m) cross-check each other.

The result goes to ``edits/scene_frame.json`` with a transform to a frame with the
floor at y = 0, +y up and +x along the longest wall. It is not applied to
scene.ply (baking it in is a Step 3 decision).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from colibrimo_pipeline.edit.cameras import Camera
from colibrimo_pipeline.edit.config import FrameConfig, ScaleConfig
from colibrimo_pipeline.errors import PipelineError
from colibrimo_pipeline.utils.splat import Splat, quat_to_matrix

LABELS = ("bottom", "middle", "up")


class FrameError(PipelineError):
    """The room's floor (or another essential plane) could not be found."""


@dataclass
class Plane:
    """Points p with normal . p = offset; normal is a unit vector."""

    normal: np.ndarray
    offset: float
    inliers: np.ndarray  # indices into the fitted points
    rms: float

    def distance(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normal - self.offset

    def as_dict(self) -> dict[str, Any]:
        return {
            "normal": _round(self.normal, 6),
            "offset": round(float(self.offset), 6),
            "num_gaussians": int(len(self.inliers)),
            "rms": round(float(self.rms), 6),
        }


def _round(v: np.ndarray, digits: int = 5) -> list:
    return np.round(np.asarray(v, dtype=float), digits).tolist()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane through points: (unit normal, offset)."""
    centre = points.mean(0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    normal = vt[2]
    return normal, float(normal @ centre)


def ransac_plane(
    points: np.ndarray,
    tolerance: float,
    iterations: int,
    rng: np.random.Generator,
    accept=lambda normal, offset: True,
) -> Plane | None:
    """The plane with the most points within ``tolerance`` among those ``accept``
    allows, refined by least squares on its inliers (twice)."""
    if len(points) < 3:
        return None
    best, best_count = None, 0
    triples = rng.integers(0, len(points), size=(iterations, 3))
    a, b, c = points[triples[:, 0]], points[triples[:, 1]], points[triples[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    sample = points[rng.choice(len(points), min(len(points), 20_000), replace=False)]
    for i in np.nonzero(lengths > 1e-12)[0]:
        n = normals[i] / lengths[i]
        d = float(n @ a[i])
        if not accept(n, d):
            continue
        count = int((np.abs(sample @ n - d) < tolerance).sum())
        if count > best_count:
            best, best_count = (n, d), count
    if best is None:
        return None
    n, d = best
    for _ in range(2):
        inliers = np.nonzero(np.abs(points @ n - d) < tolerance)[0]
        if len(inliers) < 3:
            return None
        n2, d2 = _fit_plane(points[inliers])
        if n2 @ n < 0:
            n2, d2 = -n2, -d2
        if not accept(n2, d2):
            break
        n, d = n2, d2
    inliers = np.nonzero(np.abs(points @ n - d) < tolerance)[0]
    rms = (
        float(np.sqrt(np.mean((points[inliers] @ n - d) ** 2))) if len(inliers) else 0.0
    )
    return Plane(n, d, inliers, rms)


def ransac_line(
    xy: np.ndarray, tolerance: float, iterations: int, rng: np.random.Generator
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """Best 2D line (unit normal, offset, inliers) by RANSAC + least squares."""
    if len(xy) < 2:
        return None
    pairs = rng.integers(0, len(xy), size=(iterations, 2))
    d = xy[pairs[:, 1]] - xy[pairs[:, 0]]
    lengths = np.linalg.norm(d, axis=1)
    ok = lengths > 1e-9
    normals = np.stack([-d[ok, 1], d[ok, 0]], 1) / lengths[ok, None]
    offsets = np.einsum("ij,ij->i", normals, xy[pairs[ok, 0]])
    sample = xy[rng.choice(len(xy), min(len(xy), 20_000), replace=False)]
    best, best_count = None, 0
    for start in range(0, len(normals), 256):  # vectorised in blocks
        dist = np.abs(
            sample @ normals[start : start + 256].T - offsets[start : start + 256]
        )
        counts = (dist < tolerance).sum(0)
        j = int(counts.argmax())
        if counts[j] > best_count:
            best, best_count = (normals[start + j], offsets[start + j]), int(counts[j])
    if best is None:
        return None
    n, off = best
    for _ in range(2):
        inliers = np.nonzero(np.abs(xy @ n - off) < tolerance)[0]
        if len(inliers) < 2:
            return None
        centre = xy[inliers].mean(0)
        _, _, vt = np.linalg.svd(xy[inliers] - centre, full_matrices=False)
        n2 = vt[1]
        if n2 @ n < 0:
            n2 = -n2
        n, off = n2, float(n2 @ centre)
    return n, off, np.nonzero(np.abs(xy @ n - off) < tolerance)[0]


def horizontal_planes(
    points: np.ndarray,
    up: np.ndarray,
    tolerance: float,
    room_size: float,
    config: FrameConfig,
    rng: np.random.Generator,
    max_planes: int = 8,
) -> list[Plane]:
    """Horizontal planes (normal within max_tilt_deg of ``up``, oriented along it)
    that span the room: their Gaussians cover at least ``min_span`` of the room's
    floor-plan size and hold ``min_plane_fraction`` of the points (sequential RANSAC).
    """
    cos_tilt = np.cos(np.radians(config.max_tilt_deg))
    found, remaining = [], np.arange(len(points))
    for _ in range(max_planes):
        plane = ransac_plane(
            points[remaining],
            tolerance,
            config.ransac_iterations,
            rng,
            accept=lambda n, d: abs(n @ up) >= cos_tilt,
        )
        if plane is None or len(plane.inliers) < config.min_plane_fraction * len(
            points
        ):
            break
        idx = remaining[plane.inliers]
        remaining = np.setdiff1d(remaining, idx)
        sign = 1.0 if plane.normal @ up > 0 else -1.0
        flat = points[idx] - np.outer(points[idx] @ up, up)
        span = float(
            np.linalg.norm(np.percentile(flat, 95, 0) - np.percentile(flat, 5, 0))
        )
        if span >= config.min_span * room_size:
            found.append(
                Plane(sign * plane.normal, sign * plane.offset, idx, plane.rms)
            )
    # A sparse sheet of floaters can span the room too: keep real surfaces only.
    strongest = max((len(p.inliers) for p in found), default=0)
    return [
        p for p in found if len(p.inliers) >= config.min_relative_support * strongest
    ]


def _solid_points(
    splat: Splat, cameras: list[Camera], config: FrameConfig, rng: np.random.Generator
) -> np.ndarray:
    """Opaque Gaussians near the cameras (floaters far outside dropped), subsampled."""
    xyz = splat.xyz
    centres = np.array([c.position for c in cameras])
    middle = np.median(centres, 0)
    reach = np.linalg.norm(centres - middle, axis=1).max()
    keep = (splat.opacity >= config.min_opacity) & (
        np.linalg.norm(xyz - middle, axis=1) <= config.room_radius * max(reach, 1e-9)
    )
    index = np.nonzero(keep)[0]
    if len(index) > config.max_points:
        index = rng.choice(index, config.max_points, replace=False)
    return xyz[np.sort(index)]


def quaternion_order_check(
    splat: Splat, planes: list[tuple[np.ndarray, float]], tolerance: float
) -> dict:
    """How well flat Gaussians on the fitted planes lie flat, reading rot_0..3 as
    (w, x, y, z) and as (x, y, z, w): mean |cos| between their thinnest axis and
    the plane's normal (1 = flat on it, 0.5 = random).

    Diagnostic only: trained splats are loosely aligned with surfaces (myRoom2
    0.60 against 0.51, MeetingRoom3 about even). The order (w, x, y, z) was
    settled by comparing renders with the photos (D-027).
    """
    xyz, scales = splat.xyz, splat.scales
    s = np.sort(scales, axis=1)
    flat = (splat.opacity > 0.5) & (s[:, 0] < 0.1 * s[:, 1])
    raw = np.stack([splat.data[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
    scores = {"wxyz": [], "xyzw": []}
    for normal, offset in planes:
        sel = flat & (np.abs(xyz @ normal - offset) < tolerance)
        if sel.sum() < 20:
            continue
        thin = scales[sel].argmin(1)
        for name, q in (("wxyz", raw[sel]), ("xyzw", raw[sel][:, [3, 0, 1, 2]])):
            axes = quat_to_matrix(q)[np.arange(sel.sum()), :, thin]  # column = axis
            scores[name].append(np.abs(axes @ normal))
    if not scores["wxyz"]:
        return {
            "checked": False,
            "reason": "too few flat opaque Gaussians on the planes",
        }
    result = {k: round(float(np.concatenate(v).mean()), 3) for k, v in scores.items()}
    return {
        "checked": True,
        **result,
        "num_gaussians": int(sum(len(v) for v in scores["wxyz"])),
    }


def estimate_scale(
    cameras: list[Camera],
    floor: Plane,
    ceiling_units: float | None,
    config: ScaleConfig,
) -> dict[str, Any]:
    """Metres per scene unit, from the filming heights and the ceiling (D-028)."""
    heights: dict[str, list[float]] = {}
    for cam in cameras:
        heights.setdefault(cam.video, []).append(
            float(floor.distance(cam.position[None])[0])
        )
    medians = {v: float(np.median(h)) for v, h in heights.items()}
    warnings: list[str] = []

    labelled = {v: v for v in medians if v in config.heights_m}
    how = "video names"
    if not labelled and config.assign_by_height and len(medians) == 3:
        order = sorted(medians, key=medians.get)
        gaps = np.diff([medians[v] for v in order])
        # Three heights only if clearly apart (MeetingRoom3: three chest-high videos).
        if gaps.min() > 0.25 * medians[order[1]]:
            labelled = dict(zip(order, LABELS, strict=True))
            how = "height order (videos not named bottom/middle/up)"
            warnings.append(
                "Videos are not labelled bottom/middle/up; assumed from their "
                f"heights: {', '.join(f'{v} = {lab}' for v, lab in labelled.items())}."
            )
    passes = {
        v: {
            "label": lab,
            "median_height_units": round(medians[v], 5),
            "nominal_height_m": config.heights_m[lab],
            "metres_per_unit": round(config.heights_m[lab] / medians[v], 6),
            "num_cameras": len(heights[v]),
        }
        for v, lab in labelled.items()
        if medians[v] > 0
    }
    estimates = [p["metres_per_unit"] for p in passes.values()]
    if not estimates and not ceiling_units:
        return {
            "metres_per_unit": None,
            "confidence": "none",
            "source": "nothing usable (no labelled passes, no ceiling)",
            "passes": passes,
            "warnings": ["No metric scale: no labelled filming passes and no ceiling."],
        }
    spread = (
        (max(estimates) - min(estimates)) / float(np.median(estimates))
        if len(estimates) > 1
        else None
    )
    passes_agree = spread is not None and spread <= config.max_disagreement
    if spread is not None and not passes_agree:
        warnings.append(
            f"The filming passes disagree on the scale by {spread:.0%} "
            f"(more than {config.max_disagreement:.0%}): the phone heights were not "
            "the assumed ones."
        )
    low, high = config.ceiling_range_m
    from_passes = float(np.median(estimates)) if estimates else None
    ceiling_ok = (
        low <= ceiling_units * from_passes <= high
        if ceiling_units and from_passes
        else None
    )

    if (
        from_passes
        and (passes_agree or len(estimates) == 1)
        and ceiling_ok is not False
    ):
        value, source = from_passes, f"camera heights ({how})"
        confidence = (
            "high" if passes_agree and how == "video names" and ceiling_ok else "medium"
        )
    elif ceiling_units:
        value = config.typical_ceiling_m / ceiling_units
        source = f"typical ceiling height ({config.typical_ceiling_m} m)"
        confidence = "medium"
        warnings.append(
            f"Scale from an assumed {config.typical_ceiling_m} m ceiling (real ceilings "
            f"are about {low}-{high} m)."
        )
    else:
        value, source, confidence = from_passes, f"camera heights ({how})", "low"
    if ceiling_ok is False and value == from_passes:
        warnings.append(
            f"With this scale the ceiling is {ceiling_units * value:.2f} m high, "
            f"outside {low}-{high} m."
        )
    ceiling_m = ceiling_units * value if ceiling_units else None
    return {
        "metres_per_unit": round(value, 6),
        "confidence": confidence,
        "source": source,
        "passes": passes,
        "disagreement": round(spread, 3) if spread is not None else None,
        "ceiling_height_units": round(ceiling_units, 5) if ceiling_units else None,
        "ceiling_height_m": round(ceiling_m, 3) if ceiling_m else None,
        "ceiling_plausible": ceiling_ok,
        "warnings": warnings,
    }


def split_inner_surfaces(
    walls: list[dict], centre: np.ndarray
) -> tuple[list[dict], list[dict]]:
    """Of nearly parallel (within 10 deg), overlapping vertical planes, only the
    one farthest from the cameras' centre is a wall; the others (cabinet fronts,
    a worktop's side) are returned as inner vertical surfaces."""
    cos10 = np.cos(np.radians(10))

    def distance(w: dict) -> float:  # normals point into the room, at the cameras
        return float(np.array(w["normal"]) @ centre - w["offset"])

    def extent(w: dict, direction: np.ndarray) -> tuple[float, float]:
        a, b = (
            np.array(w["from_point"]) @ direction,
            np.array(w["to_point"]) @ direction,
        )
        return min(a, b), max(a, b)

    kept: list[dict] = []
    inner: list[dict] = []
    for w in sorted(walls, key=distance, reverse=True):  # farthest first
        n = np.array(w["normal"])
        direction = np.array(w["to_point"]) - np.array(w["from_point"])
        direction /= max(np.linalg.norm(direction), 1e-12)
        lo, hi = extent(w, direction)
        covered = False
        for k in kept:
            if np.array(k["normal"]) @ n < cos10:
                continue
            klo, khi = extent(k, direction)
            if min(hi, khi) - max(lo, klo) > 0.3 * (hi - lo):
                covered = True
                break
        (inner if covered else kept).append(w)
    return kept, inner


FLOOR, CEILING, WALL0 = 1, 2, 10


def plane_membership(xyz: np.ndarray, frame: dict[str, Any]) -> np.ndarray:
    """For each point: 0, FLOOR, CEILING or WALL0 + wall index, from scene_frame.json.

    A point belongs to a plane from one tolerance behind it to ``band_inside``
    tolerances in front of it (room side); to a wall only within its length.
    The floor and ceiling normals point up, wall normals into the room.
    """
    tol = frame["room_size_units"] * frame["inlier_tolerance"]
    inside = tol * frame.get("band_inside", 3.0)
    up = np.array(frame["up"])
    floor = frame["floor"]
    height = xyz @ up - floor["offset"]

    def band(d: np.ndarray) -> np.ndarray:
        return (d > -tol) & (d < inside)

    result = np.zeros(len(xyz), dtype=np.int16)
    result[band(xyz @ np.array(floor["normal"]) - floor["offset"])] = FLOOR
    if frame.get("ceiling"):
        c = frame["ceiling"]
        # The ceiling's normal points up, so the room side is negative.
        result[band(c["offset"] - xyz @ np.array(c["normal"])) & (result == 0)] = (
            CEILING
        )
    for i, wall in enumerate(frame["walls"]):
        n = np.array(wall["normal"])
        a, b = np.array(wall["from_point"]), np.array(wall["to_point"])
        direction = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        along = (xyz - a) @ direction
        on = (
            band(xyz @ n - wall["offset"])
            & (along > -tol)
            & (along < np.linalg.norm(b - a) + tol)
            & (height > inside)
        )
        result[on & (result == 0)] = WALL0 + i
    return result


def fit_frame(
    splat: Splat, cameras: list[Camera], config: FrameConfig, scale: ScaleConfig
) -> dict[str, Any]:
    """Everything in ``scene_frame.json`` (see the module docstring)."""
    if not cameras:
        raise FrameError("No cameras in cameras.json.")
    rng = np.random.default_rng(config.seed)
    pts = _solid_points(splat, cameras, config, rng)
    if len(pts) < 1000:
        raise FrameError(f"Only {len(pts)} opaque Gaussians near the cameras.")
    centres = np.array([c.position for c in cameras])
    up0 = _unit(np.mean([c.up for c in cameras], 0))

    # Room size: the cameras' floor-plan extent, plus the walls beyond them.
    def plan_extent(points: np.ndarray, up: np.ndarray) -> float:
        flat = points - np.outer(points @ up, up)
        lo, hi = np.percentile(flat, 2, axis=0), np.percentile(flat, 98, axis=0)
        return float(np.linalg.norm(hi - lo))

    size = plan_extent(pts, up0)
    tol = config.inlier_tolerance * size

    # Floor: the lowest horizontal plane below every camera that spans the room
    # (a table top is also horizontal, below the cameras and often denser).
    lowest_cam = float((centres @ up0).min())
    below = pts[pts @ up0 < lowest_cam]
    candidates = horizontal_planes(below, up0, tol, size, config, rng)
    if not candidates:
        raise FrameError(
            "No floor found below the cameras (too little floor filmed, or the "
            "cameras' up direction is wrong)."
        )
    floor = min(candidates, key=lambda p: p.offset)
    up = floor.normal
    if (centres @ up - floor.offset).min() <= 0:
        raise FrameError("The fitted floor is not below every camera.")

    # Ceiling: the highest such plane above every camera, if filmed.
    highest_cam = float((centres @ up).max())
    above = pts[pts @ up > highest_cam]
    tops = horizontal_planes(above, up, tol, size, config, rng)
    ceiling = max(tops, key=lambda p: p.offset) if tops else None
    ceiling_units = (
        float(np.median(above[ceiling.inliers] @ up) - floor.offset)
        if ceiling
        else None
    )

    # Walls: lines in the floor plan, from Gaussians between floor and ceiling.
    e1 = _unit(np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0]))
    e2 = np.cross(up, e1)
    height = pts @ up - floor.offset
    top = ceiling_units if ceiling_units else float(np.percentile(height, 98))
    band = (height > 0.1 * top) & (height < 0.9 * top)
    wall_pts = pts[band]
    xy = np.stack([wall_pts @ e1, wall_pts @ e2], 1)
    cams_xy = np.stack([centres @ e1, centres @ e2], 1)
    walls, remaining = [], np.arange(len(xy))
    for _ in range(config.max_walls):
        found = ransac_line(xy[remaining], tol, config.ransac_iterations, rng)
        if found is None:
            break
        n2, off, inl = found
        idx = remaining[inl]
        if len(idx) < config.min_plane_fraction * len(pts):
            break
        remaining = np.setdiff1d(remaining, idx)
        if n2 @ cams_xy.mean(0) - off < 0:  # face the room (the cameras)
            n2, off = -n2, -off
        # A wall has the cameras on one side; furniture (a table's side) has them
        # all around.
        if (cams_xy @ n2 - off > 0).mean() < config.min_cameras_in_front:
            continue
        along = xy[idx] @ np.array([-n2[1], n2[0]])
        length = float(np.percentile(along, 98) - np.percentile(along, 2))
        if length < config.min_wall_length * size:
            continue
        normal3 = n2[0] * e1 + n2[1] * e2
        direction = np.cross(up, normal3)
        hs = wall_pts[idx] @ up - floor.offset
        walls.append(
            {
                "normal": _round(normal3, 6),
                "offset": round(float(off), 6),
                "num_gaussians": int(len(idx)),
                "length_units": round(length, 5),
                "from_point": _round(
                    off * normal3
                    + np.percentile(along, 2) * direction
                    + floor.offset * up
                ),
                "to_point": _round(
                    off * normal3
                    + np.percentile(along, 98) * direction
                    + floor.offset * up
                ),
                "height_range_units": [
                    round(float(hs.min()), 5),
                    round(float(hs.max()), 5),
                ],
            }
        )

    walls, inner = split_inner_surfaces(walls, centres.mean(0))
    scale_info = estimate_scale(cameras, floor, ceiling_units, scale)

    # Transform to the floor frame: floor at y = 0, +y up, +x along the longest wall.
    if walls:
        longest = max(walls, key=lambda w: w["length_units"])
        x_axis = _unit(np.cross(up, longest["normal"]))
    else:
        x_axis = e1
    z_axis = np.cross(x_axis, up)
    rotation = np.stack([x_axis, up, z_axis])  # rows: new axes in scene coordinates
    origin = centres.mean(0)
    origin = origin - (origin @ up - floor.offset) * up
    to_floor = np.eye(4)
    to_floor[:3, :3] = rotation
    to_floor[:3, 3] = -rotation @ origin
    mpu = scale_info["metres_per_unit"]
    to_metric = None
    if mpu:
        to_metric = np.diag([mpu, mpu, mpu, 1.0]) @ to_floor

    floor_dict = floor.as_dict()
    floor_dict["offset"] = round(float(floor.offset), 6)
    return {
        "schema_version": 1,
        "convention": (
            "Scene.ply coordinates. A plane is the points p with normal . p = offset "
            "(normal unit length; floor and ceiling normals point up, wall normals "
            "into the room). to_floor_frame: 4x4 (row-major) mapping scene "
            "coordinates to a frame with the floor at y = 0, +y up, +x along the "
            "longest wall, origin under the cameras' centre; to_metric_floor_frame "
            "is the same in metres. Not applied to scene.ply."
        ),
        "up": _round(up, 6),
        "up_from_cameras": _round(up0, 6),
        "up_correction_deg": round(
            float(np.degrees(np.arccos(np.clip(up @ up0, -1, 1)))), 3
        ),
        "room_size_units": round(size, 5),
        "inlier_tolerance": config.inlier_tolerance,
        "band_inside": config.band_inside,
        "floor": floor_dict,
        "ceiling": ceiling.as_dict() if ceiling is not None else None,
        "walls": walls,
        "vertical_surfaces": inner,
        "scale": scale_info,
        "to_floor_frame": _round(to_floor, 6),
        "to_metric_floor_frame": (
            _round(to_metric, 6) if to_metric is not None else None
        ),
        "fitted_gaussians": int(len(pts)),
        "flat_gaussian_alignment": quaternion_order_check(
            splat,
            [(floor.normal, floor.offset)]
            + [(np.array(w["normal"]), w["offset"]) for w in walls],
            tol,
        ),
    }

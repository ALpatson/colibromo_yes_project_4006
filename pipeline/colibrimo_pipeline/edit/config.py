"""Typed settings of ``cpipe edit`` (separate from the pipeline's, so adding them
does not change existing runs' recorded configuration).

Every field has a default; ``cpipe edit ... --set frame.inlier_tolerance=0.012``
overrides one.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from colibrimo_pipeline.config import deep_merge
from colibrimo_pipeline.errors import ConfigError


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FrameConfig(_Section):
    """Gravity, floor, walls and ceiling from the splat (``cpipe edit prepare``)."""

    min_opacity: float = Field(
        0.2,
        ge=0,
        le=1,
        description="Only Gaussians at least this opaque are fitted (most of a room's "
        "Gaussians are semi-transparent: myRoom2 has 10k of 277k above 0.5).",
    )
    max_points: int = Field(
        200_000, ge=1000, description="Random subset of Gaussians used for fitting."
    )
    room_radius: float = Field(
        2.0,
        gt=0,
        description="Ignore Gaussians farther from the cameras' centre than this "
        "many times the cameras' largest distance from it (floaters far outside).",
    )
    inlier_tolerance: float = Field(
        0.01,
        gt=0,
        description="Distance to a plane that counts as on it, as a fraction of the "
        "room size (the cameras' floor-plan extent plus walls).",
    )
    band_inside: float = Field(
        3.0,
        gt=0,
        description="A Gaussian belongs to a plane up to this many tolerances on the "
        "room side of it (plain walls and floors are a hazy layer in front of the "
        "surface), and up to one tolerance behind it.",
    )
    max_tilt_deg: float = Field(
        25.0,
        gt=0,
        lt=90,
        description="Floor/ceiling normals within this angle of the cameras' up; "
        "wall normals within this angle of horizontal.",
    )
    ransac_iterations: int = Field(1500, ge=50)
    min_plane_fraction: float = Field(
        0.02,
        gt=0,
        lt=1,
        description="A floor, ceiling or wall needs at least this fraction of the "
        "Gaussians it is fitted to on it.",
    )
    min_span: float = Field(
        0.5,
        gt=0,
        le=1,
        description="A floor or ceiling must span at least this fraction of the room's "
        "floor-plan size (a table top does not).",
    )
    min_relative_support: float = Field(
        0.15,
        gt=0,
        le=1,
        description="A floor or ceiling candidate needs at least this fraction of the "
        "Gaussians of the best-supported candidate (sparse floater sheets don't count).",
    )
    max_walls: int = Field(8, ge=0)
    min_cameras_in_front: float = Field(
        0.95,
        gt=0,
        le=1,
        description="A wall needs at least this fraction of the cameras on its room side.",
    )
    min_wall_length: float = Field(
        0.15, gt=0, description="Shortest wall, as a fraction of the room size."
    )
    seed: int = 42


class ScaleConfig(_Section):
    """Metric scale from how high the phone was held (capture guide, D-028)."""

    heights_m: dict[str, float] = Field(
        default_factory=lambda: {"bottom": 0.7, "middle": 1.4, "up": 2.0},
        description="Assumed phone height above the floor for each filming pass "
        "(nominal, from the capture protocol: knee-hip, chest, arms raised).",
    )
    assign_by_height: bool = Field(
        True,
        description="If the videos are not named bottom/middle/up but there are "
        "exactly three at clearly different heights, name them by height order.",
    )
    ceiling_range_m: tuple[float, float] = Field(
        (2.2, 3.2),
        description="Plausible floor-to-ceiling height, for the cross-check.",
    )
    typical_ceiling_m: float = Field(
        2.5, gt=0, description="Used alone (low confidence) when no pass is usable."
    )
    max_disagreement: float = Field(
        0.15,
        gt=0,
        description="Warn when the estimates differ by more than this fraction.",
    )


class LabelConfig(_Section):
    """A class for every Gaussian (``cpipe edit label``, D-029)."""

    classes: list[str] = Field(
        default_factory=lambda: [
            "wall", "floor", "ceiling", "door", "window", "table", "chair", "sofa",
            "bed", "stove", "cabinet", "countertop", "objects on table",
            "fridge", "painting",
        ],  # fmt: skip
        description="Text prompts, one per class (at most 254). The detector names "
        "everything with the closest prompt, so common things need their own word "
        "(without 'fridge' and 'painting', myRoom2's fridge was a door and its "
        "painting a window).",
    )
    frames: int = Field(60, ge=1, description="Filmed frames segmented, spread evenly.")
    image_scale: float = Field(
        0.5,
        gt=0,
        le=1,
        description="Frames are segmented at this fraction of their size.",
    )
    box_threshold: float = Field(0.3, gt=0, lt=1)
    text_threshold: float = Field(0.25, gt=0, lt=1)
    min_opacity: float = Field(
        0.1, ge=0, le=1, description="More transparent Gaussians get no label."
    )
    depth_cell: int = Field(
        4, ge=1, description="Depth test resolution: one cell per N x N mask pixels."
    )
    depth_tolerance: float = Field(
        0.05,
        gt=0,
        description="A Gaussian is visible if at most this fraction farther than "
        "the nearest opaque one in its cell.",
    )
    min_votes: int = Field(
        3, ge=1, description="The winning class needs this many votes."
    )
    min_agreement: float = Field(
        0.5,
        gt=0,
        le=1,
        description="... and this share of the views that named a class there.",
    )
    spread_distance_m: float = Field(
        0.05,
        ge=0,
        description="Unlabelled Gaussians (e.g. too transparent to vote) take the "
        "label of the nearest labelled one within this distance.",
    )
    plane_votes: int = Field(
        3,
        ge=0,
        description="Extra votes for floor / ceiling / wall to Gaussians on those "
        "planes (scene_frame.json); walls only where door and window masks are rare.",
    )
    cluster_distance_m: float = Field(
        0.08, gt=0, description="Gaussians closer than this join the same object."
    )
    min_object_gaussians: int = Field(
        100, ge=1, description="Smaller groups are not reported as objects."
    )
    floor_contact_m: float = Field(
        0.1,
        ge=0,
        description="An object touches the floor if its bottom is this close.",
    )


class EditConfig(_Section):
    frame: FrameConfig = Field(default_factory=FrameConfig)
    scale: ScaleConfig = Field(default_factory=ScaleConfig)
    label: LabelConfig = Field(default_factory=LabelConfig)


def load_edit_config(overrides: dict[str, Any] | None = None) -> EditConfig:
    try:
        return EditConfig.model_validate(deep_merge({}, overrides or {}))
    except ValidationError as exc:
        raise ConfigError(f"Invalid edit setting:\n{exc}") from exc

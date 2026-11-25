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


class EditConfig(_Section):
    frame: FrameConfig = Field(default_factory=FrameConfig)
    scale: ScaleConfig = Field(default_factory=ScaleConfig)


def load_edit_config(overrides: dict[str, Any] | None = None) -> EditConfig:
    try:
        return EditConfig.model_validate(deep_merge({}, overrides or {}))
    except ValidationError as exc:
        raise ConfigError(f"Invalid edit setting:\n{exc}") from exc

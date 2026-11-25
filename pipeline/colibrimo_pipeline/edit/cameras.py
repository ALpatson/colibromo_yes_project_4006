"""The filmed cameras (``cameras.json``) and projecting scene points into them.

Poses are in scene.ply coordinates (D-015): ``position`` is the camera centre and
``rotation_wxyz`` the world-from-camera rotation, camera axes x right, y down,
z forward (COLMAP/OpenCV). Intrinsics are COLMAP's, in pixels of the frames in
``colmap/images``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from colibrimo_pipeline.utils.splat import quat_to_matrix


@dataclass(frozen=True)
class Camera:
    name: str  # frame file name, e.g. bottom_00000.jpg
    video: str
    position: np.ndarray  # centre, scene coordinates
    world_from_camera: np.ndarray  # 3 x 3
    model: str
    width: int
    height: int
    params: tuple[float, ...]

    @property
    def up(self) -> np.ndarray:
        return -self.world_from_camera[:, 1]

    @property
    def forward(self) -> np.ndarray:
        return self.world_from_camera[:, 2]

    @property
    def focal(self) -> float:
        return float(self.params[0])

    def scaled(self, factor: float) -> Camera:
        """The same camera for an image ``factor`` times the size (previews)."""
        p = list(self.params)
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            p[0:3] = [v * factor for v in p[0:3]]
        else:  # PINHOLE, OPENCV: fx, fy, cx, cy, ...
            p[0:4] = [v * factor for v in p[0:4]]
        return Camera(
            self.name,
            self.video,
            self.position,
            self.world_from_camera,
            self.model,
            max(1, round(self.width * factor)),
            max(1, round(self.height * factor)),
            tuple(p),
        )

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scene points (N x 3) -> pixel coordinates (N x 2) and depth along z (N).

        Points behind the camera get depth <= 0 (their pixels are meaningless).
        """
        cam = (points - self.position) @ self.world_from_camera  # = R^T (p - c)
        z = cam[:, 2]
        safe = np.where(np.abs(z) > 1e-9, z, 1e-9)
        x, y = cam[:, 0] / safe, cam[:, 1] / safe
        p = self.params
        if self.model in ("SIMPLE_RADIAL", "RADIAL"):
            r2 = x * x + y * y
            d = 1 + p[3] * r2 + (p[4] * r2 * r2 if self.model == "RADIAL" else 0)
            x, y = x * d, y * d
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
            f, cx, cy = p[0], p[1], p[2]
            uv = np.stack([f * x + cx, f * y + cy], 1)
        elif self.model == "PINHOLE":
            uv = np.stack([p[0] * x + p[2], p[1] * y + p[3]], 1)
        else:
            raise ValueError(f"Camera model {self.model} is not supported for editing.")
        return uv, z


def load_cameras(run_dir: Path) -> list[Camera]:
    """Every camera of ``<run>/cameras.json``."""
    data = json.loads((Path(run_dir) / "cameras.json").read_text(encoding="utf-8"))
    intrinsics = data["intrinsics"]
    rotations = quat_to_matrix(
        np.array([c["rotation_wxyz"] for c in data["cameras"]], dtype=np.float64)
    )
    cameras = []
    for c, rot in zip(data["cameras"], rotations, strict=True):
        k = intrinsics[str(c["camera_id"])]
        cameras.append(
            Camera(
                name=c["name"],
                video=c.get("video", ""),
                position=np.array(c["position"], dtype=np.float64),
                world_from_camera=rot,
                model=k["model"],
                width=int(k["width"]),
                height=int(k["height"]),
                params=tuple(float(v) for v in k["params"]),
            )
        )
    return cameras


def pick_cameras(cameras: list[Camera], count: int) -> list[Camera]:
    """``count`` cameras spread evenly over the list (frames are in video/time order)."""
    if count >= len(cameras):
        return list(cameras)
    index = np.linspace(0, len(cameras) - 1, count).round().astype(int)
    return [cameras[i] for i in index]

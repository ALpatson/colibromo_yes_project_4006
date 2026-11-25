"""Gaussian splat ``.ply`` files: read every property, write them back unchanged.

Used by scene editing (D-027) and meant for the Step 3 cleanup and compression.
A :class:`Splat` keeps the file's own header (property order, comments) and its
data as a numpy structured array, so writing an unmodified splat gives the same
bytes. Properties are always accessed by name, never by position: Brush lists
``f_rest_*`` in text order (0, 1, 10, 11, ..., 2, 20, ...), gsplat in numeric
order with x, y, z first.

Stored values (checked on myRoom2 / Brush and MeetingRoom3 / gsplat, D-027):

- ``opacity``: logit (alpha = sigmoid(opacity)).
- ``scale_0..2``: log of the standard deviations along the Gaussian's axes.
- ``rot_0..3``: quaternion w, x, y, z. Brush stores unit quaternions, gsplat
  does not (lengths 0.2-3): always normalise.
- ``f_dc_0..2``: degree-0 SH per colour channel; rgb = 0.5 + SH_C0 * f_dc.
- ``f_rest_*``: higher SH coefficients, channel-major: f_rest_0..14 are red's
  15 coefficients (degree 3), then green's, then blue's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from colibrimo_pipeline.utils.ply import _PLY_TYPES

SH_C0 = 0.28209479177387814


def _numeric(prefix: str, names: tuple[str, ...]) -> list[str]:
    """``f_rest_0, f_rest_1, ...`` in numeric order, whatever the file order."""
    keys = [n for n in names if n.startswith(prefix)]
    return sorted(keys, key=lambda n: int(n.rsplit("_", 1)[1]))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Splat:
    """One splat file: header lines (``ply`` .. ``end_header``) and vertex data."""

    data: np.ndarray
    header: list[bytes] = field(repr=False)

    # ---- files ----------------------------------------------------------------------

    @classmethod
    def read(cls, path: Path) -> Splat:
        with open(path, "rb") as f:
            header: list[bytes] = []
            fields: list[tuple[str, str]] = []
            count, elements = 0, []
            while True:
                raw = f.readline()
                if not raw:
                    raise ValueError(f"{path}: no end_header.")
                header.append(raw)
                parts = raw.decode("ascii", errors="replace").split()
                if not parts:
                    continue
                if len(header) == 1 and parts != ["ply"]:
                    raise ValueError(f"{path} is not a PLY file.")
                if parts[0] == "format" and parts[1] != "binary_little_endian":
                    raise ValueError(f"{path}: only binary_little_endian is supported.")
                if parts[0] == "element":
                    elements.append(parts[1])
                    if parts[1] == "vertex":
                        count = int(parts[2])
                elif parts[0] == "property":
                    if parts[1] == "list" or elements[-1] != "vertex":
                        raise ValueError(
                            f"{path}: only vertex properties are supported."
                        )
                    fields.append((parts[2], _PLY_TYPES[parts[1]]))
                elif parts[0] == "end_header":
                    break
            if elements != ["vertex"]:
                raise ValueError(
                    f"{path}: expected one 'vertex' element, got {elements}."
                )
            data = np.fromfile(f, dtype=np.dtype(fields), count=count)
        if len(data) != count:
            raise ValueError(f"{path}: {len(data)} of {count} vertices present.")
        return cls(data, header)

    def write(self, path: Path) -> None:
        """Same header (vertex count updated), same property order and comments."""
        lines = [
            (
                f"element vertex {len(self.data)}\n".encode()
                if line.startswith(b"element vertex ")
                else line
            )
            for line in self.header
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        with open(partial, "wb") as f:
            f.writelines(lines)
            self.data.tofile(f)
        partial.replace(path)

    # ---- size and properties ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self.data)

    @property
    def properties(self) -> tuple[str, ...]:
        return self.data.dtype.names

    @property
    def sh_degree(self) -> int:
        rest = len(_numeric("f_rest_", self.properties))
        return int(round(np.sqrt(rest // 3 + 1))) - 1

    # ---- decoded values (float64 copies) and setters (encode back) -------------------

    @property
    def xyz(self) -> np.ndarray:
        return np.stack([self.data[k] for k in ("x", "y", "z")], 1).astype(np.float64)

    @xyz.setter
    def xyz(self, value: np.ndarray) -> None:
        for i, k in enumerate(("x", "y", "z")):
            self.data[k] = value[:, i]

    @property
    def opacity(self) -> np.ndarray:
        """Alpha in 0-1."""
        return sigmoid(self.data["opacity"].astype(np.float64))

    @opacity.setter
    def opacity(self, alpha: np.ndarray) -> None:
        self.data["opacity"] = logit(alpha)

    @property
    def scales(self) -> np.ndarray:
        """Standard deviations along the three axes (N x 3)."""
        return np.exp(np.stack([self.data[f"scale_{i}"] for i in range(3)], 1)).astype(
            np.float64
        )

    @scales.setter
    def scales(self, value: np.ndarray) -> None:
        logs = np.log(np.maximum(value, 1e-12))
        for i in range(3):
            self.data[f"scale_{i}"] = logs[:, i]

    @property
    def quats(self) -> np.ndarray:
        """Unit quaternions (w, x, y, z), N x 4."""
        q = np.stack([self.data[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
        n = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(n > 0, n, 1.0)
        q[n[:, 0] == 0] = (1.0, 0.0, 0.0, 0.0)
        return q

    @quats.setter
    def quats(self, value: np.ndarray) -> None:
        for i in range(4):
            self.data[f"rot_{i}"] = value[:, i]

    @property
    def rgb(self) -> np.ndarray:
        """Base colour (degree-0 SH) as rgb, N x 3, not clipped."""
        dc = np.stack([self.data[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float64)
        return 0.5 + SH_C0 * dc

    @rgb.setter
    def rgb(self, value: np.ndarray) -> None:
        dc = (value - 0.5) / SH_C0
        for i in range(3):
            self.data[f"f_dc_{i}"] = dc[:, i]

    @property
    def sh_rest(self) -> np.ndarray:
        """Higher SH coefficients as N x (K-1) x 3 (coefficient, channel)."""
        keys = _numeric("f_rest_", self.properties)
        if not keys:
            return np.zeros((len(self), 0, 3))
        rest = np.stack([self.data[k] for k in keys], 1).astype(np.float64)
        return rest.reshape(len(self), 3, -1).transpose(0, 2, 1)

    @sh_rest.setter
    def sh_rest(self, value: np.ndarray) -> None:
        keys = _numeric("f_rest_", self.properties)
        flat = value.transpose(0, 2, 1).reshape(len(self), -1)
        for i, k in enumerate(keys):
            self.data[k] = flat[:, i]

    def rotation_matrices(self) -> np.ndarray:
        """Each Gaussian's rotation (N x 3 x 3): columns are its local axes in world."""
        return quat_to_matrix(self.quats)

    # ---- new splats from this one ----------------------------------------------------

    def subset(self, index: np.ndarray) -> Splat:
        return Splat(self.data[index].copy(), self.header)

    def empty(self, count: int) -> Splat:
        """``count`` new Gaussians with this file's properties, all zero (w = 1)."""
        data = np.zeros(count, dtype=self.data.dtype)
        data["rot_0"] = 1.0
        return Splat(data, self.header)

    def concat(self, *others: Splat) -> Splat:
        """This splat followed by others (taken property by property, by name)."""
        parts = [self.data]
        for other in others:
            if set(other.properties) != set(self.properties):
                raise ValueError("Splats with different properties cannot be joined.")
            converted = np.empty(len(other), dtype=self.data.dtype)
            for name in self.properties:
                converted[name] = other.data[name]
            parts.append(converted)
        return Splat(np.concatenate(parts), self.header)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Unit quaternions (w, x, y, z), N x 4 -> rotation matrices N x 3 x 3."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1
            ),
        ],
        1,
    )


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrices N x 3 x 3 -> unit quaternions (w, x, y, z), w >= 0."""
    m = np.asarray(m, dtype=np.float64)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.empty((len(m), 4))
    # Shepperd's method: pick the largest of w, x, y, z to divide by.
    cases = np.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1).argmax(1)
    for case in range(4):
        i = cases == case
        if not i.any():
            continue
        a = m[i]
        if case == 0:
            s = np.sqrt(1 + t[i]) * 2
            q[i] = np.stack(
                [
                    s / 4,
                    (a[:, 2, 1] - a[:, 1, 2]) / s,
                    (a[:, 0, 2] - a[:, 2, 0]) / s,
                    (a[:, 1, 0] - a[:, 0, 1]) / s,
                ],
                1,
            )
        elif case == 1:
            s = np.sqrt(1 + a[:, 0, 0] - a[:, 1, 1] - a[:, 2, 2]) * 2
            q[i] = np.stack(
                [
                    (a[:, 2, 1] - a[:, 1, 2]) / s,
                    s / 4,
                    (a[:, 0, 1] + a[:, 1, 0]) / s,
                    (a[:, 0, 2] + a[:, 2, 0]) / s,
                ],
                1,
            )
        elif case == 2:
            s = np.sqrt(1 + a[:, 1, 1] - a[:, 0, 0] - a[:, 2, 2]) * 2
            q[i] = np.stack(
                [
                    (a[:, 0, 2] - a[:, 2, 0]) / s,
                    (a[:, 0, 1] + a[:, 1, 0]) / s,
                    s / 4,
                    (a[:, 1, 2] + a[:, 2, 1]) / s,
                ],
                1,
            )
        else:
            s = np.sqrt(1 + a[:, 2, 2] - a[:, 0, 0] - a[:, 1, 1]) * 2
            q[i] = np.stack(
                [
                    (a[:, 1, 0] - a[:, 0, 1]) / s,
                    (a[:, 0, 2] + a[:, 2, 0]) / s,
                    (a[:, 1, 2] + a[:, 2, 1]) / s,
                    s / 4,
                ],
                1,
            )
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)

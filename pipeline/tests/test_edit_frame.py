"""Scene editing, Phase A (D-027, D-028): splat files, cameras, the room's frame,
previews and ``cpipe edit prepare``, on a synthetic room of Gaussians."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from colibrimo_pipeline.cli import main
from colibrimo_pipeline.edit.cameras import Camera, load_cameras
from colibrimo_pipeline.edit.config import EditConfig
from colibrimo_pipeline.edit.frame import (
    CEILING,
    FLOOR,
    WALL0,
    fit_frame,
    plane_membership,
)
from colibrimo_pipeline.edit.render import render
from colibrimo_pipeline.utils.splat import (
    SH_C0,
    Splat,
    matrix_to_quat,
    quat_to_matrix,
)

REST = [f"f_rest_{i}" for i in range(45)]
BRUSH_ORDER = (
    ["f_dc_0", "f_dc_1", "f_dc_2"]
    + sorted(REST)  # text order, as Brush writes it
    + ["opacity", "rot_0", "rot_1", "rot_2", "rot_3", "scale_0", "scale_1", "scale_2"]
    + ["x", "y", "z"]
)
GSPLAT_ORDER = (
    ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    + REST
    + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
)


def make_splat(count: int, order=BRUSH_ORDER, comments=True, seed=0) -> Splat:
    header = [b"ply\n", b"format binary_little_endian 1.0\n"]
    if comments:
        header += [b"comment Exported from Brush\n", b"comment SH degree: 3\n"]
    header.append(f"element vertex {count}\n".encode())
    header += [f"property float {name}\n".encode() for name in order]
    header.append(b"end_header\n")
    data = np.zeros(count, dtype=[(name, "<f4") for name in order])
    rng = np.random.default_rng(seed)
    for name in order:
        data[name] = rng.normal(size=count)
    return Splat(data, header)


def random_rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def look_at(position, target, up) -> np.ndarray:
    """World-from-camera rotation (columns: x right, y down, z forward)."""
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward], 1)


def box_room(
    tmp_path: Path,
    heights=(("bottom", 0.7), ("middle", 1.4), ("up", 2.0)),
    ceiling=2.5,
    seed=1,
) -> tuple[Path, dict]:
    """A 4 m x 3 m room (metres), with a 0.75 m high table, moved into scene
    coordinates by an arbitrary rotation, scale and shift. Returns the run folder
    and the truth (rotation, metres per unit, ...)."""
    rng = np.random.default_rng(seed)
    parts = []

    def sheet(n, fn):
        u, v = rng.uniform(size=(2, n))
        parts.append(fn(u, v) + rng.normal(scale=0.005, size=(n, 3)))

    sheet(6000, lambda u, v: np.stack([u * 4 - 2, 0 * u, v * 3 - 1.5], 1))  # floor
    sheet(3000, lambda u, v: np.stack([u * 4 - 2, 0 * u + ceiling, v * 3 - 1.5], 1))
    for x in (-2, 2):
        sheet(
            2500, lambda u, v, x=x: np.stack([0 * u + x, v * ceiling, u * 3 - 1.5], 1)
        )
    for z in (-1.5, 1.5):
        sheet(3000, lambda u, v, z=z: np.stack([u * 4 - 2, v * ceiling, 0 * u + z], 1))
    # A dense table top (1.6 x 1 m at 0.75 m) and its sides: horizontal and
    # vertical planes that are not the floor or walls.
    sheet(5000, lambda u, v: np.stack([u * 1.6 - 0.8, 0 * u + 0.75, v - 0.5], 1))
    for x in (-0.8, 0.8):
        sheet(800, lambda u, v, x=x: np.stack([0 * u + x, 0.65 + v * 0.1, u - 0.5], 1))
    pts_m = np.concatenate(parts)

    rotation = random_rotation(rng)
    metres_per_unit = 0.37
    shift = rng.normal(size=3)

    def to_scene(p_m):
        return (np.asarray(p_m) / metres_per_unit) @ rotation.T + shift

    up_scene = rotation @ np.array([0.0, 1.0, 0.0])
    splat = make_splat(len(pts_m), seed=seed)
    splat.xyz = to_scene(pts_m)
    splat.opacity = np.full(len(pts_m), 0.9)
    splat.scales = np.full((len(pts_m), 3), 0.02 / metres_per_unit)
    splat.quats = np.tile([1.0, 0, 0, 0], (len(pts_m), 1))
    splat.rgb = np.full((len(pts_m), 3), 0.6)
    run = tmp_path / "run"
    run.mkdir()
    splat.write(run / "scene.ply")

    cameras = []
    for video, h in heights:
        for i, angle in enumerate(np.linspace(0, 2 * np.pi, 24, endpoint=False)):
            pos = np.array([1.5 * np.cos(angle), h, 1.1 * np.sin(angle)])
            target = np.array([-1.5 * np.cos(angle), h * 0.8, -1.1 * np.sin(angle)])
            rot_m = look_at(pos, target, np.array([0.0, 1.0, 0.0]))
            cameras.append(
                {
                    "name": f"{video}_{i:05d}.jpg",
                    "video": video,
                    "frame_index": i,
                    "time_s": float(i),
                    "position": to_scene(pos).tolist(),
                    "rotation_wxyz": matrix_to_quat((rotation @ rot_m)[None])[
                        0
                    ].tolist(),
                    "camera_id": 1,
                }
            )
    (run / "cameras.json").write_text(
        json.dumps(
            {
                "intrinsics": {
                    "1": {"model": "SIMPLE_RADIAL", "width": 320, "height": 180,
                          "params": [160.0, 160.0, 90.0, 0.0]}
                },
                "cameras": cameras,
            }
        )
    )  # fmt: skip
    return run, {
        "rotation": rotation,
        "metres_per_unit": metres_per_unit,
        "up": up_scene,
        "shift": shift,
    }


# ---- splat files ---------------------------------------------------------------------


@pytest.mark.parametrize("order,comments", [(BRUSH_ORDER, True), (GSPLAT_ORDER, False)])
def test_write_gives_back_the_same_bytes(tmp_path, order, comments):
    splat = make_splat(500, order, comments)
    splat.write(tmp_path / "a.ply")
    again = Splat.read(tmp_path / "a.ply")
    again.write(tmp_path / "b.ply")
    assert (tmp_path / "a.ply").read_bytes() == (tmp_path / "b.ply").read_bytes()
    assert again.properties == tuple(order)
    assert again.sh_degree == 3


def test_subset_and_concat_update_the_vertex_count(tmp_path):
    brush, gsplat = make_splat(100), make_splat(30, GSPLAT_ORDER, False, seed=5)
    joined = brush.subset(np.arange(10)).concat(gsplat)  # joined by property name
    joined.write(tmp_path / "j.ply")
    back = Splat.read(tmp_path / "j.ply")
    assert len(back) == 40 and back.properties == tuple(BRUSH_ORDER)
    assert np.allclose(back.xyz[10:], gsplat.xyz, atol=1e-6)
    assert b"comment Exported from Brush\n" in (tmp_path / "j.ply").read_bytes()


def test_decoded_values():
    splat = make_splat(3)
    splat.data["opacity"] = [0.0, 2.0, -2.0]
    assert np.allclose(splat.opacity, 1 / (1 + np.exp(-np.array([0.0, 2.0, -2.0]))))
    splat.data["scale_0"] = np.log(0.5)
    assert np.allclose(splat.scales[:, 0], 0.5)
    splat.data["f_dc_0"] = 1.0
    assert np.allclose(splat.rgb[:, 0], 0.5 + SH_C0)
    # f_rest is channel-major: f_rest_0 is red's first coefficient, f_rest_15 green's.
    splat.data["f_rest_0"], splat.data["f_rest_15"], splat.data["f_rest_30"] = 1, 2, 3
    assert np.allclose(splat.sh_rest[:, 0], [1, 2, 3])
    rest = splat.sh_rest
    rest[:, 4, 1] = 7.0
    splat.sh_rest = rest
    assert np.allclose(splat.data["f_rest_19"], 7.0)
    # Quaternions are normalised when read (gsplat stores them unnormalised).
    for i, v in enumerate((2.0, 0.0, 0.0, 0.0)):
        splat.data[f"rot_{i}"] = v
    assert np.allclose(splat.quats, [1, 0, 0, 0])


def test_quaternion_matrix_round_trip():
    rng = np.random.default_rng(3)
    q = rng.normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.sign(q[:, :1])
    assert np.allclose(matrix_to_quat(quat_to_matrix(q)), q, atol=1e-9)
    m = quat_to_matrix(q)
    assert np.allclose(m @ m.transpose(0, 2, 1), np.eye(3), atol=1e-9)


# ---- cameras -------------------------------------------------------------------------


def test_projection_centre_and_distortion():
    cam = Camera(
        "a.jpg",
        "v",
        np.zeros(3),
        np.eye(3),
        "SIMPLE_RADIAL",
        200,
        100,
        (100.0, 100.0, 50.0, 0.1),
    )
    uv, z = cam.project(np.array([[0.0, 0.0, 2.0], [0.5, 0.0, 1.0]]))
    assert np.allclose(uv[0], [100, 50]) and np.allclose(z, [2, 1])
    # x/z = 0.5, r^2 = 0.25: distorted by 1 + 0.1 * 0.25.
    assert np.isclose(uv[1, 0], 100 + 100 * 0.5 * 1.025)
    half = cam.scaled(0.5)
    assert (half.width, half.height) == (100, 50)
    assert np.allclose(half.project(np.array([[0.0, 0.0, 2.0]]))[0], [[50, 25]])


# ---- the room's frame ----------------------------------------------------------------


def test_floor_walls_ceiling_and_scale_of_a_box_room(tmp_path):
    run, truth = box_room(tmp_path)
    frame = fit_frame(
        Splat.read(run / "scene.ply"),
        load_cameras(run),
        EditConfig().frame,
        EditConfig().scale,
    )
    up = np.array(frame["up"])
    assert up @ truth["up"] > np.cos(np.radians(1))
    # The floor, not the denser table top 0.75 m above it.
    floor_height = truth["shift"] @ up  # the room's origin is on the floor
    assert (
        abs(frame["floor"]["offset"] - floor_height) < 0.02 / truth["metres_per_unit"]
    )
    assert frame["ceiling"] is not None
    assert len(frame["walls"]) == 4  # the table's sides are not walls
    scale = frame["scale"]
    assert scale["confidence"] == "high"
    assert scale["metres_per_unit"] == pytest.approx(truth["metres_per_unit"], rel=0.03)
    assert scale["ceiling_height_m"] == pytest.approx(2.5, rel=0.05)
    # The floor frame puts the floor at y = 0 and the cameras above it.
    m = np.array(frame["to_metric_floor_frame"])
    middle = [c.position for c in load_cameras(run) if c.video == "middle"]
    heights = (np.array(middle) @ m[:3, :3].T + m[:3, 3])[:, 1]
    assert np.allclose(heights, 1.4, atol=0.05)


def test_unnamed_videos_at_one_height_use_the_ceiling(tmp_path):
    run, truth = box_room(
        tmp_path, heights=(("vid_a", 1.3), ("vid_b", 1.4), ("vid_c", 1.5))
    )
    frame = fit_frame(
        Splat.read(run / "scene.ply"),
        load_cameras(run),
        EditConfig().frame,
        EditConfig().scale,
    )
    scale = frame["scale"]
    assert scale["passes"] == {}  # not taken for bottom/middle/up
    assert scale["confidence"] == "medium" and "ceiling" in scale["source"]
    assert scale["metres_per_unit"] == pytest.approx(truth["metres_per_unit"], rel=0.05)


def test_disagreeing_passes_are_flagged(tmp_path):
    run, _ = box_room(tmp_path, heights=(("bottom", 0.4), ("middle", 1.0), ("up", 2.2)))
    frame = fit_frame(
        Splat.read(run / "scene.ply"),
        load_cameras(run),
        EditConfig().frame,
        EditConfig().scale,
    )
    scale = frame["scale"]
    assert any("disagree" in w for w in scale["warnings"])
    assert "ceiling" in scale["source"]  # falls back to the ceiling


def test_plane_membership_and_preview(tmp_path):
    run, _ = box_room(tmp_path)
    splat = Splat.read(run / "scene.ply")
    cameras = load_cameras(run)
    frame = fit_frame(splat, cameras, EditConfig().frame, EditConfig().scale)
    member = plane_membership(splat.xyz, frame)
    assert (member[:6000] == FLOOR).mean() > 0.95
    assert (member[6000:9000] == CEILING).mean() > 0.95
    walls = member[9000:20000]  # 2 x 2500 + 2 x 3000
    # Strips at the wall's bottom and top are within the floor's/ceiling's band.
    assert (walls >= WALL0).mean() > 0.8
    assert ((walls >= WALL0) | (walls == FLOOR) | (walls == CEILING)).mean() > 0.97
    assert (member[20000:25000] == 0).mean() > 0.95  # the table top
    image = render(splat, cameras[30], width=160)
    assert image.shape == (90, 160, 3)
    assert (image.std(axis=2) < 0.02).mean() > 0.5  # grey Gaussians cover the view
    assert np.abs(image - 0.6).min() < 0.05


def test_cpipe_edit_prepare(tmp_path, capsys):
    run, _ = box_room(tmp_path)
    before = hashlib.sha256((run / "scene.ply").read_bytes()).hexdigest()
    assert main(["edit", "prepare", "--run", str(run), "--views", "2"]) == 0
    frame = json.loads((run / "edits" / "scene_frame.json").read_text())
    assert len(frame["checks"]) == 3  # floor plan + 2 views
    assert all((run / p).is_file() for p in frame["checks"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["edits"]["prepare"]["scale_confidence"] == "high"
    assert "Scale:" in capsys.readouterr().out
    # Up to date: not redone; the run's scene.ply is never written.
    mtime = (run / "edits" / "scene_frame.json").stat().st_mtime_ns
    assert main(["edit", "prepare", "--run", str(run)]) == 0
    assert (run / "edits" / "scene_frame.json").stat().st_mtime_ns == mtime
    assert hashlib.sha256((run / "scene.ply").read_bytes()).hexdigest() == before


def test_prepare_refuses_a_folder_without_results(tmp_path):
    assert main(["edit", "prepare", "--run", str(tmp_path)]) == 2

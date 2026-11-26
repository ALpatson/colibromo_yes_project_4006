"""Scene editing, Phase B (D-029): votes, depth test, objects and ``label``, with a
stand-in segmenter that reads the true classes back from synthetic photos."""

import json

import numpy as np
import pytest
from PIL import Image
from test_edit_frame import box_room

from colibrimo_pipeline.edit.cameras import load_cameras
from colibrimo_pipeline.edit.config import load_edit_config
from colibrimo_pipeline.edit.labels import LABEL_DTYPE, UNKNOWN, label, spread_labels
from colibrimo_pipeline.utils.splat import Splat

pytest.importorskip("scipy")

CLASSES = ["wall", "floor", "ceiling", "table"]
# box_room's Gaussians, in order: floor, ceiling, 4 walls, table top, table sides.
TRUTH = np.concatenate(
    [np.full(6000, 1), np.full(3000, 2), np.full(11000, 0), np.full(6600, 3)]
)


def class_photos(run, truth=TRUTH):
    """Each frame as a PNG whose red channel is the class of the nearest Gaussian
    (255 where nothing is), so the stand-in segmenter knows the truth."""
    xyz = Splat.read(run / "scene.ply").xyz
    (run / "colmap" / "images").mkdir(parents=True)
    offsets = np.array([(dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)])
    for cam in load_cameras(run):
        uv, z = cam.project(xyz)
        u = (np.round(uv[:, 0]).astype(int)[:, None] + offsets[:, 0]).ravel()
        v = (np.round(uv[:, 1]).astype(int)[:, None] + offsets[:, 1]).ravel()
        zz, cls = np.repeat(z, len(offsets)), np.repeat(truth, len(offsets))
        ok = (zz > 0) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
        order = np.nonzero(ok)[0][np.argsort(-zz[ok])]  # nearest written last
        image = np.full((cam.height, cam.width), 255, np.uint8)
        image[v[order], u[order]] = cls[order]
        rgb = np.stack([image, image, image], -1)
        Image.fromarray(rgb).save(run / "colmap" / "images" / cam.name, format="PNG")


def read_classes(image):
    return np.asarray(image)[..., 0].copy()


@pytest.fixture(scope="module")
def labelled(tmp_path_factory):
    run, truth = box_room(tmp_path_factory.mktemp("room"))
    class_photos(run)
    config = load_edit_config(
        {"label": {"classes": CLASSES, "frames": 24, "image_scale": 1.0}}
    )
    summary = label(run, config, views=2, segmenter=read_classes)
    return run, summary, np.load(run / "edits" / "labels.npy"), truth


def test_every_gaussian_gets_its_class(labelled):
    _, _, labels, _ = labelled
    for cls in range(len(CLASSES)):
        mine = labels["cls"][TRUTH == cls]
        assert (mine == cls).mean() > 0.85, CLASSES[cls]
    assert (labels["cls"] == UNKNOWN).mean() < 0.1


def test_the_table_is_one_object_with_its_real_size(labelled):
    _, summary, labels, _ = labelled
    tables = [o for o in summary["objects"] if o["class"] == "table"]
    assert len(tables) == 1
    table = tables[0]
    assert table["unit"] == "m"
    assert sorted(table["size"][:2]) == pytest.approx([1.0, 1.6], abs=0.1)
    assert table["top"] == pytest.approx(0.75, abs=0.05)
    assert not table["touches_floor"]  # its legs are not in the synthetic room
    assert (labels["object"][TRUTH == 3] == table["id"]).mean() > 0.85


def test_outputs_checks_and_manifest(labelled):
    run, summary, _, _ = labelled
    assert all((run / p).is_file() for p in summary["checks"])
    on_disk = json.loads((run / "edits" / "objects.json").read_text())
    assert on_disk["gaussians_per_class"]["floor"] > 5000
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["edits"]["label"]["num_objects"] == len(summary["objects"])
    assert len(list((run / "edits" / "masks").glob("*.npz"))) == 24


def test_transparent_gaussians_take_their_neighbours_label():
    labels = np.zeros(3, LABEL_DTYPE)
    labels["cls"] = [4, UNKNOWN, UNKNOWN]
    labels["confidence"] = [0.9, 0, 0]
    xyz = np.array([[0.0, 0, 0], [0.03, 0, 0], [0.5, 0, 0]])  # metres: near, far
    frame = {"to_metric_floor_frame": np.eye(4).tolist()}
    spread_labels(xyz, labels, frame, load_edit_config().label)
    assert labels["cls"].tolist() == [4, 4, UNKNOWN]
    assert float(labels["confidence"][1]) == pytest.approx(0.9, abs=1e-3)


def test_hidden_gaussians_do_not_vote(labelled):
    """Floor Gaussians under the table are seen only through it: without the
    depth test they would collect "table" votes."""
    _, _, labels, _ = labelled
    assert (labels["cls"][:6000] == 3).mean() < 0.05

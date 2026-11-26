"""Scene editing, Phase C (D-030): recolor on the synthetic box room."""

import hashlib
import json

import numpy as np
import pytest
from test_edit_frame import box_room
from test_edit_labels import CLASSES, class_photos, read_classes

from colibrimo_pipeline.edit.config import load_edit_config
from colibrimo_pipeline.edit.labels import label
from colibrimo_pipeline.edit.ops import parse_colour, recolor, rgb_to_lab
from colibrimo_pipeline.edit.store import EditError
from colibrimo_pipeline.utils.splat import Splat

pytest.importorskip("scipy")

WALLS = slice(9000, 20000)
POSTER = slice(9000, 9300)  # red Gaussians on the first wall


@pytest.fixture(scope="module")
def room(tmp_path_factory):
    run, _ = box_room(tmp_path_factory.mktemp("room"))
    splat = Splat.read(run / "scene.ply")
    rgb = splat.rgb
    rgb[WALLS] = [0.85, 0.82, 0.55]  # yellow paint
    rgb[POSTER] = [0.9, 0.1, 0.1]
    splat.rgb = rgb
    splat.write(run / "scene.ply")
    class_photos(run)
    config = load_edit_config(
        {"label": {"classes": CLASSES, "frames": 24, "image_scale": 1.0}}
    )
    label(run, config, views=1, segmenter=read_classes)
    return run


def test_recolor_paints_the_walls_but_not_what_hangs_on_them(room):
    original = hashlib.sha256((room / "scene.ply").read_bytes()).hexdigest()
    info = recolor(room, "wall", "#9CAF88", name="sage")
    after = Splat.read(room / "edits" / "sage" / "scene.ply")
    lab = rgb_to_lab(after.rgb)
    target = rgb_to_lab(parse_colour("#9CAF88")[None])[0]
    paint = lab[9300:20000]
    assert (np.abs(paint[:, 1:] - target[1:]).max(1) < 1).mean() > 0.9  # its hue
    assert np.allclose(after.rgb[POSTER], [0.9, 0.1, 0.1], atol=0.01)  # untouched
    assert np.allclose(after.rgb[:6000], Splat.read(room / "scene.ply").rgb[:6000])
    assert info["gaussians_changed"] > 9000 and info["previews"]
    assert (
        json.loads((room / "edits" / "sage" / "edit.json").read_text())["op"]
        == "recolor"
    )
    assert hashlib.sha256((room / "scene.ply").read_bytes()).hexdigest() == original


def test_recolor_chains_and_refuses(room):
    recolor(room, "wall", "#9CAF88", name="sage2")
    info = recolor(room, "floor", "#404040", name="dark-floor", source="sage2")
    after = Splat.read(room / "edits" / "dark-floor" / "scene.ply")
    assert info["from"] == "sage2"
    assert rgb_to_lab(after.rgb[:6000])[:, 0].mean() < 35  # dark floor
    assert (
        np.abs(rgb_to_lab(after.rgb[9300:20000])[:, 2]).mean() < 20
    )  # walls stay sage
    with pytest.raises(EditError, match="Unknown target"):
        recolor(room, "sofa", "#FFFFFF")
    with pytest.raises(EditError, match="No table number 5"):
        recolor(room, "table", "#FFFFFF", instance=5)
    with pytest.raises(EditError, match="#RRGGBB"):
        recolor(room, "wall", "green")

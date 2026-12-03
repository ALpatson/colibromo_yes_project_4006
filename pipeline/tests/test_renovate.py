"""Renovation experiment (D-031): Gemini call, view check, preview, every frame, UI.

No test calls Google: the image editor is replaced by a fake that returns the
frame itself ("kept its view") or a shifted copy ("moved the camera").
"""

import base64
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_colab import laptop_run_after_poses
from test_ui import request, server  # noqa: F401 (fixture)

from colibrimo_pipeline import renovate
from colibrimo_pipeline.manifest import Manifest
from colibrimo_pipeline.renovate import RenovationError
from colibrimo_pipeline.ui.jobs import (
    Runner,
    UserError,
    copy_to_viewer,
    read_renovation,
    renovation_image,
)

FRAMES = [f"bottom_{i:05d}.jpg" for i in range(3)] + [
    f"middle_{i:05d}.jpg" for i in range(5)
]


def frame_image(seed: int) -> Image.Image:
    """Random blocks: strong outlines, different for every seed."""
    blocks = np.random.default_rng(seed).integers(0, 255, (9, 16, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize((320, 180), Image.Resampling.NEAREST)


def trained_run(run_dir: Path) -> Path:
    """A trained room: frames, COLMAP model, scene.ply and cameras.json."""
    manifest = laptop_run_after_poses(run_dir)
    images = run_dir / "colmap" / "images"
    for old in images.glob("*.jpg"):
        old.unlink()
    for i, name in enumerate(FRAMES):
        frame_image(i).save(images / name, quality=95)
    for name in ("scene.ply", "cameras.json"):
        (run_dir / name).write_text(name)
    manifest.mark_succeeded("train", {}, {}, 1)
    manifest.mark_succeeded("export", {"scene_ply": run_dir / "scene.ply"}, {}, 1)
    manifest.set_status("succeeded")
    manifest.save()
    return run_dir


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class FakeEditor:
    """Stands in for Gemini: returns the photo (kept view) or a shifted copy."""

    def __init__(self, moved=(), fail_once=()):
        self.moved = set(moved)
        self.fail_once = set(fail_once)
        self.calls = []

    def __call__(self, photo, prompt, reference):
        self.calls.append((photo.name, prompt, reference))
        if photo.name in self.fail_once:
            self.fail_once.discard(photo.name)
            raise RenovationError("Google quota reached (HTTP 429)")
        with Image.open(photo) as image:
            image = image.convert("RGB").resize((400, 225))  # other size, like Gemini
            if photo.name in self.moved:
                image = Image.fromarray(np.roll(np.asarray(image), 60, axis=1))
            return png(image)


@pytest.fixture
def no_colmap(monkeypatch):
    """COLMAP image_deleter replaced: records the dropped names, writes a model."""
    calls = []

    def fake_run(cmd, **kwargs):
        names = Path(cmd[cmd.index("--image_names_path") + 1]).read_text().split()
        calls.append(names)
        out = Path(cmd[cmd.index("--output_path") + 1])
        (out / "images.bin").write_text("without " + " ".join(names))

        class Done:
            returncode, stderr = 0, ""

        return Done()

    monkeypatch.setattr(renovate, "find_tool", lambda name: name)
    monkeypatch.setattr(renovate.subprocess, "run", fake_run)
    return calls


# ---- API key and the Gemini call ---------------------------------------------------------


def test_api_key_from_environment_then_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# keys\nOTHER=1\nGEMINI_API_KEY = 'from-file'\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert renovate.read_api_key([env]) == "from-file"
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert renovate.read_api_key([env]) == "from-env"


def test_api_key_also_read_under_its_old_name(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=old-name\n")
    assert renovate.read_api_key([env]) == "old-name"
    env.write_text("OPENROUTER_API_KEY=old-name\nGEMINI_API_KEY=new-name\n")
    assert renovate.read_api_key([env]) == "new-name"


def test_missing_api_key_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RenovationError, match="GEMINI_API_KEY"):
        renovate.read_api_key([tmp_path / "missing.env"])


def test_gemini_edit_sends_photo_then_reference_and_returns_the_image(tmp_path):
    photo, reference = tmp_path / "photo.jpg", tmp_path / "ref.png"
    frame_image(1).save(photo)
    frame_image(2).save(reference)
    sent = {}

    def post(url, body, headers):
        sent.update(url=url, body=body, headers=headers)
        image = base64.b64encode(b"edited").decode()
        return {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": image}}]}}]
        }

    assert renovate.gemini_edit("k", photo, "paint", reference, post=post) == b"edited"
    assert renovate.PREVIEW_MODEL in sent["url"]
    assert sent["headers"]["x-goog-api-key"] == "k"
    parts = sent["body"]["contents"][0]["parts"]
    assert parts[0] == {"text": "paint"}
    assert parts[2]["inline_data"]["mime_type"] == "image/jpeg"
    assert parts[4]["inline_data"]["mime_type"] == "image/png"


def test_gemini_quota_and_missing_image_errors(tmp_path):
    photo = tmp_path / "photo.jpg"
    frame_image(1).save(photo)

    def quota(url, body, headers):
        raise urllib.error.HTTPError(url, 429, "Too Many", None, io.BytesIO(b"limit"))

    with pytest.raises(RenovationError, match="quota"):
        renovate.gemini_edit("k", photo, "paint", post=quota)
    refused = {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}
    with pytest.raises(RenovationError, match="SAFETY"):
        renovate.gemini_edit("k", photo, "paint", post=lambda *a: refused)


# ---- view check and preview --------------------------------------------------------------


def test_alignment_score_tells_a_moved_view(tmp_path):
    a, same, moved = tmp_path / "a.jpg", tmp_path / "same.png", tmp_path / "moved.png"
    frame_image(3).save(a, quality=95)
    frame_image(3).resize((400, 225)).save(same)
    Image.fromarray(np.roll(np.asarray(frame_image(3)), 60, axis=1)).save(moved)
    assert renovate.alignment_score(a, same) > 0.9
    assert renovate.alignment_score(a, moved) < renovate.MIN_ALIGNMENT


def test_preview_candidates_prefer_the_eye_height_pass(tmp_path):
    run = trained_run(tmp_path / "run")
    candidates = renovate.preview_candidates(run)
    assert candidates[0] == "middle_00002.jpg"  # the middle of the middle pass
    assert all(c.startswith("middle_") for c in candidates)
    assert len(set(candidates)) == len(candidates) == 5


def test_preview_renovates_one_frame_and_starts_over(tmp_path):
    run = trained_run(tmp_path / "run")
    (renovate.after_dir(run) / "old.txt").parent.mkdir(parents=True)
    (renovate.after_dir(run) / "old.txt").write_text("previous renovation")
    edit = FakeEditor()
    status = renovate.make_preview(run, "  white   walls ", edit, "middle_00004.jpg")
    assert status["text"] == "white walls" and status["state"] == "preview"
    assert [c[0] for c in edit.calls] == ["middle_00004.jpg"]
    assert "white walls" in edit.calls[0][1] and edit.calls[0][2] is None
    after = renovate.after_dir(run)
    assert (after / renovate.PREVIEW_FILE).is_file()
    assert not (after / "old.txt").exists()
    with pytest.raises(RenovationError, match="Describe"):
        renovate.make_preview(run, " ", edit)
    with pytest.raises(RenovationError, match="No training frame"):
        renovate.make_preview(run, "white walls", edit, "../manifest.json")


def test_style_preview_uses_the_style_rules_and_the_locked_rules(tmp_path):
    run = trained_run(tmp_path / "run")
    edit = FakeEditor()
    status = renovate.make_preview(run, "blue table", edit, style="scandinavian")
    prompt = edit.calls[0][1]
    assert "Scandinavian style" in prompt and "SAME TYPE" in prompt
    assert "these win over everything else): blue table" in prompt
    assert "do not add or remove anything" in prompt
    assert status["style"] == "scandinavian" and status["text"] == "blue table"
    renovate.make_preview(run, "", edit, style="japandi")  # a style alone is enough
    assert "Japandi" in edit.calls[1][1]
    with pytest.raises(RenovationError, match="Unknown style"):
        renovate.make_preview(run, "x walls", edit, style="baroque")


def test_colour_drift_finds_the_frame_recoloured_unlike_its_neighbours(tmp_path):
    pairs = {}
    for i in range(6):
        original = tmp_path / f"middle_{i:05d}.jpg"
        renovated = tmp_path / f"middle_{i:05d}.png"
        image = np.full((180, 320, 3), (90 + 5 * i, 100, 110), dtype=np.int16)
        Image.fromarray(image.astype(np.uint8)).save(original, quality=95)
        image[..., 2] += 40  # every frame: bluer
        if i == 3:
            image[..., 0] += 90  # this one: also much redder
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(renovated)
        pairs[original.name] = (original, renovated)
    drift = renovate.colour_drift(pairs)
    assert drift["middle_00003.jpg"] > renovate.MAX_COLOUR_DRIFT
    assert max(v for n, v in drift.items() if n != "middle_00003.jpg") < 5


def test_clean_fog_removes_transparent_and_lonely_splats(tmp_path):
    run = tmp_path / "run"
    scene = renovate.after_dir(run) / "scene.ply"
    write_splat(scene, foggy_splat())
    fog = renovate.clean_fog(run)
    assert fog == {"before": 1025, "after": 1000, "transparent": 20, "alone": 5}
    raw = renovate.after_dir(run) / renovate.RAW_SCENE
    assert raw.read_bytes() == splat_ply(foggy_splat())  # the trained file is kept
    columns = foggy_splat()
    kept = {n: np.asarray(v)[:1000] for n, v in columns.items()}
    assert scene.read_bytes() == splat_ply(kept)  # same layout, fewer splats
    assert renovate.clean_fog(run) == fog  # again from the raw file: same result
    assert renovate.read_status(run)["fog"] == fog


# ---- every frame -------------------------------------------------------------------------


def test_renovate_frames_needs_a_preview(tmp_path):
    run = trained_run(tmp_path / "run")
    with pytest.raises(RenovationError, match="preview"):
        renovate.renovate_frames(run, FakeEditor())


def test_renovate_frames_keeps_the_frames_that_kept_their_view(tmp_path, no_colmap):
    run = trained_run(tmp_path / "run")
    renovate.make_preview(run, "white walls", FakeEditor())
    edit = FakeEditor(moved={"bottom_00001.jpg"})
    status = renovate.renovate_frames(run, edit, workers=2, min_frames=3)

    assert sorted(c[0] for c in edit.calls) == FRAMES
    reference = renovate.after_dir(run) / renovate.PREVIEW_FILE
    assert all(c[2] == reference for c in edit.calls)
    assert status["state"] == "renovated"
    assert status["kept"] == 7 and status["rejected"] == ["bottom_00001.jpg"]
    after = renovate.after_dir(run)
    kept = sorted(p.name for p in (after / "colmap" / "images").glob("*.jpg"))
    assert kept == [n for n in FRAMES if n != "bottom_00001.jpg"]
    assert (after / "rejected" / "bottom_00001.jpg").is_file()
    with Image.open(after / "colmap" / "images" / "middle_00000.jpg") as image:
        assert image.size == (320, 180)  # back to the original size
    assert no_colmap == [["bottom_00001.jpg"]]
    # The after folder is a run folder that continues from training.
    manifest = Manifest.load_or_create(after)
    assert manifest.is_step_done("poses")


def test_failed_frames_are_retried_on_resume(tmp_path, no_colmap):
    run = trained_run(tmp_path / "run")
    renovate.make_preview(run, "white walls", FakeEditor())
    edit = FakeEditor(fail_once={"middle_00003.jpg"})
    with pytest.raises(RenovationError, match="1 frame"):
        renovate.renovate_frames(run, edit, min_frames=3)
    assert renovate.read_status(run)["state"] == "failed"
    edit.calls.clear()
    status = renovate.renovate_frames(run, edit, min_frames=3)
    assert [c[0] for c in edit.calls] == ["middle_00003.jpg"]  # only the missing one
    assert status["state"] == "renovated" and status["kept"] == len(FRAMES)
    assert no_colmap == []  # nothing dropped: the model is copied as is


def test_too_few_frames_kept_stops_before_training(tmp_path, no_colmap):
    run = trained_run(tmp_path / "run")
    renovate.make_preview(run, "white walls", FakeEditor())
    with pytest.raises(RenovationError, match="at least 3 .* moved the camera"):
        renovate.renovate_frames(run, FakeEditor(moved=set(FRAMES[:6])), min_frames=3)
    assert renovate.read_status(run)["state"] == "failed"


# ---- UI ----------------------------------------------------------------------------------


class FakeTraining:
    """Stands in for run_pipeline() on the after folder: writes a trained result."""

    def __init__(self):
        self.calls = []

    def __call__(self, videos, run_dir, config, **kwargs):
        self.calls.append((videos, Path(run_dir), kwargs))
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        manifest = Manifest.load_or_create(run_dir)
        manifest.mark_succeeded("train", {}, {}, 1)
        manifest.mark_succeeded("export", {}, {}, 1)
        manifest.set_status("succeeded")
        manifest.save()
        (Path(run_dir) / "cameras.json").write_text("after cameras.json")
        write_splat(Path(run_dir) / "scene.ply", foggy_splat())


def splat_ply(columns: dict) -> bytes:
    """A binary little-endian splat PLY with float properties."""
    names = list(columns)
    count = len(columns[names[0]])
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
    header += "".join(f"property float {n}\n" for n in names) + "end_header\n"
    data = np.stack([np.asarray(columns[n], np.float32) for n in names], axis=1)
    return header.encode() + data.astype("<f4").tobytes()


def write_splat(path: Path, columns: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(splat_ply(columns))


def foggy_splat() -> dict:
    """1000 opaque splats in a 1 m cube, 20 transparent ones among them and 5
    opaque ones floating alone far away."""
    rng = np.random.default_rng(0)
    clumps = np.repeat(rng.uniform(0, 1, (204, 3)), 5, axis=0)  # 5 splats each
    xyz = np.concatenate([clumps, [[5, 5, 5 + i] for i in range(5)]])
    opacity = np.full(len(xyz), 3.0)  # logit: about 0.95
    opacity[1000:1020] = -6.0  # about 0.0025
    return {
        "x": xyz[:, 0],
        "y": xyz[:, 1],
        "z": xyz[:, 2],
        "f_dc_0": np.arange(len(xyz)),
        "opacity": opacity,
    }


def test_runner_preview_then_renovate_then_train(tmp_path, no_colmap):
    trained_run(tmp_path / "runs" / "kitchen")
    training, edit = FakeTraining(), FakeEditor(moved={"bottom_00002.jpg"})
    overrides = {"poses": {"min_registered_frames": 3}}  # the test room is small
    runner = Runner(tmp_path, overrides, run_fn=training, editor=lambda model: edit)
    run = runner.run_dir("kitchen")
    assert read_renovation(run)["state"] is None
    with pytest.raises(UserError, match="preview"):
        runner.renovate("kitchen")

    runner.renovation_preview("kitchen", "blue table", "middle_00001.jpg")
    runner.wait(30)
    state = read_renovation(run)
    assert state["state"] == "preview" and state["preview_ready"]
    assert state["preview_frame"] == "middle_00001.jpg"
    assert state["frame_count"] == len(FRAMES)

    runner.renovate("kitchen")
    runner.wait(30)
    videos, after, kwargs = training.calls[0]
    assert videos is None and after == run / "after"
    assert kwargs == {"from_step": "train"}
    state = read_renovation(run)
    assert state["state"] == "renovated" and state["kept"] == len(FRAMES) - 1
    assert state["training"]["status"] == "succeeded"
    assert state["fog"]["before"] - state["fog"]["after"] == 25  # fog removed


def test_renovation_needs_a_trained_room(tmp_path):
    laptop_run_after_poses(tmp_path / "runs" / "kitchen")  # stopped after COLMAP
    runner = Runner(tmp_path, {}, editor=lambda model: FakeEditor())
    assert read_renovation(runner.run_dir("kitchen")) is None
    with pytest.raises(UserError, match="Train the room first"):
        runner.renovation_preview("kitchen", "white walls")


def test_preview_failure_is_shown_on_the_page(tmp_path):
    trained_run(tmp_path / "runs" / "kitchen")
    edit = FakeEditor(fail_once={"middle_00002.jpg"})
    runner = Runner(tmp_path, {}, editor=lambda model: edit)
    runner.renovation_preview("kitchen", "white walls")
    runner.wait(30)
    state = read_renovation(runner.run_dir("kitchen"))
    assert state["state"] == "failed" and "quota" in state["error"]


def test_renovation_images_are_only_the_runs_own_frames(tmp_path):
    run = trained_run(tmp_path / "run")
    assert (
        renovation_image(run, "before", "middle_00000.jpg").name == "middle_00000.jpg"
    )
    for which, frame in [("before", "../manifest.json"), ("before", ""), ("x", "")]:
        with pytest.raises(UserError):
            renovation_image(run, which, frame)
    with pytest.raises(UserError, match="yet"):
        renovation_image(run, "after")


def test_copy_both_scenes_to_the_viewer(tmp_path):
    run = trained_run(tmp_path / "run")
    viewer = tmp_path / "viewer"
    (viewer / "public").mkdir(parents=True)
    with pytest.raises(UserError, match="renovated scene"):
        copy_to_viewer(run, viewer, "kitchen", after=True)
    FakeTraining()(None, renovate.after_dir(run), None)
    url = copy_to_viewer(run, viewer, "kitchen", after=True)
    assert url.endswith("?run=runs/kitchen&after=runs/kitchen/after")
    copied = viewer / "public" / "runs" / "kitchen" / "after" / "scene.ply"
    assert copied.read_bytes() == splat_ply(foggy_splat())


def test_server_renovation_routes(server):  # noqa: F811
    port, data_dir = server
    trained_run(data_dir / "runs" / "kitchen")
    status, body = request(port, "GET", "/api/state?room=kitchen")
    assert status == 200
    assert json.loads(body)["room"]["renovation"]["frame_count"] == len(FRAMES)
    status, body = request(
        port,
        "GET",
        "/api/renovation-image?room=kitchen&which=before&frame=middle_00000.jpg",
    )
    assert status == 200 and body[:2] == b"\xff\xd8"  # a JPEG
    status, _ = request(
        port, "GET", "/api/renovation-image?room=kitchen&which=before&frame=../x"
    )
    assert status == 400
    status, body = request(
        port, "POST", "/api/renovate", json.dumps({"room": "kitchen"}).encode()
    )
    assert status == 400 and b"preview" in body


def test_phone_preview_then_whole_room(tmp_path, no_colmap):
    """The app's routes: preview a style, see it half before / half after, then
    renovate the whole room; the renovation then shows as one of the afters."""
    import threading

    from test_ui_phone import CODE, call, picture

    from colibrimo_pipeline.ui.phone import PhoneApp, make_phone_server

    trained_run(tmp_path / "runs" / "kitchen")
    models = []

    def editor(model):
        models.append(model)
        return FakeEditor()

    runner = Runner(
        tmp_path,
        {"poses": {"min_registered_frames": 3}},
        run_fn=FakeTraining(),
        editor=editor,
    )
    httpd = make_phone_server(PhoneApp(runner, None, CODE), 0, host="127.0.0.1")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]
    try:
        status, scene = call(port, "GET", "/api/v1/scenes/kitchen/")
        assert scene["renovation"]["state"] is None
        assert scene["renovation"]["frame_count"] == len(FRAMES)
        assert picture(port, "/api/v1/scenes/kitchen/renovation/preview/")[0] == 404
        status, body = call(
            port,
            "POST",
            "/api/v1/scenes/kitchen/renovation/preview/",
            {"style": "baroque"},
        )
        assert status == 400 and "style" in body["error"]

        status, _ = call(
            port,
            "POST",
            "/api/v1/scenes/kitchen/renovation/preview/",
            {"style": "japandi", "text": "blue table"},
        )
        assert status == 202
        runner.wait(30)
        renovation = call(port, "GET", "/api/v1/scenes/kitchen/")[1]["renovation"]
        assert renovation["state"] == "preview" and renovation["preview_ready"]
        assert renovation["name"] == "Japandi + blue table"
        status, image = picture(port, "/api/v1/scenes/kitchen/renovation/preview/")
        assert status == 200

        status, _ = call(port, "POST", "/api/v1/scenes/kitchen/renovation/", {})
        assert status == 202
        runner.wait(30)
        scene = call(port, "GET", "/api/v1/scenes/kitchen/")[1]
        assert scene["renovation"]["state"] == "renovated"
        assert scene["renovation"]["training"]["status"] == "succeeded"
        assert scene["afters"][0]["name"] == "Japandi + blue table"
        assert models == [renovate.PREVIEW_MODEL, renovate.FRAME_MODEL]
    finally:
        httpd.shutdown()
        httpd.server_close()

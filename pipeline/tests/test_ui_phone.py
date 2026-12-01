"""cpipe ui --phone (D-025): the mobile app's API on the local network."""

import http.client
import io
import json
import threading

import pytest
from PIL import Image
from test_ui import FakePipeline, write_manifest

from colibrimo_pipeline.ui.jobs import Runner
from colibrimo_pipeline.ui.phone import (
    CODE_LENGTH,
    MAX_FAILURES,
    PhoneApp,
    job_summary,
    make_phone_server,
    pairing_code,
)

CODE = "ABCD2345"


@pytest.fixture
def phone(tmp_path):
    """The phone API on 127.0.0.1 (tests never open a port to the network)."""
    viewer = tmp_path / "viewer"
    (viewer / "public").mkdir(parents=True)
    fake = FakePipeline()
    app = PhoneApp(Runner(tmp_path / "data", run_fn=fake), viewer, CODE)
    httpd = make_phone_server(app, 0, host="127.0.0.1")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], tmp_path, app
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body=None, code=CODE, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = dict(headers or {})
    if code:
        headers["Authorization"] = f"Bearer {code}"
    if isinstance(body, dict):
        body = json.dumps(body)
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, json.loads(data) if data else None


def test_pairing_code_is_kept_across_restarts(tmp_path):
    code = pairing_code(tmp_path)
    assert len(code) == CODE_LENGTH and code == pairing_code(tmp_path)
    (tmp_path / "phone_code.txt").write_text("bad")
    assert pairing_code(tmp_path) != "bad"


def test_health_needs_no_code_everything_else_does(phone):
    port, _, _ = phone
    assert call(port, "GET", "/api/v1/health/", code=None) == (200, {"status": "ok"})
    assert call(port, "GET", "/api/v1/scenes/", code=None)[0] == 401
    assert call(port, "GET", "/api/v1/scenes/", code="WRONG123")[0] == 401
    assert call(port, "GET", "/api/v1/scenes/", code=CODE.lower()) == (200, [])


def test_too_many_wrong_codes_lock_everyone_out_for_a_while(phone):
    port, _, _ = phone
    for _ in range(MAX_FAILURES):
        call(port, "GET", "/api/v1/scenes/", code="WRONG123")
    status, body = call(port, "GET", "/api/v1/scenes/")
    assert status == 401 and "wait a minute" in body["error"]


def test_local_page_routes_are_not_served(phone):
    port, _, _ = phone
    assert call(port, "GET", "/")[0] == 404
    assert call(port, "GET", "/api/state")[0] == 404
    assert call(port, "POST", "/api/start", body={"room": "x"})[0] == 404


def test_create_upload_start_and_follow_a_scene(phone):
    port, tmp_path, app = phone
    status, scene = call(port, "POST", "/api/v1/scenes/", body={"name": "Living room"})
    assert status == 201 and scene["id"] == "Living_room" and scene["status"] == "none"
    assert call(port, "POST", "/api/v1/scenes/", body={"name": "Living room"})[0] == 400

    status, saved = call(
        port,
        "PUT",
        "/api/v1/scenes/Living_room/videos/IMG_0001.MOV?label=middle",
        body=b"v" * 500,
    )
    assert status == 201 and saved == {"saved": "IMG_0001.mov", "size": 500}

    status, scene = call(port, "GET", "/api/v1/scenes/Living_room/")
    assert scene["videos"] == [{"name": "IMG_0001.mov", "size": 500, "label": "middle"}]
    assert call(port, "GET", "/api/v1/scenes/")[1][0]["heights"] == ["middle"]

    status, job = call(
        port, "POST", "/api/v1/scenes/Living_room/jobs/", body={"preset": "fast"}
    )
    assert status == 202 and job["id"] == "Living_room"
    app.runner.wait(30)
    status, job = call(port, "GET", "/api/v1/jobs/Living_room/")
    assert job["status"] == "succeeded" and job["result"] is not None


def test_upload_refuses_bad_files_and_unknown_scenes(phone):
    port, tmp_path, _ = phone
    call(port, "POST", "/api/v1/scenes/", body={"name": "k"})
    status, body = call(port, "PUT", "/api/v1/scenes/k/videos/run.exe", body=b"x" * 10)
    assert status == 400 and "not a video" in body["error"]
    assert call(port, "PUT", "/api/v1/scenes/nope/videos/a.mp4", body=b"x")[0] == 404
    assert not (tmp_path / "data" / "uploads" / "nope").exists()


def test_job_progress_counts_training_steps(tmp_path):
    runner = Runner(tmp_path, run_fn=FakePipeline())
    write_manifest(
        runner.run_dir("k"),
        {
            "validate": {"status": "succeeded"},
            "extract_frames": {"status": "succeeded"},
            "poses": {"status": "succeeded"},
            "train": {"status": "running"},
        },
    )
    (runner.run_dir("k") / "logs").mkdir()
    (runner.run_dir("k") / "logs" / "train.log").write_text(
        "x INFO  brush_cli] Refine iter 15000, 1000 splats.\n"
    )
    job = job_summary(runner, "k")
    # Not running in this process: shown as stopped, with the progress it reached.
    assert job["status"] == "stopped" and job["progress"] == pytest.approx(3.5 / 5)


def test_failed_and_colab_jobs(tmp_path):
    runner = Runner(tmp_path, run_fn=FakePipeline())
    write_manifest(
        runner.run_dir("a"),
        {"poses": {"status": "failed", "error": "COLMAP placed 10%"}},
        status="failed",
        error="COLMAP placed 10%",
    )
    assert job_summary(runner, "a")["status"] == "failed"
    assert job_summary(runner, "a")["error"] == "COLMAP placed 10%"
    write_manifest(
        runner.run_dir("b"),
        {"poses": {"status": "succeeded"}},
        status="succeeded",
        until="poses",
    )
    assert job_summary(runner, "b")["status"] == "waiting_for_colab"


def test_delete_room_removes_everything_of_it(phone):
    port, tmp_path, app = phone
    runner = app.runner
    call(port, "POST", "/api/v1/scenes/", body={"name": "k"})
    call(port, "PUT", "/api/v1/scenes/k/videos/middle.mp4?label=middle", body=b"v" * 10)
    write_manifest(runner.run_dir("k"), {"export": {"status": "succeeded"}})
    leftovers = [
        runner.uploads_dir / "k" / "middle.mp4",
        runner.run_dir("k") / "manifest.json",
        tmp_path / "viewer" / "public" / "runs" / "k" / "scene.ply",
        runner.colab_dir / "import" / "k" / "scene.ply",
        runner.colab_zip("k"),
    ]
    for path in leftovers[2:]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    (runner.uploads_dir / "other").mkdir()  # another room stays

    assert call(port, "DELETE", "/api/v1/scenes/k/", code=None)[0] == 401
    runner.run_fn.release.clear()  # keep a run of the room going
    call(port, "POST", "/api/v1/scenes/k/jobs/", body={})
    assert call(port, "DELETE", "/api/v1/scenes/k/")[0] == 409
    runner.run_fn.release.set()
    runner.wait(30)
    assert all(p.exists() for p in leftovers)

    assert call(port, "DELETE", "/api/v1/scenes/k/") == (200, {"deleted": "k"})
    assert not any(p.exists() for p in leftovers)
    assert not runner.run_dir("k").exists() and not (runner.uploads_dir / "k").exists()
    assert [s["id"] for s in call(port, "GET", "/api/v1/scenes/")[1]] == ["other"]
    assert call(port, "DELETE", "/api/v1/scenes/k/")[0] == 404
    assert call(port, "DELETE", "/api/v1/scenes/../")[0] in (400, 404)


def test_afters_are_listed_and_opened_next_to_the_room(phone):
    port, tmp_path, _ = phone
    run_dir = tmp_path / "data" / "runs" / "k"
    write_manifest(run_dir, {"export": {"status": "succeeded"}}, status="succeeded")
    (run_dir / "scene.ply").write_bytes(b"b" * 10)
    (run_dir / "cameras.json").write_text("{}")
    (run_dir / "after").mkdir()
    (run_dir / "after" / "scene.ply").write_bytes(b"a" * 5)
    (run_dir / "after" / "renovation.json").write_text('{"text": "white walls"}')
    (run_dir / "edits" / "sage-wall").mkdir(parents=True)
    (run_dir / "edits" / "sage-wall" / "scene.ply").write_bytes(b"e" * 3)
    (run_dir / "edits" / "checks").mkdir()  # not an edit: no scene.ply

    status, scene = call(port, "GET", "/api/v1/scenes/k/")
    assert scene["afters"] == [
        {"id": "after", "name": "white walls", "kind": "renovation", "preview": False},
        {
            "id": "edits/sage-wall",
            "name": "sage wall",
            "kind": "edit",
            "preview": False,
        },
    ]
    status, variant = call(port, "GET", "/api/v1/variants/k/?after=edits%2Fsage-wall")
    assert status == 200 and variant["kind"] == "after" and variant["size_bytes"] == 13
    assert variant["viewer_url"].endswith("?run=runs/k&after=runs/k/edits/sage-wall")
    copied = tmp_path / "viewer" / "public" / "runs" / "k" / "edits" / "sage-wall"
    assert (copied / "scene.ply").read_bytes() == b"e" * 3
    for bad in ("..%2F..%2Fsecret", "edits%2Fchecks", "nope"):
        assert call(port, "GET", f"/api/v1/variants/k/?after={bad}")[0] == 404


def picture(port, path):
    """GET a picture: (status, PIL image or None)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("GET", path, headers={"Authorization": f"Bearer {CODE}"})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    if response.status != 200:
        return response.status, None
    assert response.getheader("Content-Type") == "image/jpeg"
    return 200, Image.open(io.BytesIO(data)).convert("RGB")


def test_thumbnail_and_before_after_pictures(phone):
    port, tmp_path, _ = phone
    run_dir = tmp_path / "data" / "runs" / "k"
    write_manifest(run_dir, {"export": {"status": "succeeded"}}, status="succeeded")
    assert picture(port, "/api/v1/scenes/k/thumbnail/")[0] == 404  # no frames yet
    images = run_dir / "colmap" / "images"
    images.mkdir(parents=True)
    for name in ("bottom_00000.jpg", "middle_00000.jpg", "middle_00001.jpg"):
        Image.new("RGB", (160, 90), "red").save(images / name)
    (run_dir / "scene.ply").write_bytes(b"b")
    # Renovation: its frame (red) and its renovated preview (blue, another size).
    (run_dir / "after").mkdir()
    (run_dir / "after" / "scene.ply").write_bytes(b"a")
    (run_dir / "after" / "renovation.json").write_text(
        '{"text": "blue", "preview": {"frame": "middle_00001.jpg"}}'
    )
    Image.new("RGB", (320, 180), "blue").save(run_dir / "after" / "preview.png")
    # 3D edit: one before|after sheet, two equal panels (red | green).
    edit = run_dir / "edits" / "green"
    (edit / "before_after").mkdir(parents=True)
    (edit / "scene.ply").write_bytes(b"e")
    sheet = Image.new("RGB", (200, 50), "red")
    sheet.paste(Image.new("RGB", (100, 50), "green"), (100, 0))
    sheet.save(edit / "before_after" / "middle_00000.jpg")

    status, scenes = call(port, "GET", "/api/v1/scenes/")
    assert scenes[0]["thumbnail"] is True
    assert all(
        a["preview"] for a in call(port, "GET", "/api/v1/scenes/k/")[1]["afters"]
    )
    status, image = picture(port, "/api/v1/scenes/k/thumbnail/")
    assert status == 200 and image.size == (160, 90)

    for after, right in (("after", (0, 0, 255)), ("edits/green", (0, 128, 0))):
        status, image = picture(port, f"/api/v1/scenes/k/afters/{after}/preview/")
        assert status == 200
        w, h = image.size
        left_px, right_px = image.getpixel((w // 4, h // 2)), image.getpixel(
            (3 * w // 4, h // 2)
        )
        assert max(abs(a - b) for a, b in zip(left_px, (255, 0, 0), strict=True)) < 40
        assert max(abs(a - b) for a, b in zip(right_px, right, strict=True)) < 40
    for bad in ("nope", "edits/missing", "..", "edits/green/../../.."):
        assert picture(port, f"/api/v1/scenes/k/afters/{bad}/preview/")[0] == 404


def test_variant_copies_to_viewer_and_gives_its_address(phone):
    port, tmp_path, _ = phone
    run_dir = tmp_path / "data" / "runs" / "k"
    write_manifest(run_dir, {"export": {"status": "succeeded"}}, status="succeeded")
    (run_dir / "scene.ply").write_bytes(b"p" * 42)
    (run_dir / "cameras.json").write_text("{}")
    status, variant = call(port, "GET", "/api/v1/variants/k/")
    assert status == 200 and variant["size_bytes"] == 42
    assert variant["viewer_url"] == "http://127.0.0.1:5173/?run=runs/k"
    assert (tmp_path / "viewer" / "public" / "runs" / "k" / "scene.ply").is_file()
    status, scenes = call(port, "GET", "/api/v1/scenes/")
    assert [(s["id"], s["ready"]) for s in scenes] == [("k", True)]

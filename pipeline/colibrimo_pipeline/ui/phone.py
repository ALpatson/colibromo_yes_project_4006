"""Phone API of ``cpipe ui --phone``: the laptop stands in for the Step 5 backend (D-025).

The mobile app (``mobile/``) talks to it over the local Wi-Fi. It has the same
``/api/v1/`` paths and shapes as PRD Step 5 where it can, so the app can switch to
the real backend later; the differences (no presigned URLs, a room is a scene and
its only job) are listed in docs/api.md.

Unlike the page's server (127.0.0.1 only), this one listens on the network, so
every route except ``health`` needs the pairing code printed at start-up
(``Authorization: Bearer <code>``). It shares the page's Runner: one run at a time.

Routes::

    GET  /api/v1/health/
    GET  /api/v1/scenes/                    rooms, newest first
    POST /api/v1/scenes/                    {"name"} -> the new scene
    GET  /api/v1/scenes/{id}/               scene, its videos, job and afters
    GET  /api/v1/scenes/{id}/thumbnail/     JPEG: a frame of the room
    GET  /api/v1/scenes/{id}/afters/{after}/preview/   JPEG: one view, half before, half after
    POST /api/v1/scenes/{id}/renovation/preview/  {"style", "text"} -> renovate one view
    GET  /api/v1/scenes/{id}/renovation/preview/  JPEG: that view, half before, half after
    POST /api/v1/scenes/{id}/renovation/          every view like the preview, then train
    PUT  /api/v1/scenes/{id}/videos/{file}?label=bottom|middle|up   raw body
    DELETE /api/v1/scenes/{id}/             the room's videos, run, viewer copy, Colab files
    POST /api/v1/scenes/{id}/jobs/          {"preset"} -> start the room's run
    GET  /api/v1/jobs/{id}/                 status, current step, progress
    GET  /api/v1/variants/{id}/             copies the result to the viewer -> its URL;
                                            ?after=<one of the scene's afters>: both, to compare
"""

from __future__ import annotations

import hmac
import io
import json
import secrets
import shutil
import socket
import threading
import time
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image

from colibrimo_pipeline import renovate
from colibrimo_pipeline.errors import PipelineError
from colibrimo_pipeline.pipeline import STEP_NAMES
from colibrimo_pipeline.ui.jobs import (
    PRESETS,
    Busy,
    Runner,
    UserError,
    clean_room_name,
    clean_video_filename,
    copy_to_viewer,
    list_rooms,
    list_videos,
    read_labels,
    read_progress,
    read_renovation,
    save_upload,
    set_label,
)
from colibrimo_pipeline.ui.server import MAX_UPLOAD_BYTES, JsonHandler

PHONE_HOST = "0.0.0.0"  # the local network: phones on the same Wi-Fi
VIEWER_PORT = (
    5173  # the viewer's dev server (npm run dev, listens on the network); --viewer-port
)
CODE_FILE = "phone_code.txt"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I
CODE_LENGTH = 8
MAX_FAILURES = 10  # wrong codes per minute before every request is refused for a while


class NotFound(Exception):
    """Unknown route (answered with 404)."""


class Unauthorized(Exception):
    """Missing or wrong pairing code (answered with 401)."""


def pairing_code(data_dir: Path) -> str:
    """The code phones must send; kept in data/phone_code.txt across restarts."""
    path = Path(data_dir) / CODE_FILE
    if path.is_file():
        code = path.read_text(encoding="utf-8").strip()
        if len(code) == CODE_LENGTH and all(c in CODE_ALPHABET for c in code):
            return code
    code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code + "\n", encoding="utf-8")
    return code


def lan_address() -> str:
    """This computer's address on the local network (for the start-up message)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(
                ("192.0.2.1", 9)
            )  # no packet is sent; picks the outgoing interface
            return s.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())


# ---- scenes and jobs (room folders seen as PRD Step 5 objects) -----------------------


def job_summary(runner: Runner, room: str) -> dict[str, Any]:
    """The room's run as a Step 5 job: status, current step, progress 0-1."""
    progress = read_progress(runner.run_dir(room))
    running = runner.running and runner.room == room
    error = runner.errors.get(room)
    if progress is None:
        status = "running" if running else ("failed" if error else "none")
        return {
            "id": room,
            "status": status,
            "current_step": None,
            "progress": 0.0,
            "steps": [],
            "error": error,
            "can_continue_partial": False,
            "training": None,
            "result": None,
        }

    steps = progress["steps"]
    current = next((s["name"] for s in steps if s["status"] == "running"), None)
    done = sum(s["status"] == "succeeded" for s in steps)
    brush = progress["brush"]
    if current == "train" and brush and brush.get("total"):
        done += min(brush["step"] / brush["total"], 1.0)
    if running:
        status = "running"
    elif progress["result"]:
        status = "succeeded"
    elif progress["status"] == "failed" or error:
        status = "failed"
    elif progress["until"] == "poses" and progress["poses_done"]:
        status = "waiting_for_colab"  # trained on Colab, then imported on the laptop
    else:
        status = "stopped"  # e.g. cpipe ui was closed during the run
    return {
        "id": room,
        "status": status,
        "current_step": current if running else None,
        "progress": round(done / len(STEP_NAMES), 3),
        "steps": steps,
        "error": progress["error"] or error,
        "can_continue_partial": progress["can_continue_partial"],
        "training": brush,
        "result": progress["result"],
    }


def scene_summary(runner: Runner, room: str) -> dict[str, Any]:
    folder = runner.uploads_dir / room
    run_dir = runner.run_dir(room)
    mtimes = [p.stat().st_mtime for p in (folder, run_dir) if p.exists()]
    job = job_summary(runner, room)
    return {
        "id": room,
        "name": room,
        "updated_at": max(mtimes, default=0.0),
        "videos": len(list_videos(runner.uploads_dir, room)),
        # Heights on the laptop, for the app's three marks per room.
        "heights": sorted(
            {label for label in read_labels(runner.uploads_dir, room).values() if label}
        ),
        "status": job["status"],
        "ready": job["status"] == "succeeded",
        "thumbnail": thumbnail_frame(run_dir) is not None,
    }


# ---- pictures for the app -------------------------------------------------------------


def thumbnail_frame(run_dir: Path) -> Path | None:
    """The room's picture: the middle frame of its eye-height pass (else of all)."""
    frames = sorted((Path(run_dir) / "colmap" / "images").glob("*.jpg"))
    pool = [f for f in frames if f.name.startswith("middle_")] or frames
    return pool[len(pool) // 2] if pool else None


def _jpeg(image: Image.Image, width: int) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((width, width))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=82)
    return out.getvalue()


def thumbnail_jpeg(run_dir: Path) -> bytes | None:
    frame = thumbnail_frame(run_dir)
    if frame is None:
        return None
    with Image.open(frame) as image:
        return _jpeg(image, 720)


def after_preview_jpeg(run_dir: Path, after: str) -> bytes | None:
    """One view of the room, left half as it is, right half renovated: a
    renovation's frame and its preview (cpipe renovate), or the first
    before|after picture of a 3D edit (two equal panels, cpipe edit)."""
    run_dir = Path(run_dir)
    if after == "after":
        frame = _read_json(run_dir / "after" / "renovation.json").get("preview", {})
        before = run_dir / "colmap" / "images" / str(frame.get("frame", ""))
        renovated = run_dir / "after" / "preview.png"
        if not (before.is_file() and renovated.is_file()):
            return None
        with Image.open(before) as b, Image.open(renovated) as a:
            left, right = b.convert("RGB"), a.convert("RGB").resize(b.size)
    else:
        sheets = sorted((run_dir / after / "before_after").glob("*.jpg"))
        if not sheets:
            return None
        with Image.open(sheets[0]) as sheet:
            half = sheet.width // 2
            left = sheet.crop((0, 0, half, sheet.height)).convert("RGB")
            right = sheet.crop((half, 0, 2 * half, sheet.height)).convert("RGB")
    width, height = left.size
    left.paste(right.crop((width // 2, 0, width, height)), (width // 2, 0))
    return _jpeg(left, 960)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def room_afters(run_dir: Path) -> list[dict[str, Any]]:
    """The room's "after" versions, each a splat in the same coordinates as its
    scene.ply: the renovation (``after/``, cpipe renovate, D-031) and 3D edits
    (``edits/<name>/``, cpipe edit, D-030). ``id`` is the folder in the run."""
    run_dir = Path(run_dir)
    afters = []
    if (run_dir / "after" / "scene.ply").is_file():
        afters.append(
            {"id": "after", "name": renovation_name(run_dir), "kind": "renovation"}
        )
    for folder in sorted((run_dir / "edits").glob("*/scene.ply")):
        name = _read_json(folder.parent / "edit.json").get("name") or folder.parent.name
        afters.append(
            {
                "id": f"edits/{folder.parent.name}",
                "name": str(name).replace("_", " ").replace("-", " "),
                "kind": "edit",
            }
        )
    for after in afters:  # whether the app can ask for its before/after picture
        after["preview"] = (
            (run_dir / "after" / "preview.png").is_file()
            if after["id"] == "after"
            else any((run_dir / after["id"] / "before_after").glob("*.jpg"))
        )
    return afters


def renovation_name(run_dir: Path) -> str:
    """'Scandinavian + blue table', 'white walls', or 'Renovation'."""
    status = _read_json(Path(run_dir) / "after" / "renovation.json")
    style = renovate.STYLES.get(str(status.get("style")))
    parts = [p for p in (style, status.get("text")) if p]
    return " + ".join(parts) or "Renovation"


def renovation_summary(runner: Runner, room: str) -> dict[str, Any] | None:
    """The room's renovation for the app (None until the room is trained):
    ``state`` previewing | preview | renovating | renovated | failed, frame
    counts, and ``task`` "preview" or "renovate" while the laptop works on it."""
    run_dir = runner.run_dir(room)
    info = read_renovation(run_dir)
    if info is None:
        return None
    training = info["training"]
    task = runner.task if runner.running and runner.room == room else None
    if (
        training is None
        and task is None
        and (run_dir / "after" / "scene.ply").is_file()
    ):
        training = {"status": "succeeded", "brush": None}  # e.g. trained elsewhere
    return {
        "state": info["state"],
        "name": renovation_name(run_dir) if info["state"] else None,
        "style": info["style"],
        "text": info["text"],
        "error": info["error"],
        "preview_ready": info["preview_ready"],
        "preview_at": info["preview_at"],  # changes with every new preview
        "frame_count": info["frame_count"],
        "done": info["done"],
        "total": info["total"],
        "kept": info["kept"],
        "task": task,
        "training": (
            {"status": training["status"], "brush": training["brush"]}
            if training
            else None
        ),
    }


def delete_room(runner: Runner, viewer_dir: Path | None, room: str) -> None:
    """Delete everything of a room on this computer: its uploaded videos, its run
    folder (frames, COLMAP, splat, renovation), its copy in the viewer and its
    Colab zip and import files. Refused while the room is running."""
    if runner.running and runner.room == room:
        raise Busy(f"'{room}' is running; wait until it has finished.")
    folders = [
        runner.uploads_dir / room,
        runner.run_dir(room),
        runner.colab_dir / "import" / room,
    ]
    if viewer_dir is not None:
        folders.append(Path(viewer_dir) / "public" / "runs" / room)
    for folder in folders:
        shutil.rmtree(folder, ignore_errors=True)
    runner.colab_zip(room).unlink(missing_ok=True)
    runner.errors.pop(room, None)


# ---- HTTP -----------------------------------------------------------------------------


class PhoneApp:
    """State shared by the phone API's requests."""

    def __init__(
        self,
        runner: Runner,
        viewer_dir: Path | None,
        code: str,
        viewer_port: int = VIEWER_PORT,
    ):
        self.runner = runner
        self.viewer_dir = viewer_dir
        self.code = code
        self.viewer_port = viewer_port
        self._failures: list[float] = []
        self._lock = threading.Lock()

    def check_code(self, header: str | None) -> None:
        with self._lock:
            now = time.monotonic()
            self._failures = [t for t in self._failures if now - t < 60]
            if len(self._failures) >= MAX_FAILURES:
                raise Unauthorized("Too many wrong codes; wait a minute.")
            sent = (header or "").removeprefix("Bearer ").strip().upper()
            if not hmac.compare_digest(sent.encode(), self.code.encode()):
                self._failures.append(now)
                raise Unauthorized("Wrong or missing pairing code.")


class PhoneHandler(JsonHandler):
    app: PhoneApp  # set by make_phone_server

    def _route(self) -> list[str]:
        """'/api/v1/scenes/x/' -> ['scenes', 'x']; NotFound outside /api/v1/."""
        parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
        if parts[:2] != ["api", "v1"]:
            raise NotFound
        return parts[2:]

    def _handle(self, action, needs_code: bool = True) -> None:
        try:
            if needs_code:
                self.app.check_code(self.headers.get("Authorization"))
            action()
        except Unauthorized as exc:
            self._discard_body()  # checked before anything is read
            self._error(str(exc), HTTPStatus.UNAUTHORIZED)
        except NotFound:
            self._error("Not found.", HTTPStatus.NOT_FOUND)
        except Busy as exc:
            self._error(str(exc), HTTPStatus.CONFLICT)
        except PipelineError as exc:  # UserError, ConfigError, ...
            self._error(str(exc))

    def _existing_room(self, name: str) -> str:
        room = clean_room_name(name)
        if room not in list_rooms(self.app.runner.data_dir):
            raise NotFound
        return room

    def do_GET(self) -> None:  # noqa: N802 (stdlib name)
        try:
            route = self._route()
        except NotFound:
            route = None
        if route == ["health"]:
            self._handle(lambda: self._json({"status": "ok"}), needs_code=False)
            return

        def action():
            runner = self.app.runner
            if route == ["scenes"]:
                scenes = [scene_summary(runner, r) for r in list_rooms(runner.data_dir)]
                scenes.sort(key=lambda s: s["updated_at"], reverse=True)
                self._json(scenes)
            elif (
                route
                and len(route) == 3
                and route[0] == "scenes"
                and route[2] == "thumbnail"
            ):
                room = self._existing_room(route[1])
                self._picture(thumbnail_jpeg(runner.run_dir(room)))
            elif (
                route
                and len(route) >= 5
                and route[0] == "scenes"
                and route[2] == "afters"
            ):
                # /scenes/{id}/afters/{after id, may contain "/"}/preview/
                room = self._existing_room(route[1])
                after, last = "/".join(route[3:-1]), route[-1]
                run_dir = runner.run_dir(room)
                if last != "preview" or after not in {
                    a["id"] for a in room_afters(run_dir)
                }:
                    raise NotFound
                self._picture(after_preview_jpeg(run_dir, after))
            elif (
                route
                and route[0] == "scenes"
                and route[2:] == ["renovation", "preview"]
            ):
                room = self._existing_room(route[1])
                self._picture(after_preview_jpeg(runner.run_dir(room), "after"))
            elif route and len(route) == 2 and route[0] == "scenes":
                room = self._existing_room(route[1])
                labels = read_labels(runner.uploads_dir, room)
                scene = scene_summary(runner, room)
                scene["videos"] = [
                    {
                        "name": v.name,
                        "size": v.stat().st_size,
                        "label": labels.get(v.name, ""),
                    }
                    for v in list_videos(runner.uploads_dir, room)
                ]
                scene["job"] = job_summary(runner, room)
                scene["afters"] = room_afters(runner.run_dir(room))
                scene["renovation"] = renovation_summary(runner, room)
                self._json(scene)
            elif route and len(route) == 2 and route[0] == "jobs":
                self._json(job_summary(runner, self._existing_room(route[1])))
            elif route and len(route) == 2 and route[0] == "variants":
                self._json(self._variant(self._existing_room(route[1])))
            else:
                raise NotFound

        self._handle(action)

    def _picture(self, jpeg: bytes | None) -> None:
        if jpeg is None:
            raise NotFound
        self._send(HTTPStatus.OK, jpeg, "image/jpeg")

    def _variant(self, room: str) -> dict[str, Any]:
        """The room's splat, copied into the viewer; its URL on this computer's
        network address (the one the phone reached us on). With ``?after=<id>``
        (one of the room's afters) the viewer gets that version too, to switch."""
        if self.app.viewer_dir is None:
            raise UserError("No viewer folder configured (cpipe ui --viewer DIR).")
        run_dir = self.app.runner.run_dir(room)
        copy_to_viewer(run_dir, self.app.viewer_dir, room)
        address = self.connection.getsockname()[0]
        url = f"http://{address}:{self.app.viewer_port}/?run=runs/{room}"
        size = (run_dir / "scene.ply").stat().st_size
        after = self._query().get("after")
        if after:
            # Only the room's own afters: the id never becomes an arbitrary path.
            if after not in {a["id"] for a in room_afters(run_dir)}:
                raise NotFound
            target = Path(self.app.viewer_dir) / "public" / "runs" / room / after
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run_dir / after / "scene.ply", target / "scene.ply")
            url += f"&after=runs/{room}/{after}"
            size += (target / "scene.ply").stat().st_size
        return {
            "id": room,
            "kind": "after" if after else "before",
            "viewer_url": url,
            "size_bytes": size,
        }

    def do_POST(self) -> None:  # noqa: N802
        def action():
            body = self._body_json()  # read first, so any error reply arrives
            route = self._route()
            runner = self.app.runner
            if route == ["scenes"]:
                room = clean_room_name(str(body.get("name", "")))
                if room in list_rooms(runner.data_dir):
                    raise UserError(f"A room called '{room}' already exists.")
                (runner.uploads_dir / room).mkdir(parents=True)
                self._json(scene_summary(runner, room), HTTPStatus.CREATED)
            elif len(route) == 3 and route[0] == "scenes" and route[2] == "jobs":
                room = self._existing_room(route[1])
                preset = str(body.get("preset", "balanced"))
                if preset not in PRESETS:
                    raise UserError(f"Unknown preset '{preset}': use one of {PRESETS}.")
                runner.start(room, preset)
                self._json(job_summary(runner, room), HTTPStatus.ACCEPTED)
            elif route[:1] == ["scenes"] and route[2:] in (
                ["renovation", "preview"],
                ["renovation"],
            ):
                room = self._existing_room(route[1])
                if route[-1] == "preview":
                    runner.renovation_preview(
                        room,
                        str(body.get("text", "")),
                        None,
                        str(body.get("style") or "") or None,
                    )
                else:
                    runner.renovate(room)
                self._json(renovation_summary(runner, room), HTTPStatus.ACCEPTED)
            else:
                raise NotFound

        self._handle(action)

    def do_DELETE(self) -> None:  # noqa: N802
        def action():
            route = self._route()
            if not (len(route) == 2 and route[0] == "scenes"):
                raise NotFound
            room = self._existing_room(route[1])
            delete_room(self.app.runner, self.app.viewer_dir, room)
            self._json({"deleted": room})

        self._handle(action)

    def do_PUT(self) -> None:  # noqa: N802
        def action():
            body_read = False
            try:
                route = self._route()
                if not (
                    len(route) == 4 and route[0] == "scenes" and route[2] == "videos"
                ):
                    raise NotFound
                room = self._existing_room(route[1])
                file = clean_video_filename(route[3])
                label = self._query().get("label", "")
                length = int(self.headers.get("Content-Length") or -1)
                if length < 0 or length > MAX_UPLOAD_BYTES:
                    raise UserError("Missing or too large Content-Length.")
                runner = self.app.runner
                if runner.running and runner.room == room:
                    raise Busy(f"'{room}' is running; wait until it has finished.")
                body_read = True
                path = save_upload(runner.uploads_dir, room, file, self.rfile, length)
            except (NotFound, PipelineError):
                if not body_read:
                    self._discard_body()
                raise
            if label:
                set_label(runner.uploads_dir, room, path.name, label)
            self._json(
                {"saved": path.name, "size": path.stat().st_size}, HTTPStatus.CREATED
            )

        self._handle(action)


def make_phone_server(
    app: PhoneApp, port: int, host: str = PHONE_HOST
) -> ThreadingHTTPServer:
    handler = type("BoundPhoneHandler", (PhoneHandler,), {"app": app})
    return ThreadingHTTPServer((host, port), handler)

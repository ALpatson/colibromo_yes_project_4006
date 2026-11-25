"""Where editing keeps its files, and how it skips work that is already done.

Everything goes under ``<run>/edits/``::

    scene_frame.json        Phase A: up, floor, walls, ceiling, scale (prepare)
    checks/<stage>/         check images (renders, floor plan)
    <name>/scene.ply        an edited room (Phase C), with edit.json

The run's own ``scene.ply`` is only read. The manifest gets an ``edits`` section
listing what was prepared (paths relative to the run folder).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from colibrimo_pipeline.errors import PipelineError
from colibrimo_pipeline.manifest import Manifest, now_iso

EDITS_DIR = "edits"


class EditError(PipelineError):
    """An edit cannot be done (shown as is)."""


def edits_dir(run_dir: Path) -> Path:
    return Path(run_dir) / EDITS_DIR


def require_run(run_dir: Path) -> None:
    missing = [
        n for n in ("scene.ply", "cameras.json") if not (Path(run_dir) / n).is_file()
    ]
    if missing:
        raise EditError(f"{run_dir} has no {' or '.join(missing)}: not a finished run.")


def fingerprint(run_dir: Path, settings: dict[str, Any]) -> str:
    """Changes when scene.ply, cameras.json or the settings change."""
    h = hashlib.sha256()
    for name in ("scene.ply", "cameras.json"):
        stat = (Path(run_dir) / name).stat()
        h.update(f"{name}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()[:16]


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def record(run_dir: Path, stage: str, info: dict[str, Any]) -> None:
    """Note an editing stage in the run's manifest (``edits.<stage>``)."""
    manifest = Manifest.load_or_create(run_dir)
    manifest.data.setdefault("edits", {})[stage] = {"at": now_iso(), **info}
    manifest.save()

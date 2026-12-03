# API reference

> The Step 5 backend (Django + DRF, prefix `/api/v1/`, OpenAPI at `/api/schema/`) is not written yet; its planned endpoints are in PRD §8, Step 5, R5.2. Until then the mobile app talks to the laptop's stand-in below (D-025).

## Laptop stand-in: `cpipe ui --phone`

```bash
cpipe ui --phone            # page on 127.0.0.1:8765, phone API on the network, port 8766
```

It prints the laptop's address and the **pairing code** (kept in `data/phone_code.txt`). Every route except `health` needs `Authorization: Bearer <code>`; ten wrong codes in a minute lock everyone out for that minute. A scene is a room folder (`data/uploads/<room>/`, `data/runs/<room>/`); its id is the room name, and its job has the same id.

| Method | Path | Step 5 (R5.2) | What it does |
|---|---|---|---|
| GET | `/api/v1/health/` | same | `{"status": "ok"}`, no code needed |
| GET | `/api/v1/scenes/` | same | rooms, newest first: `id`, `name`, `videos`, `heights` (labels on the laptop), `status`, `ready` |
| POST | `/api/v1/scenes/` | same | `{"name"}` → the new scene (201); 400 if the name is taken or invalid |
| GET | `/api/v1/scenes/{id}/` | same | the scene, its `videos` (`name`, `size`, `label`), `job`, `renovation` (`state` previewing/preview/renovating/renovated/failed, `name`, `done`/`total` views, `task` while the laptop works on it, `training`) and `afters` (renovated versions: `id`, `name`, `kind` "renovation" from `runs/<room>/after/` or "edit" from `runs/<room>/edits/<name>/`) |
| POST | `/api/v1/scenes/{id}/renovation/preview/` | none yet | `{"style": "japandi"\|"scandinavian"\|"modern_minimalist"\|null, "text"}` → renovates one view with Gemini (202; D-032), replacing the room's renovation; 400 without a style or text, or without a Gemini key |
| GET | `/api/v1/scenes/{id}/renovation/preview/` | none yet | JPEG (960 px): that view, left half before, right half after; 404 before a preview exists |
| POST | `/api/v1/scenes/{id}/renovation/` | none yet | after a preview: renovates every view like it, then trains and cleans the renovated room (202); 409 while something runs |
| GET | `/api/v1/scenes/{id}/thumbnail/` | a thumbnail URL on the scene | JPEG (720 px): the middle frame of the eye-height pass; 404 before frames exist. The list's `thumbnail` says whether there is one |
| GET | `/api/v1/scenes/{id}/afters/{after}/preview/` | none yet | JPEG (960 px): one view, left half before, right half after (a renovation's frame and preview, or the first `before_after` sheet of a 3D edit); 404 unless `{after}` is one of the scene's afters with `preview` true |
| DELETE | `/api/v1/scenes/{id}/` | same | deletes the room on the laptop: videos, run folder, viewer copy, Colab files → `{"deleted"}`; 409 while it runs |
| PUT | `/api/v1/scenes/{id}/videos/{file}?label=bottom\|middle\|up` | presigned upload + `complete` | the video as the raw body (up to 8 GB) |
| POST | `/api/v1/scenes/{id}/jobs/` | `complete` enqueues the job | `{"preset": "fast"\|"balanced"\|"quality"}` → starts the room's run (202); 409 if a run is going |
| GET | `/api/v1/jobs/{id}/` | same | `status`, `current_step`, `progress` (0-1), `steps`, `error`, `training` (Brush step/splats) |
| GET | `/api/v1/variants/{id}/` | same | copies the splat into the viewer; `viewer_url` on the laptop, `size_bytes`. `?after=<id>` (one of the scene's `afters`): that version too, `viewer_url` with `&after=`, `kind` "after"; 404 for anything else |

Job `status`: `none` (never run), `running`, `succeeded`, `failed`, `waiting_for_colab` (stopped after COLMAP to train on Colab, D-020), `stopped` (e.g. `cpipe ui` was closed during the run). Not available yet: `POST /jobs/{id}/cancel/`.

```bash
curl -H "Authorization: Bearer ABCD2345" http://192.168.1.20:8766/api/v1/scenes/
```

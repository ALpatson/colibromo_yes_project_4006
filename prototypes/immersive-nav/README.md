# Immersive navigation prototype (gyroscope, room relocalisation, ARCore walking)

Standalone prototype, built and tested outside the main viewer. It is **not wired into
`viewer/` or `mobile/` yet**: this folder shows what works so the team can try it and
review it before it is integrated step by step (see "Integration plan" below).

## What it does

| Feature | How | Tested on |
| --- | --- | --- |
| **Look around with the phone** (no joystick) | Browser `deviceorientation` (gyroscope) drives the camera; finger held on the screen moves forward | Android (Chrome) |
| **"Are you in the right room?" + start pose aligned with reality** | The page takes a photo with the rear camera and sends it to a local server. The server matches it against the room's COLMAP model (SIFT descriptors from `database.db` + 3D points from `points3D.bin`), then solves the phone pose with PnP + RANSAC. Fewer than 30 inliers = wrong room. The start position and heading are set from that pose, then the gyroscope takes over | Android (Chrome) |
| **Walking mode** (real steps move the view) | WebXR `immersive-ar` (ARCore), the room is scaled around the user | Android (Chrome) only |
| **PC mode** | Mouse to look, ZQSD/WASD to walk, walls block the camera | Windows, Chrome |

Measured on our test room (Brush splat, 900 COLMAP images, 70,696 3D points):

| Photo | Candidate matches | Inliers | Result |
| --- | --- | --- | --- |
| In the room, facing the fridge | 167 | 74 | right room, position inside the 4 walls, height ~1.36 m |
| Another room | 572 | 0 | wrong room |

Localisation takes about **0.3 s** on a laptop once the map is loaded.

## Files

| File | Role |
| --- | --- |
| `web/index.html` | The viewer page: three.js + Spark (from a CDN), PC / gyroscope / walking modes, "Locate me" button |
| `scripts/serveur.py` | Flask server on port 8000: serves `web/`, `POST /api/localiser` (photo in, pose out). HTTPS when a certificate exists |
| `scripts/relocalisation.py` | Relocalisation module used by the server (map loaded once, tries several camera fields of view and keeps the best) |
| `scripts/preparer_carte.py` | Builds the relocalisation map `carte_relocalisation.npz` from the COLMAP `database.db` + `sparse/` model |
| `scripts/localiser_photo.py` | Command-line test: locate one photo |
| `scripts/construire_entites.py` | Detects walls / floor with RANSAC planes and writes `entites.json` (used for walls and checks) |
| `scripts/alleger_splat.py` | Light splat for phones: keeps the 250k most important Gaussians, drops `f_rest` (65 MB -> 14 MB) |
| `scripts/creer_certificat.py` | Self-signed HTTPS certificate (iPhone Safari needs HTTPS for the gyroscope and the camera) |
| `requirements.txt` | Python packages |

**No room data is in this folder** (splats, COLMAP database, map, photos, certificate):
they are personal data and are kept in `data/` (gitignored).

## Run it

Python 3.11, from the folder that contains `scripts/`, `web/` and `data/`:

```powershell
pip install -r requirements.txt

# 1. Room data (not in git): put the room's files here
#    data/work/colmap_plus/database.db + sparse/   (COLMAP model of the room)
#    web/splats/colibrimo_splat_v3.ply             (the splat, same coordinates as COLMAP: Brush)
python scripts/construire_entites.py     # -> data/work/entites.json (copy it to web/entites.json)
python scripts/alleger_splat.py          # -> web/splats/colibrimo_splat_mobile.ply
python scripts/preparer_carte.py         # -> data/work/carte_relocalisation.npz

# 2. Optional, for iPhone (HTTPS)
python scripts/creer_certificat.py       # -> data/work/certificat/ (cle.pem is secret, never commit it)

# 3. Start
python scripts/serveur.py
```

Open `https://<laptop address>:8000` on the phone (accept the certificate warning once),
then **Gyroscope mode** -> allow camera -> aim at the room -> **Locate me**.
Without the certificate the server runs in HTTP; on Android, Chrome then needs
`chrome://flags` -> "Insecure origins treated as secure" for the sensors and camera.

Test one photo without the phone:

```powershell
python scripts/localiser_photo.py data/input/photos_test/frigo.jpg
curl.exe -F "photo=@data/input/photos_test/frigo.jpg" https://localhost:8000/api/localiser -k
```

Network: the phone and the laptop must see each other (home Wi-Fi or the phone's hotspot;
school Wi-Fi isolates devices). Windows Firewall must allow inbound TCP 8000.

## Known limitations

- **Room-specific constants** in `web/index.html` (floor height, eye height, start point) and
  hard-coded `data/work/...` paths in the scripts. To be replaced by the run's files
  (`cameras.json`, `scene_frame.json`) when integrated.
- **Coordinates:** the map is in COLMAP coordinates, which match the splat for **Brush**
  runs. gsplat runs need the pipeline's transform (`cameras.json`).
- **Field of view of the phone camera is unknown in the browser:** the server tries
  35-75 degrees and keeps the pose with the most inliers. A photo of a screen gives a
  wrong distance (the image is smaller than the real room).
- **Walking mode:** WebXR AR works in Chrome on Android only. iPhone Safari has no WebXR,
  and the app's WebView / Expo Go cannot reach ARKit or ARCore: walking inside the app
  needs a development build (see decision D-026).
- **Not yet tested on iPhone.**
- Self-signed HTTPS shows a warning once per phone (tests only; production uses a real
  domain and certificate, and the app reads sensors natively).

## Integration plan (next pull requests)

1. `viewer/src/gyro.ts`: gyroscope look mode in the existing first-person controls (+ vitest).
2. App -> viewer messages: the app reads the gyroscope with `expo-sensors` and sends it to the
   WebView (no HTTPS needed), completing the commands of `docs/viewer.md`.
3. Relocalisation in the pipeline (`cpipe relocalize prepare`, map from the run's COLMAP files)
   and an endpoint in the phone API; "Locate me" in the app with `expo-camera`.
4. Walking mode (WebXR on Android, metric scale from `scene_frame.json`); ARKit/ARCore in the
   app only after a team decision on a development build.
5. Docs: `docs/decisions.md`, `viewer/README.md`, `docs/viewer.md`, `CHANGELOG.md`.

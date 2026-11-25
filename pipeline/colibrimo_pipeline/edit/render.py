"""Rough CPU previews of a splat from a filmed camera (no GPU, numpy only).

Each Gaussian is drawn with its projected 2D shape (the usual EWA ellipse of
3D Gaussian Splatting, without lens distortion), its colour from the degree-0 SH
(no view-dependent colour) and its opacity. A depth buffer of the opaque
Gaussians hides what is behind them, and the rest is blended with weights.
Big Gaussians (plain walls) are drawn into coarser layers that are enlarged and
composited nearest first. Good enough to compare a room before and after an
edit; the viewer's snapshot mode (``?snap=<frame>``) renders the real splat for
nicer checks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from colibrimo_pipeline.edit.cameras import Camera
from colibrimo_pipeline.utils.splat import Splat

MAX_RADIUS = 8  # pixels per layer; layer k draws at 1/2^k resolution
LEVELS = 5  # so footprints up to 128 pixels across at preview size
BACKGROUND = np.array([0.08, 0.08, 0.09])


def _offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(r, r)
    keep = dx * dx + dy * dy <= (radius + 0.5) ** 2
    return dx[keep].astype(np.float64), dy[keep].astype(np.float64)


def _conics(splat: Splat, index: np.ndarray, cam: Camera, z: np.ndarray) -> np.ndarray:
    """Projected 2D covariance (a, b, c) = [[a, b], [b, c]] in pixels, N x 3."""
    rot = splat.subset(index).rotation_matrices()
    s2 = splat.scales[index] ** 2
    cov = np.einsum("nij,nj,nkj->nik", rot, s2, rot)  # world
    w2c = cam.world_from_camera.T
    cov = w2c @ cov @ w2c.T
    t = (splat.xyz[index] - cam.position) @ cam.world_from_camera
    f = cam.focal
    zz = np.maximum(z, 1e-6)
    j = np.zeros((len(index), 2, 3))
    j[:, 0, 0] = f / zz
    j[:, 1, 1] = f / zz
    j[:, 0, 2] = -f * t[:, 0] / zz**2
    j[:, 1, 2] = -f * t[:, 1] / zz**2
    cov2 = j @ cov @ j.transpose(0, 2, 1)
    return np.stack([cov2[:, 0, 0] + 0.3, cov2[:, 0, 1], cov2[:, 1, 1] + 0.3], 1)


def render(
    splat: Splat,
    camera: Camera,
    width: int = 640,
    max_points: int = 1_500_000,
    colors: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Image (H x W x 3, float 0-1) of the splat seen from ``camera``.

    ``colors`` (N x 3, 0-1) replaces the splat's own colours (e.g. by label).
    Above ``max_points`` Gaussians, a random subset is drawn (bigger rooms).
    """
    cam = camera.scaled(width / camera.width)
    w, h = cam.width, cam.height
    rgb = np.clip(splat.rgb if colors is None else colors, 0, 1)
    alpha = splat.opacity

    keep = np.arange(len(splat))
    if len(keep) > max_points:
        keep = np.sort(
            np.random.default_rng(seed).choice(len(splat), max_points, False)
        )
    keep = keep[alpha[keep] > 0.02]
    uv, z = cam.project(splat.xyz[keep])
    front = z > 0.05 * np.median(np.abs(z))
    keep, uv, z = keep[front], uv[front], z[front]
    conic = _conics(splat, keep, cam, z)
    half = (conic[:, 0] + conic[:, 2]) / 2
    lam = half + np.sqrt(((conic[:, 0] - conic[:, 2]) / 2) ** 2 + conic[:, 1] ** 2)
    radius = 3 * np.sqrt(lam)
    biggest = MAX_RADIUS * 2 ** (LEVELS - 1)
    inside = (
        (radius < biggest)  # bigger: a Gaussian around or very near the camera
        & (uv[:, 0] > -radius)
        & (uv[:, 0] < w + radius)
        & (uv[:, 1] > -radius)
        & (uv[:, 1] < h + radius)
    )
    keep, uv, z, conic, radius = (
        keep[inside],
        uv[inside],
        z[inside],
        conic[inside],
        radius[inside],
    )
    a, c = alpha[keep], rgb[keep]

    level = np.clip(np.ceil(np.log2(np.maximum(radius / MAX_RADIUS, 1))), 0, LEVELS - 1)
    colours, alphas, depths = [], [], []
    for lv in range(LEVELS):
        sel = level == lv
        if not sel.any():
            continue
        f = 2**lv
        wl, hl = -(-w // f), -(-h // f)
        col, wgt, dep = _accumulate(
            uv[sel] / f,
            z[sel],
            conic[sel] / (f * f),
            radius[sel] / f,
            a[sel],
            c[sel],
            wl,
            hl,
        )
        colours.append(np.stack([_enlarge(col[..., k], f, w, h) for k in range(3)], -1))
        alphas.append(_enlarge(np.clip(wgt, 0, 1), f, w, h))
        depths.append(
            np.where(wgt > 1e-6, dep, np.inf).repeat(f, 0).repeat(f, 1)[:h, :w]
        )
    image = np.zeros((h, w, 3))
    remaining = np.ones((h, w))
    if colours:
        order = np.argsort(np.stack(depths), axis=0)
        stacked_c, stacked_a = np.stack(colours), np.stack(alphas)
        for k in range(len(colours)):
            layer = order[k]
            al = np.take_along_axis(stacked_a, layer[None], 0)[0]
            co = np.take_along_axis(stacked_c, layer[None, ..., None], 0)[0]
            image += (remaining * al)[..., None] * co
            remaining *= 1 - al
    return image + remaining[..., None] * BACKGROUND


def _enlarge(layer: np.ndarray, f: int, w: int, h: int) -> np.ndarray:
    if f == 1:
        return layer[:h, :w]
    big = Image.fromarray(layer.astype(np.float32)).resize(  # float32 -> mode "F"
        (layer.shape[1] * f, layer.shape[0] * f), Image.BILINEAR
    )
    return np.asarray(big, dtype=np.float64)[:h, :w]


def _accumulate(
    uv: np.ndarray,
    z: np.ndarray,
    conic: np.ndarray,
    radius: np.ndarray,
    a: np.ndarray,
    c: np.ndarray,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One layer: colour, total weight and weighted depth per pixel (h x w)."""
    det = conic[:, 0] * conic[:, 2] - conic[:, 1] ** 2
    inv = (
        np.stack([conic[:, 2], -conic[:, 1], conic[:, 0]], 1)
        / np.maximum(det, 1e-12)[:, None]
    )
    zbuf = np.full(w * h, np.inf)
    sum_w, sum_z = np.zeros(w * h), np.zeros(w * h)
    sum_c = np.zeros((w * h, 3))
    groups = np.clip(np.ceil(radius), 1, MAX_RADIUS).astype(int)
    passes = []
    for r in np.unique(groups):
        sel = np.nonzero(groups == r)[0]
        dx, dy = _offsets(int(r))
        step = max(1, 4_000_000 // len(dx))
        for start in range(0, len(sel), step):
            s = sel[start : start + step]
            cx, cy = np.round(uv[s, 0]), np.round(uv[s, 1])
            px = cx[:, None] + dx[None, :]
            py = cy[:, None] + dy[None, :]
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            ex = px - uv[s, 0:1]
            ey = py - uv[s, 1:2]
            power = (
                inv[s, 0:1] * ex * ex
                + 2 * inv[s, 1:2] * ex * ey
                + inv[s, 2:3] * ey * ey
            )
            fall = np.exp(-0.5 * power)
            ok &= fall > 0.01
            pix = (py * w + px).astype(np.int64)
            row = np.broadcast_to(s[:, None], pix.shape)
            passes.append((pix[ok], row[ok], fall[ok]))
            solid = ok & (a[s, None] * fall > 0.4)
            np.minimum.at(
                zbuf, pix[solid], np.broadcast_to(z[s, None], pix.shape)[solid]
            )
    for pix, row, fall in passes:
        visible = z[row] <= zbuf[pix] * 1.03 + 1e-6
        wgt = (a[row] * fall)[visible]
        pix, row = pix[visible], row[visible]
        sum_w += np.bincount(pix, wgt, minlength=w * h)
        sum_z += np.bincount(pix, wgt * z[row], minlength=w * h)
        for ch in range(3):
            sum_c[:, ch] += np.bincount(pix, wgt * c[row, ch], minlength=w * h)
    safe = np.maximum(sum_w, 1e-9)
    return (
        (sum_c / safe[:, None]).reshape(h, w, 3),
        sum_w.reshape(h, w),
        (sum_z / safe).reshape(h, w),
    )


def to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8))


def side_by_side(
    panels: list[tuple[str, Image.Image]], path: Path, height: int = 360
) -> Path:
    """Panels next to each other at the same height, each with a caption."""
    resized = [
        (label, img.resize((max(1, round(img.width * height / img.height)), height)))
        for label, img in panels
    ]
    sheet = Image.new("RGB", (sum(i.width for _, i in resized), height), (20, 20, 22))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    x = 0
    for label, img in resized:
        sheet.paste(img, (x, 0))
        box = draw.textbbox((x + 6, 6), label, font=font)
        draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
        draw.text((x + 6, 6), label, fill=(255, 255, 255), font=font)
        x += img.width
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)
    return path

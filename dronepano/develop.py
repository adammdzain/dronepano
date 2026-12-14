"""RAW development: DNG -> linear sRGB float image, with DJI vignetting GainMap applied."""
from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np
import rawpy

from .meta import FrameMeta


def _gain_image(gm: dict, h: int, w: int) -> np.ndarray:
    """Bilinearly interpolate a DNG GainMap onto an h x w image (returns h x w x planes)."""
    g = gm["gains"]  # (mpv, mph, planes)
    top, left, bottom, right = gm["top"], gm["left"], gm["bottom"], gm["right"]
    ys = (np.arange(h, dtype=np.float32) - top) / max(bottom - top, 1)
    xs = (np.arange(w, dtype=np.float32) - left) / max(right - left, 1)
    my = ((ys - gm["origin_v"]) / gm["spacing_v"]).astype(np.float32)
    mx = ((xs - gm["origin_h"]) / gm["spacing_h"]).astype(np.float32)
    map_x = np.broadcast_to(mx[None, :], (h, w)).copy()
    map_y = np.broadcast_to(my[:, None], (h, w)).copy()
    planes = []
    for p in range(g.shape[2]):
        planes.append(cv2.remap(np.ascontiguousarray(g[:, :, p]), map_x, map_y,
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.dstack(planes)


def _radial_vignette_gain(op: dict, h: int, w: int) -> np.ndarray:
    """DNG FixVignetteRadial: g(r) = 1 + sum k_i r^(2i+2), r = distance to the optical centre,
    normalised so the farthest image corner is at r = 1. Returns an h x w float32 gain."""
    cx, cy = op["cx"] * w, op["cy"] * h
    m = np.hypot(max(cx, w - cx), max(cy, h - cy))
    xs = ((np.arange(w, dtype=np.float32) + 0.5 - cx) / m) ** 2
    ys = ((np.arange(h, dtype=np.float32) + 0.5 - cy) / m) ** 2
    r2 = ys[:, None] + xs[None, :]
    g = np.zeros_like(r2)
    for k in reversed(op["k"]):  # Horner in r^2
        g = (g + np.float32(k)) * r2
    return g + 1.0


def clip_mask_from_raw(r) -> np.ndarray:
    """Half-resolution uint8 mask (1 = some CFA channel at/near sensor saturation), slightly dilated."""
    raw = r.raw_image_visible
    h, w = (raw.shape[0] // 2) * 2, (raw.shape[1] // 2) * 2
    wl = float(r.white_level)
    sat = raw[:h, :w] >= 0.97 * wl
    m = sat.reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3)).astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5), np.uint8))


def develop(meta: FrameMeta, apply_gain_map: bool = True, return_clip: bool = False):
    """Return linear-light sRGB(D65) float32 image, 1.0 = sensor white level (pre-vignetting gain)."""
    with rawpy.imread(meta.path) as r:
        clip = clip_mask_from_raw(r)
        cam = r.postprocess(
            output_color=rawpy.ColorSpace.raw,
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            use_camera_wb=True,
            user_flip=0,
            highlight_mode=rawpy.HighlightMode.Clip,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
        )
        rgb_cam = np.array(r.color_matrix, dtype=np.float32)[:, :3]
    img = cam.astype(np.float32) * (1.0 / 65535.0)
    if apply_gain_map and meta.gain_map is not None:
        gm = meta.gain_map
        gain = _gain_image(gm, img.shape[0], img.shape[1])
        p0 = gm["plane"]
        img[:, :, p0:p0 + gain.shape[2]] *= gain
    if apply_gain_map and meta.vignette_radial is not None:
        # Some DJI cameras put most of their lens-vignetting correction here instead of the GainMap
        img *= _radial_vignette_gain(meta.vignette_radial, img.shape[0], img.shape[1])[:, :, None]
    # camera RGB (white balanced) -> linear sRGB
    out = img.reshape(-1, 3) @ rgb_cam.T
    np.maximum(out, 0, out=out)
    out = out.reshape(img.shape)
    return (out, clip) if return_clip else out


def cache_key(meta: FrameMeta) -> str:
    st = os.stat(meta.path)
    s = f"{os.path.normcase(os.path.abspath(meta.path))}|{st.st_size}|{st.st_mtime_ns}|v4"  # v4: FixVignetteRadial applied
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def developed_path(meta: FrameMeta, cache_dir: str) -> str:
    return os.path.join(cache_dir, f"{os.path.splitext(meta.name)[0]}_{cache_key(meta)}.npy")


def clip_path(meta: FrameMeta, cache_dir: str) -> str:
    return developed_path(meta, cache_dir)[:-4] + "_clip.npy"


def develop_cached(meta: FrameMeta, cache_dir: str) -> str:
    """Develop to cache (float16 .npy + half-res clip mask) if not already there; return the path."""
    os.makedirs(cache_dir, exist_ok=True)
    p = developed_path(meta, cache_dir)
    if not os.path.exists(p) or not os.path.exists(clip_path(meta, cache_dir)):
        img, clip = develop(meta, return_clip=True)
        np.save(clip_path(meta, cache_dir), clip)
        tmp = p + ".tmp.npy"
        np.save(tmp, np.minimum(img, 60000).astype(np.float16))
        os.replace(tmp, p)
    return p


def load_developed(meta: FrameMeta, cache_dir: str) -> np.ndarray:
    return np.load(developed_path(meta, cache_dir)).astype(np.float32)


def load_clip(meta: FrameMeta, cache_dir: str) -> np.ndarray | None:
    p = clip_path(meta, cache_dir)
    return np.load(p) if os.path.exists(p) else None


def to_display8(img_lin: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Quick sRGB 8-bit preview of a linear image."""
    x = np.clip(img_lin * scale, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (x * 255 + 0.5).astype(np.uint8)

"""Fill the parts of the sphere no frame covered (the sky above the highest frames, rarely the ground below).

Modes
  black  - leave them black (default, unchanged behaviour)
  blend  - "Match edge colours": the gap is filled smoothly inwards from the real sky on every side of it
           (pull-push interpolation), so the fill meets the photo without a visible outline, and eases
           towards one shared colour at the zenith so the 360° view shows a calm cap, not a pinched star.
  solid  - "Single edge colour": one flat colour, the average of the real pixels along the gap's edge.

Works on the encoded uint16 panorama in place; real (covered) pixels are never changed.
"""
from __future__ import annotations

import cv2
import numpy as np

MODES = ("black", "blend", "solid")


def _pull_push(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Fill w == 0 pixels of v (H x W x 3) by pull-push: average the known pixels down a pyramid, then
    interpolate back up. Known pixels are kept; holes get a smooth colour continuous with every edge."""
    levels = [(v * w[..., None], w)]
    while max(levels[-1][1].shape) > 2:
        pv, pw = levels[-1]
        h, ww = pw.shape
        size = (max(1, (ww + 1) // 2), max(1, (h + 1) // 2))
        levels.append((cv2.resize(pv, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], 3),
                       cv2.resize(pw, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0])))
    pv, pw = levels[-1]
    known = pw > 1e-6
    fallback = (pv[known].sum(axis=0) / pw[known].sum()) if known.any() else np.zeros(3, np.float32)
    cur = np.where(known[..., None], pv / np.maximum(pw, 1e-6)[..., None], fallback).astype(np.float32)
    for pv, pw in reversed(levels[:-1]):
        up = cv2.resize(cur, (pw.shape[1], pw.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(pv.shape)
        a = np.clip(pw, 0.0, 1.0)[..., None]  # share of this cell that is real data
        cur = a * (pv / np.maximum(pw, 1e-6)[..., None]) + (1 - a) * up
    return cur


def _top_cap(img: np.ndarray, covered: np.ndarray, band: int, gap: int):
    """Missing cap touching row 0 (the zenith). Returns (rows, colour field, mask, edge sum, edge weight).

    The field is a pull-push fill of the strip (so it meets the real sky without a seam on every side,
    including the slanted walls between frames), eased towards one shared colour near the zenith so the
    360° view does not show a pinched star where all columns meet."""
    H, W = covered.shape
    has = covered.any(axis=0)
    top = np.where(has, covered.argmax(axis=0), 0)  # rows [0, top) of each column are missing
    n = int(top.max())
    if n == 0:
        return None
    cols = np.arange(W)
    acc = np.zeros((W, 3), np.float64)
    wsum = np.zeros(W, np.float64)
    for k in range(gap, gap + band):  # sample a thin band of real sky just below the edge
        r = np.minimum(top + k, H - 1)
        w = (covered[r, cols] & has).astype(np.float64)
        acc += img[r, cols].astype(np.float64) * w[:, None]
        wsum += w
    if wsum.sum() == 0:
        return None
    zenith = (acc.sum(axis=0) / wsum.sum()).astype(np.float32)

    # pull-push over a strip reaching a little into the real sky, wrapped sideways (360°)
    R = min(H, n + max(64, H // 64))
    pad = min(W, max(64, W // 32))
    strip = img[:R].astype(np.float32)
    known = covered[:R].astype(np.float32)
    wrap = lambda a: np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)
    P = _pull_push(wrap(strip), wrap(known))
    # pull-push leaves faint blocky banding from its coarse levels; smooth it away inside the gap
    Pb = cv2.GaussianBlur(P, (0, 0), sigmaX=max(2.0, W / 400), sigmaY=max(2.0, H / 400))
    P, Pb = P[:n, pad:pad + W], Pb[:n, pad:pad + W]

    miss = ~covered[:n]
    # distance (px) from each missing pixel to the nearest real one: 0 at the edge, large deep inside the gap
    d = cv2.distanceTransform(wrap((~covered[:R]).astype(np.uint8)), cv2.DIST_L2, 5)[:n, pad:pad + W]
    n_typ = float(np.median(top[has])) if has.any() else float(n)
    D = max(6.0, 0.35 * n_typ)
    s = np.clip(d / D, 0.0, 1.0)
    away = s * s * (3 - 2 * s)                                    # 0 at the edge -> 1 away from it
    y = np.arange(n, dtype=np.float32)[:, None]
    z = np.clip(1.0 - y / max(n_typ, 1.0), 0.0, 1.0) ** 2         # 1 at the zenith -> 0 at typical edge height
    P = P + (Pb - P) * away[..., None]                            # exact at the edge, smooth inside
    k = (z * away)[..., None]
    field = P + (zenith[None, None, :] - P) * k
    return n, field, miss, acc.sum(axis=0), wsum.sum()


def fill_missing(img: np.ndarray, covered: np.ndarray, mode: str = "black", dither: bool = False) -> float:
    """Fill uncovered pixels of `img` (H x W x 3 uint16, sRGB-encoded) in place.
    Returns the filled share of the image in percent."""
    missing = ~covered
    n_missing = int(missing.sum())
    if mode not in MODES or mode == "black" or n_missing == 0:
        return 0.0
    H, W = covered.shape
    band = max(3, H // 200)     # ~0.9° of real sky sampled below the edge
    gap = max(2, H // 1000)     # skip the frame's outermost pixels
    rng = np.random.default_rng(0)
    vmax = np.iinfo(img.dtype).max

    caps = []
    for flip in (False, True):  # zenith cap, then nadir cap (image flipped upside down)
        v_img = img[::-1] if flip else img
        v_cov = covered[::-1] if flip else covered
        cap = _top_cap(v_img, v_cov, band, gap)
        if cap is not None:
            caps.append((flip, cap))
    if not caps:
        return 0.0
    tot = sum(c[3] for _, c in caps)
    mean = tot / max(sum(c[4] for _, c in caps), 1e-6)

    if mode == "solid":
        img[missing] = np.clip(np.round(mean), 0, vmax).astype(img.dtype)
        return 100.0 * n_missing / missing.size

    filled = covered.copy()
    for flip, (n, field, miss, _, _) in caps:
        v_img = img[::-1] if flip else img
        v_fill = filled[::-1] if flip else filled
        vals = field[miss]
        if dither:  # 8-bit output: break up banding in the smooth gradient
            vals = vals + rng.normal(0.0, 0.5 * (vmax + 1) / 256, vals.shape).astype(np.float32)
        v_img[:n][miss] = np.clip(np.round(vals), 0, vmax).astype(img.dtype)
        v_fill[:n] |= miss
    rest = ~filled  # holes not connected to the zenith or nadir: use the average edge colour
    if rest.any():
        img[rest] = np.clip(np.round(mean), 0, vmax).astype(img.dtype)
    return 100.0 * n_missing / missing.size

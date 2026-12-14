"""Quick checks of a folder of drone DNGs before stitching (used by the web UI)."""
from __future__ import annotations

import math
import os
from collections import defaultdict

import numpy as np

from .meta import read_frame_meta
from .pipeline import list_dngs


def inspect_folder(folder: str) -> dict:
    files = list_dngs(folder)
    frames, warnings = [], []
    for f in files:
        try:
            m = read_frame_meta(f, light=True)
            ev = (math.log2(m.exposure_time * m.iso / m.fnumber ** 2)
                  if m.exposure_time and m.iso and m.fnumber else None)
            frames.append(dict(name=m.name, yaw=m.yaw, pitch=m.pitch, roll=m.roll, model=m.model,
                               exposure_time=m.exposure_time, iso=m.iso, fnumber=m.fnumber, ev=ev, ok=True))
        except Exception as e:  # not a DJI frame / unreadable
            frames.append(dict(name=os.path.basename(f), ok=False, error=str(e)))
    good = [fr for fr in frames if fr["ok"]]
    bad = [fr for fr in frames if not fr["ok"]]
    if bad:
        warnings.append(f"{len(bad)} file(s) have no DJI gimbal data and cannot be placed: "
                        + ", ".join(b["name"] for b in bad[:5]) + ("…" if len(bad) > 5 else ""))
    if len(good) < 2:
        return dict(folder=folder, n_files=len(files), n_frames=len(good), frames=frames,
                    warnings=warnings or ["No DJI DNG frames found in this folder."], ok=False)

    models = sorted({fr["model"] or "unknown" for fr in good})
    evs = [fr["ev"] for fr in good if fr["ev"] is not None]
    ev_spread = (max(evs) - min(evs)) if evs else None
    if len(evs) < len(good):
        warnings.append("Some frames have no exposure data; exposure will be matched from overlaps.")

    # bracket detection: several frames at (almost) the same gimbal position
    pos = defaultdict(list)
    for fr in good:
        pos[(round(fr["pitch"] / 3), round(((fr["yaw"] + 180) % 360) / 3))].append(fr)
    dup = [v for v in pos.values() if len(v) > 1]
    bracketed = False
    if dup:
        ev_diff = [max(x["ev"] for x in v) - min(x["ev"] for x in v)
                   for v in dup if all(x["ev"] is not None for x in v)]
        if ev_diff and max(ev_diff) > 0.5:
            bracketed = True
            warnings.append(f"Looks like exposure brackets ({len(dup)} positions shot several times at different "
                            "exposures). Bracket/HDR merging is not supported yet — use a single-exposure set.")
        else:
            warnings.append(f"{len(dup)} gimbal position(s) were shot more than once; duplicates are stitched "
                            "like any other frame.")

    pitches = np.array([fr["pitch"] for fr in good])
    top = float(pitches.max())
    coverage_note = None
    if top < 30:
        warnings.append(f"Highest frame is at {top:+.0f}° pitch: much of the sky will be black.")
    if pitches.min() > -80:
        warnings.append("No straight-down (nadir) frame: the bottom of the sphere will be black.")
    if len(good) < 10:
        warnings.insert(0, f"Only {len(good)} frames — this doesn't look like a sphere panorama set "
                           "(those have about 26–35). Most of the result would be black.")
    elif len(good) not in (25, 26, 34, 35, 36):
        coverage_note = f"{len(good)} frames (a DJI sphere set is usually 26 or 35)."
    return dict(folder=folder, n_files=len(files), n_frames=len(good), frames=frames, models=models,
                ev_spread=ev_spread, exposure_varied=bool(ev_spread is not None and ev_spread > 0.1),
                bracketed=bracketed, pitch_range=[float(pitches.min()), top], note=coverage_note,
                warnings=warnings, ok=len(good) >= 2 and not bracketed)


def thumbnail_jpeg(path: str, max_size: int = 320) -> bytes:
    """Small JPEG from the DNG's embedded preview (fast; no RAW decode)."""
    import cv2
    import rawpy

    with rawpy.imread(path) as r:
        try:
            th = r.extract_thumb()
        except Exception:
            th = None
        if th is not None and th.format == rawpy.ThumbFormat.JPEG:
            arr = cv2.imdecode(np.frombuffer(th.data, np.uint8), cv2.IMREAD_COLOR)
        elif th is not None and th.format == rawpy.ThumbFormat.BITMAP:
            arr = th.data[:, :, ::-1]
        else:
            arr = r.postprocess(half_size=True, use_camera_wb=True, output_bps=8)[:, :, ::-1]
    h, w = arr.shape[:2]
    s = max_size / max(h, w)
    if s < 1:
        arr = cv2.resize(arr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes()

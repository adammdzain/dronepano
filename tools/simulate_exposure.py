"""Make a realistic *variable-exposure* version of a locked-exposure DNG set, for testing.

For each frame a simulated auto-exposure meters the (centre-weighted) frame brightness and picks
a shutter speed in 1/3-stop steps. The true exposure deviates from the nominal one by a few
percent (as real shutters/ISO gains do). The frame is re-exposed in the sensor domain (before
the vignetting gain), photon/read noise is added, and the sensor clips at white.

Output: developed float16 frames + clip masks in <sim_cache>, plus exposures.json with the
nominal EXIF shutter speeds to feed to the pipeline.

python tools/simulate_exposure.py <dng-folder> <sim_cache> [--target 0.12] [--seed 1]
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronepano.develop import (_gain_image, clip_path, develop_cached, developed_path,  # noqa: E402
                               load_clip, load_developed)
from dronepano.meta import read_frame_meta  # noqa: E402
from dronepano.pipeline import default_cache_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("sim_cache")
ap.add_argument("--target", type=float, default=0.12, help="AE target mean linear luminance")
ap.add_argument("--max-ev", type=float, default=2.5)
ap.add_argument("--error", type=float, default=0.04, help="1-sigma true-vs-EXIF exposure error")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
base = default_cache_dir()
os.makedirs(a.sim_cache, exist_ok=True)
metas = [read_frame_meta(f) for f in sorted(glob.glob(os.path.join(a.folder, "*.DNG")))]
info = {}
lumw = np.array([0.2126, 0.7152, 0.0722], np.float32)
for m in metas:
    develop_cached(m, base)
    img = load_developed(m, base)
    h, w = img.shape[:2]
    # centre-weighted metering on the corrected image
    yy, xx = np.mgrid[0:h:8, 0:w:8]
    wt = np.exp(-(((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2))
    lum = img[::8, ::8] @ lumw
    mean = float((np.minimum(lum, 1.0) * wt).sum() / wt.sum())
    ev = float(np.clip(np.log2(a.target / max(mean, 1e-4)), -a.max_ev, a.max_ev))
    ev_nom = round(ev * 3) / 3                       # 1/3-stop shutter steps
    true_scale = 2 ** ev_nom * (1 + rng.normal(0, a.error))
    gain = _gain_image(m.gain_map, h, w) if m.gain_map else np.ones_like(img)
    sensor = img / gain                              # back to sensor domain (pre-vignetting gain)
    sensor *= true_scale
    sigma = np.sqrt(2e-5 * np.maximum(sensor, 0) + 3e-4 ** 2)
    sensor += rng.standard_normal(sensor.shape).astype(np.float32) * sigma
    np.clip(sensor, 0, 1.0, out=sensor)
    sat = (sensor >= 0.97).any(axis=2)
    hh, ww = (h // 2) * 2, (w // 2) * 2
    clip = sat[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).any(axis=(1, 3)).astype(np.uint8)
    clip = cv2.dilate(clip, np.ones((5, 5), np.uint8))
    orig = load_clip(m, base)
    if orig is not None:
        clip |= orig
    out = sensor * gain
    np.save(developed_path(m, a.sim_cache), out.astype(np.float16))
    np.save(clip_path(m, a.sim_cache), clip)
    info[m.name] = dict(ev_nominal=ev_nom, true_scale=float(true_scale), metered=mean,
                        exposure_time=float(m.exposure_time * 2 ** ev_nom), clipped_pct=float(clip.mean() * 100))
    print(f"{m.name}: pitch {m.pitch:6.1f}  EV {ev_nom:+.2f}  true x{true_scale:.3f}  clipped {clip.mean()*100:5.1f}%")
json.dump(info, open(os.path.join(a.sim_cache, "exposures.json"), "w"), indent=1)
evs = [v["ev_nominal"] for v in info.values()]
print(f"EV spread {min(evs):+.2f} .. {max(evs):+.2f}")

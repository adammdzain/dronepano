"""Compare overlap-based exposure refinement against the known simulated exposure errors."""
import json
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronepano.camera import Lens  # noqa: E402
from dronepano.develop import load_clip, load_developed  # noqa: E402
from dronepano.pipeline import default_cache_dir  # noqa: E402
from dronepano.meta import read_frame_meta  # noqa: E402
from dronepano.render import Projector, exif_gains, refine_gains  # noqa: E402
import glob  # noqa: E402

folder, cache = sys.argv[1], sys.argv[2]
al = pickle.load(open(os.path.join(default_cache_dir(), "align.pkl"), "rb"))
R, lens = al["R"], Lens(**al["lens"])
metas = [read_frame_meta(f) for f in sorted(glob.glob(os.path.join(folder, "*.DNG")))]
exp = {}
ep = os.path.join(cache, "exposures.json")
if os.path.exists(ep):
    exp = json.load(open(ep))
    for m in metas:
        m.exposure_time = exp[m.name]["exposure_time"]
g0 = exif_gains(metas)
s = 1 / 8
lw, lh = 1024, 512
lumw = np.array([.2126, .7152, .0722], np.float32)
rec, wts, clips = [], [], []
for i, m in enumerate(metas):
    sm = cv2.resize(load_developed(m, cache), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) @ lumw
    c = load_clip(m, cache)
    cs = cv2.resize(c.astype(np.float32), (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA) > 0.02
    mx, my, w = Projector(R[i], lens, lw, lh).maps(0, lw, 0, lh)
    sx, sy = (mx + 0.5) * s - 0.5, (my + 0.5) * s - 0.5
    rec.append(cv2.remap(np.ascontiguousarray(sm), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    clips.append(cv2.remap(cs.astype(np.uint8), sx, sy, cv2.INTER_NEAREST) > 0)
    wts.append(w)
g = refine_gains(rec, wts, clips, g0, max_ev=2.0)
corr = np.log2(g / g0)
if exp:
    true_err = np.array([np.log2(exp[m.name]["true_scale"] / 2 ** exp[m.name]["ev_nominal"]) for m in metas])
    ideal = -(true_err - np.median(true_err))
    for m, c, t in zip(metas, corr, ideal):
        print(f"{m.name[4:8]} pitch {m.pitch:6.1f} yaw {m.yaw:7.1f}  refine {c:+.3f}  ideal {t:+.3f}  ev {exp[m.name]['ev_nominal']:+.2f}")
    print("rms error of EXIF only:", np.sqrt(np.mean(ideal ** 2)), " after refine:", np.sqrt(np.mean((corr - ideal) ** 2)))
else:
    for m, c in zip(metas, corr):
        print(f"{m.name[4:8]} pitch {m.pitch:6.1f} yaw {m.yaw:7.1f}  refine {c:+.3f}")

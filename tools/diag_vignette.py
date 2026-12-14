"""Diagnose residual vignetting using overlaps between aligned frames (locked exposure)."""
import glob
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dronepano.camera import Lens  # noqa: E402
from dronepano.develop import load_developed  # noqa: E402
from dronepano.meta import read_frame_meta  # noqa: E402
from dronepano.pipeline import default_cache_dir  # noqa: E402

folder = sys.argv[1]
al = pickle.load(open(sys.argv[2], "rb"))
R, lens = al["R"], Lens(**al["lens"])
metas = [read_frame_meta(f) for f in sorted(glob.glob(os.path.join(folder, "*.DNG")))]
s = 1 / 8
imgs = []
for m in metas:
    im = load_developed(m, default_cache_dir())
    imgs.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) @ np.array([.2126, .7152, .0722], np.float32))
h, w = imgs[0].shape
ys, xs = np.mgrid[0:h:2, 0:w:2]
X = (xs.ravel() + 0.5) / s - 0.5
Y = (ys.ravel() + 0.5) / s - 0.5
half_diag = np.hypot(lens.width, lens.height) / 2
rows = []
for i in range(len(metas)):
    ray = lens.pixel_to_ray(X, Y) @ R[i].T
    for j in range(len(metas)):
        if i == j:
            continue
        c = ray @ R[j]
        ok = c[:, 2] > 0.2
        xu, yu = c[:, 0] / c[:, 2], c[:, 1] / c[:, 2]
        fac = lens.undistorted_to_pixel_factor(np.hypot(xu, yu))
        xj = lens.cx + lens.f * xu * fac
        yj = lens.cy + lens.f * yu * fac
        ok &= (xj > 20) & (xj < lens.width - 20) & (yj > 20) & (yj < lens.height - 20) & np.isfinite(fac)
        if ok.sum() < 300:
            continue
        li = imgs[i][ys.ravel()[ok], xs.ravel()[ok]]
        lj = imgs[j][np.clip(np.round((yj[ok] + 0.5) * s - 0.5).astype(int), 0, h - 1),
                     np.clip(np.round((xj[ok] + 0.5) * s - 0.5).astype(int), 0, w - 1)]
        good = (li > 0.003) & (lj > 0.003) & (li < 0.8) & (lj < 0.8)
        ri = np.hypot(X[ok] - lens.cx, Y[ok] - lens.cy)[good] / half_diag
        rj = np.hypot(xj[ok] - lens.cx, yj[ok] - lens.cy)[good] / half_diag
        d = np.log(li[good]) - np.log(lj[good])
        for a, b, dd in zip(ri[::3], rj[::3], d[::3]):
            rows.append((i, j, a, b, dd))
rows = np.array(rows)
print("samples", len(rows), "raw log-ratio std", rows[:, 4].std())
# model: d = v(ri) - v(rj),  v(r) = a r^2 + b r^4 + c r^6
A = np.stack([rows[:, 2] ** 2 - rows[:, 3] ** 2, rows[:, 2] ** 4 - rows[:, 3] ** 4, rows[:, 2] ** 6 - rows[:, 3] ** 6], 1)
coef = np.linalg.lstsq(A, rows[:, 4], rcond=None)[0]
res = rows[:, 4] - A @ coef
print("residual vignette v(r)=a r2+b r4+c r6 :", coef, "-> residual std", res.std())
for r in [0.25, 0.5, 0.75, 1.0]:
    print(f"  r={r}: {np.exp(coef[0]*r**2+coef[1]*r**4+coef[2]*r**6):.3f}x")
# per-frame mean residual (what a gain would absorb)
for i in range(len(metas)):
    sel = rows[:, 0] == i
    if sel.any():
        print(metas[i].name[4:8], f"{np.median(rows[sel, 4]):+.3f} -> {np.median(res[sel]):+.3f}", end="  |  ")
print()

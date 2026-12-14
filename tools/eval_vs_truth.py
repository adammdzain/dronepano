"""Score a stitched panorama against a ground-truth panorama of the same scene (same size).

Measures low-frequency brightness unevenness (in EV) after removing one global exposure factor,
excluding pixels clipped in either image. Writes a side-by-side and an EV-deviation heat map.

python tools/eval_vs_truth.py test.tif truth.tif outprefix
"""
import json
import sys

import cv2
import numpy as np

test_p, truth_p, prefix = sys.argv[1:4]


def lin(p):
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED)[:, :, ::-1].astype(np.float32) / 65535
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


a, b = lin(test_p), lin(truth_p)
H, W = a.shape[:2]
lw = np.array([0.2126, 0.7152, 0.0722], np.float32)
la, lb = a @ lw, b @ lw
valid = (a.max(axis=2) > 0) & (b.max(axis=2) > 0)
valid &= (a.max(axis=2) < 0.95) & (b.max(axis=2) < 0.95) & (lb > 0.004)
valid[: int(H * 0.06)] = False  # zenith edge
sig = W / 512
num = cv2.GaussianBlur(np.where(valid, la, 0), (0, 0), sig)
den = cv2.GaussianBlur(np.where(valid, lb, 0), (0, 0), sig)
cnt = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sig)
ok = (cnt > 0.5) & valid
ev = np.log2(np.maximum(num, 1e-9) / np.maximum(den, 1e-9))
g = np.median(ev[ok])
dev = ev - g
d = np.abs(dev[ok])
rep = dict(global_offset_ev=float(g), median_abs_ev=float(np.median(d)), p95_abs_ev=float(np.percentile(d, 95)),
           p99_abs_ev=float(np.percentile(d, 99)), pct_over_0_1ev=float((d > 0.1).mean() * 100),
           pct_over_0_25ev=float((d > 0.25).mean() * 100),
           clipped_pct_test=float(((a.max(axis=2) >= 0.999) & (a.max(axis=2) > 0)).mean() * 100),
           clipped_pct_truth=float(((b.max(axis=2) >= 0.999) & (b.max(axis=2) > 0)).mean() * 100))
print(json.dumps(rep, indent=1))
json.dump(rep, open(prefix + "_eval.json", "w"), indent=1)
# heat map: blue = darker than truth, red = brighter, saturating at +-0.5 EV
hm = np.zeros((H, W, 3), np.float32)
v = np.clip(dev / 0.5, -1, 1)
hm[..., 2] = np.where(v > 0, v, 0)
hm[..., 0] = np.where(v < 0, -v, 0)
hm[..., 1] = 0.15
hm[~ok] = 0.05
cv2.imwrite(prefix + "_evmap.jpg", (hm * 255).astype(np.uint8))


def disp(x, gain):
    y = np.clip(x * gain, 0, 1)
    return (np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055) * 255)[:, :, ::-1].astype(np.uint8)


k = 2 ** -g
cv2.imwrite(prefix + "_side.jpg", np.vstack([disp(a, k * 1.6), disp(b, 1.6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

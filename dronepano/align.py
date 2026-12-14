"""Feature matching between overlapping frames and bundle adjustment of rotations + lens."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .camera import Lens, gimbal_rotation
from .develop import to_display8

FEATURE_SCALE = 0.4


def detect_features(img_lin: np.ndarray, scale: float = FEATURE_SCALE, nfeatures: int = 6000):
    small = cv2.resize(img_lin, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # normalise brightness so dark frames still yield features
    lum = small.mean(axis=2)
    p = np.percentile(lum, 99) + 1e-6
    g = cv2.cvtColor(to_display8(small / p), cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.02)
    kps, desc = sift.detectAndCompute(g, None)
    pts = np.array([k.pt for k in kps], np.float32) / scale if kps else np.zeros((0, 2), np.float32)
    # map pixel-centre convention of the downscaled image back to full-res
    pts += (1 / scale - 1) / 2
    return pts, desc


def candidate_pairs(rotations, max_angle_deg=75.0):
    fwd = np.array([R[:, 2] for R in rotations])
    cosang = fwd @ fwd.T
    n = len(rotations)
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            if cosang[i, j] > np.cos(np.radians(max_angle_deg)):
                out.append((i, j))
    return out


def match_pair(fi, fj, Ri, Rj, lens: Lens, max_pred_err_px=None, max_keep=400):
    pi, di = fi
    pj, dj = fj
    if di is None or dj is None or len(pi) < 10 or len(pj) < 10:
        return None
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    knn = flann.knnMatch(di, dj, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < 12:
        return None
    a = pi[[m.queryIdx for m in good]]
    b = pj[[m.trainIdx for m in good]]
    # consistency with gimbal prediction (tolerant: gimbal yaw can be off by a few degrees)
    if max_pred_err_px is None:
        max_pred_err_px = 0.15 * lens.f
    ray = lens.pixel_to_ray(a[:, 0], a[:, 1]) @ (Rj.T @ Ri).T
    with np.errstate(divide="ignore", invalid="ignore"):
        pred = lens.cx + lens.f * ray[:, :2] / ray[:, 2:3]
        pred[:, 1] += lens.cy - lens.cx
    err = np.linalg.norm(pred - b, axis=1)
    keep = (ray[:, 2] > 0) & (err < max_pred_err_px)
    a, b = a[keep], b[keep]
    if len(a) < 12:
        return None
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 12.0, maxIters=4000, confidence=0.999)
    if H is None:
        return None
    inl = inl.ravel().astype(bool)
    a, b = a[inl], b[inl]
    if len(a) < 15:
        return None
    if len(a) > max_keep:
        # spatially spread subsample: bucket on a grid
        gx = (a[:, 0] / lens.width * 12).astype(int)
        gy = (a[:, 1] / lens.height * 9).astype(int)
        cell = gy * 12 + gx
        order = np.random.default_rng(0).permutation(len(a))
        sel, cnt = [], {}
        per = max(1, max_keep // 60)
        for k in order:
            c = cell[k]
            if cnt.get(c, 0) < per:
                sel.append(k)
                cnt[c] = cnt.get(c, 0) + 1
        sel = np.array(sel[:max_keep])
        a, b = a[sel], b[sel]
    return a, b


class BundleAdjuster:
    """Optimise per-frame rotation deltas + shared f, k1, k2 (optionally cx, cy)."""

    def __init__(self, R0, lens: Lens, matches, prior_weight=0.02, optimize_center=False):
        self.R0 = np.array(R0)
        self.lens = lens
        self.n = len(R0)
        self.optc = optimize_center
        self.prior_w = prior_weight
        ii, jj, pa, pb = [], [], [], []
        for (i, j), (a, b) in matches.items():
            ii.append(np.full(len(a), i))
            jj.append(np.full(len(a), j))
            pa.append(a)
            pb.append(b)
        self.ii = np.concatenate(ii)
        self.jj = np.concatenate(jj)
        self.pa = np.concatenate(pa).astype(np.float64)
        self.pb = np.concatenate(pb).astype(np.float64)
        self.scale = lens.f  # residual scale (pixels per radian), fixed

    def _unpack(self, x):
        n = self.n
        rv = x[:3 * n].reshape(n, 3)
        f, k1, k2 = x[3 * n:3 * n + 3]
        cx, cy = (x[3 * n + 3:3 * n + 5] if self.optc else (self.lens.cx, self.lens.cy))
        return rv, f, k1, k2, cx, cy

    def rotations(self, x):
        rv = self._unpack(x)[0]
        return np.einsum("nij,njk->nik", Rotation.from_rotvec(rv).as_matrix(), self.R0)

    @staticmethod
    def _rays(p, f, k1, k2, cx, cy):
        xn = (p[:, 0] - cx) / f
        yn = (p[:, 1] - cy) / f
        r2 = xn * xn + yn * yn
        fac = 1 + k1 * r2 + k2 * r2 * r2
        v = np.stack([xn * fac, yn * fac, np.ones_like(xn)], -1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def residuals(self, x):
        rv, f, k1, k2, cx, cy = self._unpack(x)
        R = self.rotations(x)
        ra = np.einsum("nij,nj->ni", R[self.ii], self._rays(self.pa, f, k1, k2, cx, cy))
        rb = np.einsum("nij,nj->ni", R[self.jj], self._rays(self.pb, f, k1, k2, cx, cy))
        res = (ra - rb) * self.scale
        prior = rv.ravel() * self.scale * self.prior_w
        return np.concatenate([res.ravel(), prior])

    def sparsity(self):
        m = len(self.ii)
        nglob = 5 if self.optc else 3
        npar = 3 * self.n + nglob
        S = lil_matrix((3 * m + 3 * self.n, npar), dtype=np.int8)
        rows = np.arange(3 * m)
        for k in range(3):
            for c in range(3):
                S[rows[k::3], 3 * self.ii + c] = 1
                S[rows[k::3], 3 * self.jj + c] = 1
        S[:3 * m, 3 * self.n:] = 1
        for c in range(3 * self.n):
            S[3 * m + c, c] = 1
        return S

    def x0(self):
        x = [np.zeros(3 * self.n), [self.lens.f, self.lens.k1, self.lens.k2]]
        if self.optc:
            x.append([self.lens.cx, self.lens.cy])
        return np.concatenate(x)

    def solve(self, x0=None, f_scale=2.0):
        x0 = self.x0() if x0 is None else x0
        r = least_squares(self.residuals, x0, jac_sparsity=self.sparsity(), method="trf",
                          loss="soft_l1", f_scale=f_scale, x_scale="jac", max_nfev=200, verbose=0)
        return r.x

    def match_errors(self, x):
        """Per-match angular error in pixels."""
        r = self.residuals(x)[:3 * len(self.ii)].reshape(-1, 3)
        return np.linalg.norm(r, axis=1)

    def keep(self, mask):
        self.ii, self.jj, self.pa, self.pb = self.ii[mask], self.jj[mask], self.pa[mask], self.pb[mask]


def align(metas, features, lens: Lens, log=print):
    """Return (rotations list, lens, report dict)."""
    R0 = [gimbal_rotation(m.yaw, m.pitch, m.roll) for m in metas]
    pairs = candidate_pairs(R0)
    matches = {}
    for (i, j) in pairs:
        r = match_pair(features[i], features[j], R0[i], R0[j], lens)
        if r is not None:
            matches[(i, j)] = r
    log(f"matched {len(matches)}/{len(pairs)} candidate pairs, "
        f"{sum(len(a) for a, _ in matches.values())} control points")

    connected = set()
    for i, j in matches:
        connected |= {i, j}
    unconnected = [metas[k].name for k in range(len(metas)) if k not in connected]
    if unconnected:
        log("frames without matches (kept at gimbal pose): " + ", ".join(unconnected))

    ba = BundleAdjuster(R0, lens, matches)
    x = ba.solve()
    err = ba.match_errors(x)
    log(f"pass 1: rms {np.sqrt(np.mean(err**2)):.2f}px median {np.median(err):.2f}px")
    thr = max(3.0 * np.median(err), 4.0)
    ba.keep(err < thr)
    ba2 = BundleAdjuster(R0, lens, {(0, 0): (np.zeros((0, 2)), np.zeros((0, 2)))}, optimize_center=True)
    ba2.ii, ba2.jj, ba2.pa, ba2.pb = ba.ii, ba.jj, ba.pa, ba.pb
    x2 = ba2.solve(np.concatenate([x, [lens.cx, lens.cy]]), f_scale=1.0)
    err = ba2.match_errors(x2)
    rv, f, k1, k2, cx, cy = ba2._unpack(x2)
    rms = float(np.sqrt(np.mean(err ** 2)))
    log(f"pass 2: rms {rms:.2f}px median {np.median(err):.2f}px  f={f:.1f} k1={k1:.4f} k2={k2:.4f} "
        f"c=({cx:.1f},{cy:.1f})  points={len(err)}")
    out_lens = Lens(f=float(f), k1=float(k1), k2=float(k2), cx=float(cx), cy=float(cy),
                    width=lens.width, height=lens.height)
    R = ba2.rotations(x2)
    # per-pair error stats
    pair_err = {}
    for (i, j) in matches:
        sel = (ba2.ii == i) & (ba2.jj == j)
        if sel.any():
            pair_err[(i, j)] = (int(sel.sum()), float(np.sqrt(np.mean(err[sel] ** 2))))
    report = dict(rms_px=rms, median_px=float(np.median(err)), n_points=int(len(err)),
                  n_pairs=len(matches), unconnected=unconnected,
                  rot_change_deg=[float(np.degrees(np.linalg.norm(v))) for v in rv],
                  pair_err=pair_err)
    return list(R), out_lens, report

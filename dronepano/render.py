"""Equirectangular rendering: exposure balancing, seam selection, multiband blending."""
from __future__ import annotations

import cv2
import numpy as np

from .camera import Lens

TWO_PI = 2 * np.pi


class Projector:
    """Maps equirectangular output pixels onto a source frame."""

    def __init__(self, R: np.ndarray, lens: Lens, W: int, H: int, heading: float = 0.0):
        """heading: compass direction (degrees, 0 = north) placed at the image centre."""
        self.Rt = np.asarray(R, np.float64).T.astype(np.float32)  # world -> camera
        self.lens = lens
        self.W, self.H = W, H
        self.heading = heading
        lut_ru, lut_rd = lens._rd_lut()
        self.lut_ru = lut_ru.astype(np.float32)
        self.lut_rd = lut_rd.astype(np.float32)
        self.ru_max = float(lut_ru[-1])

    def maps(self, x0, x1, y0, y1):
        """Return (map_x, map_y, weight) for output columns [x0,x1) rows [y0,y1).

        Columns may lie outside [0, W); longitude simply wraps.
        weight > 0 inside the frame (centre-weighted), 0 outside.
        """
        W, H = self.W, self.H
        lon = ((np.arange(x0, x1, dtype=np.float64) + 0.5) / W * TWO_PI - np.pi
               + np.radians(self.heading)).astype(np.float32)
        lat = (np.pi / 2 - (np.arange(y0, y1, dtype=np.float64) + 0.5) / H * np.pi).astype(np.float32)
        cl, sl = np.cos(lat)[:, None], np.sin(lat)[:, None]
        so, co = np.sin(lon)[None, :], np.cos(lon)[None, :]
        # world dir: X = cos(lat) sin(lon), Y = -sin(lat), Z = cos(lat) cos(lon)
        Rt = self.Rt
        cx_ = Rt[0, 0] * (cl * so) + Rt[0, 1] * (-sl) + Rt[0, 2] * (cl * co)
        cy_ = Rt[1, 0] * (cl * so) + Rt[1, 1] * (-sl) + Rt[1, 2] * (cl * co)
        cz_ = Rt[2, 0] * (cl * so) + Rt[2, 1] * (-sl) + Rt[2, 2] * (cl * co)
        front = cz_ > 1e-3
        cz_ = np.where(front, cz_, 1.0)
        xu = cx_ / cz_
        yu = cy_ / cz_
        ru = np.sqrt(xu * xu + yu * yu)
        ok = front & (ru < self.ru_max)
        rd = np.interp(np.where(ok, ru, 0).ravel(), self.lut_ru, self.lut_rd).reshape(ru.shape).astype(np.float32)
        fac = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-9), 1.0).astype(np.float32)
        L = self.lens
        mx = (L.cx + L.f * xu * fac).astype(np.float32)
        my = (L.cy + L.f * yu * fac).astype(np.float32)
        # centre weighting in the source frame (1 at centre, 0 at border)
        wx = 1 - np.abs(mx - (L.width - 1) / 2) / (L.width / 2)
        wy = 1 - np.abs(my - (L.height - 1) / 2) / (L.height / 2)
        w = np.where(ok & (wx > 0) & (wy > 0), wx * wy, 0).astype(np.float32)
        mx = np.where(ok, mx, -10).astype(np.float32)
        my = np.where(ok, my, -10).astype(np.float32)
        return mx, my, w


def footprint(proj: Projector, lowW=1024):
    """Return list of (x0,x1,y0,y1) intervals in full-res output coords (x possibly <0 or >W)
    and a flag whether the frame covers a pole (full longitude)."""
    W, H = proj.W, proj.H
    s = lowW / W
    lw, lh = lowW, lowW // 2
    p = Projector(proj.Rt.T, proj.lens, lw, lh, heading=proj.heading)
    _, _, w = p.maps(0, lw, 0, lh)
    m = w > 0
    if not m.any():
        return None
    rows = np.where(m.any(axis=1))[0]
    y0 = max(0, int((rows[0] - 2) / s))
    y1 = min(H, int((rows[-1] + 3) / s))
    cols = m.any(axis=0)
    if cols.all():
        return (0, W, y0, y1, True)
    # largest circular gap of empty columns
    empty = ~cols
    ext = np.concatenate([empty, empty])
    best_len, best_start, run = 0, 0, 0
    for k in range(2 * lw):
        if ext[k]:
            run += 1
            if run > best_len:
                best_len, best_start = run, k - run + 1
        else:
            run = 0
    best_len = min(best_len, lw)
    a = (best_start + best_len) % lw  # first covered column after the gap
    b = a + (lw - best_len)          # exclusive end (may exceed lw)
    x0 = int((a - 2) / s)
    x1 = int((b + 2) / s)
    return (x0, x1, y0, y1, False)


def wrap_pieces(x0, x1, target0, target1, period):
    """Intersect interval [x0,x1) and its copies shifted by k*period with [target0,target1)."""
    out = []
    for k in range(-2, 3):
        a, b = x0 + k * period, x1 + k * period
        a, b = max(a, target0), min(b, target1)
        if b > a:
            out.append((a, b))
    return out


# --------------------------------------------------------------------------- exposure

def exif_gains(metas):
    """Relative gains from shutter/ISO/aperture so all frames share one exposure (1.0 if locked)."""
    ev = []
    for m in metas:
        if m.exposure_time and m.iso and m.fnumber:
            ev.append(np.log2(m.exposure_time * m.iso / (m.fnumber ** 2)))
        else:
            ev.append(np.nan)
    ev = np.array(ev)
    if np.isnan(ev).any():
        return np.ones(len(metas))
    return 2.0 ** (np.median(ev) - ev)


def exposure_quality(rec_lum, clipped, rel_gain=1.0):
    """Per-pixel preference for seams/consensus: a clipped pixel is used only if no other frame saw that spot.

    Among clipped candidates, the least-exposed frame (highest gain, rel_gain = gain / max gain) wins,
    because its clipped value is the highest lower bound of the true brightness (e.g. the sun).
    (A shadow-noise preference was tried and dropped: it moved seams off-centre and measured worse.)
    """
    return np.where(clipped, np.float32(1e-3 * rel_gain), np.float32(1.0))


def refine_gains(rec_lums, wts, clips, base, max_ev=0.5, prior=0.5, log=print):
    """Refine per-frame gains from overlaps of low-res equirect renders.

    rec_lums: recorded luminance (before gains); base: starting gains (e.g. from EXIF).
    Only well-exposed, unclipped pixels are used; corrections are regularised and bounded.
    """
    n = len(rec_lums)
    pairs, r, cnt = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            ov = (wts[i] > 0.05) & (wts[j] > 0.05) & ~clips[i] & ~clips[j]
            ov &= (rec_lums[i] > 0.01) & (rec_lums[j] > 0.01) & (rec_lums[i] < 0.8) & (rec_lums[j] < 0.8)
            c = int(ov.sum())
            if c < 100:
                continue
            d = np.median(np.log(rec_lums[i][ov] * base[i]) - np.log(rec_lums[j][ov] * base[j]))
            pairs.append((i, j))
            r.append(-d)
            cnt.append(c)
    if not pairs:
        return np.asarray(base, float)
    wt = np.minimum(np.array(cnt) / np.median(cnt), 3.0)
    A = np.zeros((len(pairs) + n, n))
    b = np.zeros(len(pairs) + n)
    for k, (i, j) in enumerate(pairs):
        sw = np.sqrt(wt[k])
        A[k, i], A[k, j], b[k] = sw, -sw, r[k] * sw
    A[len(pairs):] = np.eye(n) * np.sqrt(prior)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    x -= np.median(x)
    lim = max_ev * np.log(2)
    x = np.clip(x, -lim, lim)
    ev = x / np.log(2)
    log(f"exposure refinement: {len(pairs)} overlaps, corrections {ev.min():+.3f}..{ev.max():+.3f} EV "
        f"(rms {np.sqrt(np.mean(ev ** 2)):.3f})")
    return np.asarray(base, float) * np.exp(x)


def fit_light_drift(rec_lums, wts, clips, gains, times, min_ev=0.25, max_ev=1.5, log=print):
    """Fit scene light that changes steadily during the capture (dawn, dusk, clouds thinning).

    A locked exposure does not mean equal brightness: at twilight the sky can brighten or darken by
    0.5 EV or more in the minute a sphere panorama takes, and the first and last columns of a DJI
    sphere are neighbours, so the whole drift shows up as one seam. Model: the scene brightness is
    exp(a t), so every overlap gives log(I_i g_i) - log(I_j g_j) = a (t_i - t_j).

    Only one parameter is fitted for the whole set (robust Huber IRLS over all overlaps), so per-overlap
    biases from flare or moving clouds average out instead of becoming per-frame corrections — the
    reason free per-frame overlap matching is not used on sets with EXIF data.

    rec_lums, wts, clips: low-res equirect luminance (before gains), centre weights and clip masks.
    gains: current per-frame gains (e.g. EXIF). times: capture time per frame (seconds or frame index).
    Applied only when the drift over the capture is at least min_ev (smaller drifts do not show as a seam:
    on a 0.2 EV afternoon set the correction made no measurable difference) and statistically significant.
    Returns (per-frame gain factors, fitted drift in EV over the capture, applied: bool).
    """
    n = len(rec_lums)
    t = np.asarray(times, float)
    g = np.asarray(gains, float)
    ones = np.ones(n)
    span = float(np.ptp(t)) if n else 0.0
    if n < 3 or span <= 0:
        return ones, 0.0, False
    d, dt, cnt = [], [], []
    valid = [(w > 0.05) & ~c & (r > 0.005) & (r < 0.8) for r, w, c in zip(rec_lums, wts, clips)]
    for i in range(n):
        for j in range(i + 1, n):
            if t[i] == t[j]:
                continue  # no information about a time trend
            ov = valid[i] & valid[j]
            c = int(ov.sum())
            if c < 100:
                continue
            d.append(np.median(np.log(rec_lums[i][ov] * g[i]) - np.log(rec_lums[j][ov] * g[j])))
            dt.append(t[i] - t[j])
            cnt.append(c)
    if len(d) < 5:
        return ones, 0.0, False
    d, dt = np.array(d), np.array(dt)
    w = np.minimum(np.array(cnt) / np.median(cnt), 3.0)
    hw = np.ones_like(d)
    a, sig = 0.0, 1e-6
    for _ in range(10):  # IRLS (Huber) for the slope through the origin
        ww = w * hw
        a = float(np.sum(ww * dt * d) / np.sum(ww * dt * dt))
        r = d - a * dt
        sig = 1.4826 * float(np.median(np.abs(r))) + 1e-6
        k = 1.345 * sig
        hw = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
    se = sig / np.sqrt(np.sum(w * hw * dt * dt))
    total_ev = a * span / np.log(2)
    if abs(total_ev) < min_ev or abs(a) < 3 * se:
        log(f"light drift during capture {total_ev:+.2f} EV ({len(d)} overlaps): below threshold, not corrected")
        return ones, total_ev, False
    lim = max_ev * np.log(2) / span
    a_c = float(np.clip(a, -lim, lim))
    f = np.exp(-a_c * (t - np.median(t)))
    log(f"light drift during capture {total_ev:+.2f} EV ({len(d)} overlaps, ±{3 * se * span / np.log(2):.2f} EV): "
        f"corrected, frame gains x{f.min():.3f}..x{f.max():.3f}")
    return f, a_c * span / np.log(2), True


def fit_odd_frames(rec_lums, wts, clips, gains, min_ev=0.15, agree=0.85, min_overlaps=4,
                   max_ev=0.5, log=print, names=None):
    """Correct single frames whose real exposure differs from what the camera recorded.

    On DJI sphere sets an occasional frame comes out 0.2-0.3 EV brighter or darker than every
    neighbour although shutter, ISO and aperture are identical (seen on locked dawn sets). A frame is
    corrected only when the evidence is unambiguous, so flare and moving clouds are not mistaken for it:
      - it overlaps at least `min_overlaps` frames and >= `agree` of them see it off in the same direction,
      - the median offset is at least `min_ev`,
      - the offset is the same in the darker and brighter half of the overlap pixels. A gain error
        scales everything equally; veiling glare from the sun is additive and lifts the dark half more.
    The worst frame is fixed first and the rest re-checked, so neighbours of an odd frame (which look
    slightly off in the other direction) are not corrected too.
    Returns (per-frame gain factors, list of (index, correction EV)).
    """
    n = len(rec_lums)
    g = np.asarray(gains, float)
    valid = [(w > 0.05) & ~c & (r > 0.005) & (r < 0.8) for r, w, c in zip(rec_lums, wts, clips)]
    pairs = []  # (i, j, log2 ratio of recorded values, geometric-mean level) per overlap
    for i in range(n):
        for j in range(i + 1, n):
            ov = valid[i] & valid[j]
            if int(ov.sum()) < 300:
                continue
            a, b = rec_lums[i][ov], rec_lums[j][ov]
            pairs.append((i, j, np.log2(a) - np.log2(b), np.log2(a) + np.log2(b)))
    f_ev = np.zeros(n)
    fixed = []
    for _ in range(max(1, n // 4)):
        lg = np.log2(g) + f_ev
        stats = [[] for _ in range(n)]  # (offset, dark-half offset, bright-half offset) seen from each frame
        for i, j, d, lvl in pairs:
            dd = d + lg[i] - lg[j]
            dark = lvl <= np.median(lvl)
            m, md, mb = float(np.median(dd)), float(np.median(dd[dark])), float(np.median(dd[~dark]))
            stats[i].append((m, md, mb))
            stats[j].append((-m, -md, -mb))
        best, best_ev = None, 0.0
        for k, st in enumerate(stats):
            if len(st) < min_overlaps or any(k == x[0] for x in fixed):
                continue
            s = np.array(st)
            med = float(np.median(s[:, 0]))
            if abs(med) < min_ev:
                continue
            # a neighbour agrees only if it sees a real part of the offset, not just the same sign
            share = float(np.mean(s[:, 0] * np.sign(med) >= 0.4 * abs(med)))
            if share < agree:
                continue
            dark, bright = float(np.median(s[:, 1])), float(np.median(s[:, 2]))
            if abs(dark - bright) > max(0.08, 0.35 * abs(med)):
                continue  # level-dependent: flare or haze, not exposure
            if abs(med) > abs(best_ev):
                best, best_ev = k, med
                why = f"{len(st)} overlaps, {share:.0%} agree, dark/bright {dark:+.2f}/{bright:+.2f}"
        if best is None:
            break
        corr = -float(np.clip(best_ev, -max_ev, max_ev))
        f_ev[best] += corr
        fixed.append((best, corr, why))
    fixed = [(k, e) for k, e, why in fixed if not log(
        f"odd frame {names[k] if names else k}: {-e:+.2f} EV off from its neighbours beyond what its "
        f"camera settings explain ({why}), corrected")]
    if not fixed:
        log("no odd frames")
    return np.exp2(f_ev), fixed


def fit_residual_vignetting(lum_small, scale, R, lens: Lens, gains=None, clips=None, log=print):
    """Fit a radial falloff v(r)=a r^2+b r^4+c r^6 (log domain) from frame overlaps.

    lum_small: list of luminance images downscaled by `scale` (recorded, before exposure gains).
    gains: per-frame exposure gains (EXIF); a per-frame offset is also solved jointly so that
    exposure errors do not leak into the vignetting model. clips: per-frame clip masks (same size).
    Returns coefficients (a, b, c); the correction is exp(-v(r)), r = radius / half-diagonal.
    """
    n_frames = len(lum_small)
    gains = np.ones(n_frames) if gains is None else np.asarray(gains, float)
    h, w = lum_small[0].shape
    ys, xs = np.mgrid[2:h - 2:2, 2:w - 2:2]
    ys, xs = ys.ravel(), xs.ravel()
    X = (xs + 0.5) / scale - 0.5
    Y = (ys + 0.5) / scale - 0.5
    hd = np.hypot(lens.width, lens.height) / 2
    base_rays = lens.pixel_to_ray(X, Y)
    ri_all = np.hypot(X - lens.cx, Y - lens.cy) / hd
    A_rows, d_rows = [], []
    n = len(lum_small)
    for i in range(n):
        ray = base_rays @ np.asarray(R[i]).T
        for j in range(n):
            if i == j:
                continue
            c = ray @ np.asarray(R[j])
            ok = c[:, 2] > 0.2
            if ok.sum() < 300:
                continue
            xu = c[ok, 0] / c[ok, 2]
            yu = c[ok, 1] / c[ok, 2]
            fac = lens.undistorted_to_pixel_factor(np.hypot(xu, yu))
            xj = lens.cx + lens.f * xu * fac
            yj = lens.cy + lens.f * yu * fac
            inside = np.isfinite(fac) & (xj > 30) & (xj < lens.width - 30) & (yj > 30) & (yj < lens.height - 30)
            if inside.sum() < 300:
                continue
            idx = np.where(ok)[0][inside]
            sx = ((xj[inside] + 0.5) * scale - 0.5).astype(np.float32)
            sy = ((yj[inside] + 0.5) * scale - 0.5).astype(np.float32)
            lj = _bilinear(lum_small[j], sx, sy)
            li = lum_small[i][ys[idx], xs[idx]]
            good = (li > 0.003) & (lj > 0.003) & (li < 0.8) & (lj < 0.8)
            if clips is not None:
                good &= ~clips[i][ys[idx], xs[idx]]
                cj = clips[j][np.clip(np.round(sy).astype(int), 0, h - 1), np.clip(np.round(sx).astype(int), 0, w - 1)]
                good &= ~cj
            ri = ri_all[idx][good]
            rj = np.hypot(xj[inside][good] - lens.cx, yj[inside][good] - lens.cy) / hd
            step = 4
            m_ = len(ri[::step])
            blk = np.zeros((m_, 3 + n_frames), np.float32)
            blk[:, 0] = (ri ** 2 - rj ** 2)[::step]
            blk[:, 1] = (ri ** 4 - rj ** 4)[::step]
            blk[:, 2] = (ri ** 6 - rj ** 6)[::step]
            blk[:, 3 + i] = 1
            blk[:, 3 + j] = -1
            A_rows.append(blk)
            d_rows.append((np.log(li[good] * gains[i]) - np.log(lj[good] * gains[j]))[::step])
    if not A_rows:
        return np.zeros(3)
    A = np.concatenate(A_rows).astype(np.float64)
    d = np.concatenate(d_rows)
    # weak prior on the per-frame offsets (fixes the gauge)
    A = np.vstack([A, np.hstack([np.zeros((n_frames, 3)), np.eye(n_frames) * 10.0])])
    d = np.concatenate([d, np.zeros(n_frames)])
    wts = np.ones(len(d))
    coef = np.zeros(3)
    for _ in range(8):  # IRLS (Huber)
        sw = np.sqrt(wts)
        sol = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)[0]
        coef = sol[:3]
        r = d - A @ sol
        sig = 1.4826 * np.median(np.abs(r)) + 1e-6
        k = 1.345 * sig
        wts = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
    edge = np.exp(coef.sum())
    log(f"residual vignetting: corner x{edge:.3f}, mid-edge x{np.exp(coef @ [0.36, 0.1296, 0.0467]):.3f} "
        f"({len(d)} samples)")
    return coef


def _bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(int)
    y0 = y.astype(int)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def vignetting_correction_map(coef, lens: Lens):
    yy, xx = np.mgrid[0:lens.height, 0:lens.width].astype(np.float32)
    r = np.hypot(xx - lens.cx, yy - lens.cy) / (np.hypot(lens.width, lens.height) / 2)
    v = coef[0] * r ** 2 + coef[1] * r ** 4 + coef[2] * r ** 6
    return np.exp(-v).astype(np.float32)


# --------------------------------------------------------------------------- blending

class PyramidAccumulator:
    def __init__(self, Wc, H, levels):
        self.levels = levels
        self.acc = []
        self.wsum = []
        w, h = Wc, H
        for _ in range(levels + 1):
            self.acc.append(np.zeros((h, w, 3), np.float32))
            self.wsum.append(np.zeros((h, w), np.float32))
            w //= 2
            h //= 2

    def add(self, img, mask, x0, y0):
        L = self.levels
        gp = [img]
        mp = [mask]
        for _ in range(L):
            gp.append(cv2.pyrDown(gp[-1]))
            mp.append(cv2.pyrDown(mp[-1]))
        for k in range(L + 1):
            if k < L:
                up = cv2.pyrUp(gp[k + 1], dstsize=(gp[k].shape[1], gp[k].shape[0]))
                lap = gp[k] - up
            else:
                lap = gp[k]
            m = mp[k]
            h, w = m.shape
            ys, xs = y0 >> k, x0 >> k
            self.acc[k][ys:ys + h, xs:xs + w] += lap * m[:, :, None]
            self.wsum[k][ys:ys + h, xs:xs + w] += m

    def collapse(self):
        L = self.levels
        res = self.acc[L] / np.maximum(self.wsum[L], 1e-6)[:, :, None]
        self.acc[L] = self.wsum[L] = None
        for k in range(L - 1, -1, -1):
            a = self.acc[k]
            np.divide(a, np.maximum(self.wsum[k], 1e-6)[:, :, None], out=a)
            self.wsum[k] = None
            a += cv2.pyrUp(res, dstsize=(a.shape[1], a.shape[0]))
            res = a
            self.acc[k] = None
        return res

"""Compare a DronePano equirect TIFF with a reference equirect (e.g. PanoramaStudio output).

python compare.py ours.tif reference.tif --ref-vfov 161.2 --outdir compare_out
The reference is assumed to span 360° horizontally and `ref-vfov` degrees vertically,
ending at the nadir (top cropped).
"""
import argparse
import json
import os

import cv2
import numpy as np

GW = 4096  # comparison grid width (full sphere GW x GW/2)


def load(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return im[:, :, ::-1]  # RGB


def to_lin(u16):
    x = u16.astype(np.float32) / 65535
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def resample_to_grid(img, vfov_top_lat):
    """Resample an equirect spanning lat [vfov_top_lat .. -90] onto a full-sphere grid."""
    h, w = img.shape[:2]
    GH = GW // 2
    lat = 90 - (np.arange(GH) + 0.5) / GH * 180
    rows = (vfov_top_lat - lat) / (vfov_top_lat + 90) * h - 0.5
    cols = (np.arange(GW) + 0.5) / GW * w - 0.5
    small = cv2.resize(img, (GW, int(round(h * GW / w))), interpolation=cv2.INTER_AREA)
    sr = rows * small.shape[0] / h
    mx = np.broadcast_to(cols[None, :] * GW / w, (GH, GW)).astype(np.float32)
    my = np.broadcast_to(sr[:, None], (GH, GW)).astype(np.float32)
    out = cv2.remap(small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (my >= 0) & (my <= small.shape[0] - 1)
    return out, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("ref")
    ap.add_argument("--ref-vfov", type=float, default=161.2)
    ap.add_argument("--outdir", default="compare_out")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    ours_full = load(a.ours)
    ref_full = load(a.ref)
    rep = dict(ours_size=list(ours_full.shape[:2][::-1]), ref_size=list(ref_full.shape[:2][::-1]),
               ours_dtype=str(ours_full.dtype), ref_dtype=str(ref_full.dtype))

    top = a.ref_vfov - 90
    o, ov = resample_to_grid(ours_full, 90.0)
    r, rv = resample_to_grid(ref_full, top)
    ov &= o.max(axis=2) > 0
    rv &= r.max(axis=2) > 0

    # ---- yaw offset via circular cross-correlation of gradient magnitude in the land band
    def grad(x):
        g = cv2.cvtColor((x >> 8).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    GH = GW // 2
    band = slice(int(GH * 0.45), int(GH * 0.9))
    go, gr = grad(o)[band], grad(r)[band]
    F = np.fft.rfft(go, axis=1) * np.conj(np.fft.rfft(gr, axis=1))
    corr = np.fft.irfft(F, n=GW, axis=1).sum(axis=0)
    shift = int(np.argmax(corr))
    # ours[x] ~ ref[x - shift]
    r = np.roll(r, shift, axis=1)
    rv = np.roll(rv, shift, axis=1)
    rep["yaw_offset_deg"] = float((shift if shift < GW / 2 else shift - GW) * 360 / GW)

    both = ov & rv
    # ---- dense flow ours -> ref (geometry agreement)
    lo = to_lin(o)
    lr = to_lin(r)
    m_o = np.median(lo[both], axis=0)
    m_r = np.median(lr[both], axis=0)
    rep["median_linear_rgb_ours"] = m_o.tolist()
    rep["median_linear_rgb_ref"] = m_r.tolist()
    rep["brightness_ratio_ours_over_ref_EV"] = float(np.log2(m_o.mean() / m_r.mean()))
    rep["white_balance_ours_rgb_over_g"] = (m_o / m_o[1]).tolist()
    rep["white_balance_ref_rgb_over_g"] = (m_r / m_r[1]).tolist()

    def gray8(lin, med):
        x = np.clip(lin / (4 * med.mean()), 0, 1) ** (1 / 2.2)
        return (x.mean(axis=2) * 255).astype(np.uint8)
    go8, gr8 = gray8(lo, m_o), gray8(lr, m_r)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(go8, gr8, None)
    mag = np.linalg.norm(flow, axis=2)
    # textured areas only (flow is meaningless in flat sky)
    tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(go8.astype(np.float32), cv2.CV_32F)), (0, 0), 3) > 4
    sel = both & tex
    sel[: int(GH * 0.15)] = False
    sel[int(GH * 0.95):] = False
    to_full = ours_full.shape[1] / GW
    rep["flow_px_fullres_median"] = float(np.median(mag[sel]) * to_full)
    rep["flow_px_fullres_p90"] = float(np.percentile(mag[sel], 90) * to_full)
    rep["flow_mean_dx_dy_fullres"] = (flow[sel].mean(axis=0) * to_full).tolist()
    # per latitude band
    bands = {}
    for lat0, lat1 in [(60, 30), (30, 0), (0, -30), (-30, -60), (-60, -85)]:
        r0 = int((90 - lat0) / 180 * GH)
        r1 = int((90 - lat1) / 180 * GH)
        s = sel[r0:r1]
        if s.sum() > 100:
            bands[f"{lat0}..{lat1}"] = round(float(np.median(mag[r0:r1][s]) * to_full), 2)
    rep["flow_median_by_lat_fullres_px"] = bands

    # ---- remove the best global rotation (horizon tilt / heading), then measure local residuals
    def dirs(x, y):
        lon = (x + 0.5) / GW * 2 * np.pi - np.pi
        lat = np.pi / 2 - (y + 0.5) / GH * np.pi
        return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)
    yy, xx = np.nonzero(sel)
    pick = np.random.default_rng(0).choice(len(yy), min(60000, len(yy)), replace=False)
    yy, xx = yy[pick], xx[pick]
    fx, fy = flow[yy, xx, 0], flow[yy, xx, 1]
    P = dirs(xx.astype(np.float64), yy.astype(np.float64))
    Q = dirs(xx + fx.astype(np.float64), yy + fy.astype(np.float64))
    w = np.ones(len(P))
    for _ in range(6):  # robust Kabsch
        Hm = (P * w[:, None]).T @ Q
        U, _, Vt = np.linalg.svd(Hm)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Rg = Vt.T @ D @ U.T
        res = np.linalg.norm(P @ Rg.T - Q, axis=1)
        k = 2.5 * np.median(res) + 1e-9
        w = np.where(res < k, 1.0, k / res)
    ang = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
    px_per_rad = ours_full.shape[1] / (2 * np.pi)
    res_px = res * px_per_rad
    rep["global_rotation_between_panos_deg"] = float(ang)
    rep["local_residual_after_global_rotation_fullres_px_median"] = float(np.median(res_px))
    rep["local_residual_after_global_rotation_fullres_px_p90"] = float(np.percentile(res_px, 90))
    lat_s = np.degrees(np.pi / 2 - (yy + 0.5) / GH * np.pi)
    rb = {}
    for lat0, lat1 in [(60, 30), (30, 0), (0, -30), (-30, -60), (-60, -85)]:
        s = (lat_s <= lat0) & (lat_s > lat1)
        if s.sum() > 100:
            rb[f"{lat0}..{lat1}"] = round(float(np.median(res_px[s])), 2)
    rep["local_residual_by_lat_fullres_px"] = rb
    # residual heatmap
    rmap = np.zeros((GH, GW), np.float32)
    rmap[yy, xx] = res_px
    cnt = np.zeros((GH, GW), np.float32)
    cnt[yy, xx] = 1
    rmap = cv2.GaussianBlur(rmap, (0, 0), 6) / np.maximum(cv2.GaussianBlur(cnt, (0, 0), 6), 1e-6)
    hm2 = cv2.applyColorMap((np.clip(rmap / 10, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    hm2[cv2.GaussianBlur(cnt, (0, 0), 6) < 0.002] //= 4
    cv2.imwrite(os.path.join(a.outdir, "residual_heatmap.jpg"), cv2.resize(hm2, (2048, 1024)))

    # ---- visuals
    def disp(lin, med, ref_med):
        return (np.clip(lin / med.mean() * ref_med.mean(), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    vis_o = cv2.resize((o >> 8).astype(np.uint8), (2048, 1024), interpolation=cv2.INTER_AREA)
    vis_r = cv2.resize((r >> 8).astype(np.uint8), (2048, 1024), interpolation=cv2.INTER_AREA)
    lab = lambda im, t: cv2.putText(im.copy(), t, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 0), 3)
    cv2.imwrite(os.path.join(a.outdir, "overview.jpg"),
                np.vstack([lab(vis_o, "DronePano"), lab(vis_r, "PanoramaStudio (aligned)")])[:, :, ::-1],
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    hm = np.clip(mag * to_full / 10, 0, 1)
    hm = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    hm[~sel] = (hm[~sel] * 0.25).astype(np.uint8)
    cv2.imwrite(os.path.join(a.outdir, "flow_heatmap.jpg"), cv2.resize(hm, (2048, 1024)))

    # ---- full-res detail crops at matching locations
    crops = []
    Wo, Ho = ours_full.shape[1], ours_full.shape[0]
    Wr, Hr = ref_full.shape[1], ref_full.shape[0]
    for (fx, lat) in [(0.30, -35), (0.45, -15), (0.62, -55), (0.80, -20), (0.15, -70), (0.55, 2)]:
        ox = int(fx * Wo)
        oy = int((90 - lat) / 180 * Ho)
        rx = int(((fx - shift / GW) % 1.0) * Wr)
        ry = int((top - lat) / (top + 90) * Hr)
        cs = 600
        co = ours_full[max(0, oy - cs // 2):oy + cs // 2, max(0, ox - cs // 2):ox + cs // 2]
        cr = ref_full[max(0, ry - cs // 2):ry + cs // 2, max(0, rx - cs // 2):rx + cs // 2]
        if co.shape[:2] != (cs, cs) or cr.shape[:2] != (cs, cs):
            continue
        a8 = (co >> 8).astype(np.uint8)
        b8 = (cr >> 8).astype(np.uint8)
        crops.append(np.hstack([lab(a8, "ours"), np.full((cs, 8, 3), 255, np.uint8), lab(b8, "ref")]))
    if crops:
        cv2.imwrite(os.path.join(a.outdir, "detail_crops.jpg"), np.vstack(crops)[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(a.outdir, "compare.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

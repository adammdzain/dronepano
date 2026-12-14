"""End-to-end pipeline: folder of DJI DNGs -> 16-bit equirectangular TIFF."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .align import align, detect_features
from .camera import Lens, rotation_to_ypr
from . import sysinfo
from .develop import cache_key, develop_cached, developed_path, load_clip, load_developed
from .export import (dng_headroom_stops, linear_encode_u16, srgb_encode_u16, u16_to_u8, write_dng, write_jpeg,
                     write_tiff)
from .meta import read_frame_meta
from .skyfill import fill_missing
from .render import (Projector, PyramidAccumulator, exif_gains, exposure_quality, fit_light_drift,
                     fit_odd_frames,
                     fit_residual_vignetting, footprint, refine_gains, vignetting_correction_map, wrap_pieces)


@dataclass
class Options:
    width: int | None = None        # output width (height = width/2); None = native resolution
    levels: int = 7                 # multiband levels
    ev: float = 0.0                 # global exposure adjustment (0 = neutral)
    exposure: str = "auto"          # auto (EXIF + light drift; overlaps if EXIF missing) | exif | overlap | none
    highlights: str = "auto"        # auto (roll-off only if exposure varies) | clip | compress
    refine_vignetting: bool = True
    clip_aware: bool = True         # avoid clipped pixels in seams, fill them before blending
    workers: int = 4
    preview_width: int = 4096
    interpolation: str = "bicubic"  # bicubic | bilinear | lanczos
    bit_depth: int = 16             # 16 | 8
    fmt: str = "tiff"               # tiff | jpeg (always 8-bit) | dng (linear, always 16-bit)
    heading: float = 0.0            # compass direction at the image centre (0 = north, 180 = south)
    missing_sky: str = "black"      # black | blend (match edge colours, smooth) | solid (single edge colour)


INTERP = {"bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR, "lanczos": cv2.INTER_LANCZOS4}
STAGES = [("load", 0.01), ("develop", 0.10), ("align", 0.17), ("photometric", 0.06), ("seams", 0.12),
          ("blend", 0.40), ("encode", 0.14)]


class Cancelled(Exception):
    pass


def default_cache_dir():
    return os.path.join(sysinfo.app_data_dir(), "cache")


OUR_DNG = re.compile(r"_360(_\d+px)?_16bit\.dng$", re.IGNORECASE)


def list_dngs(folder: str) -> list[str]:
    """DNG files in a folder (case-insensitive extension, no duplicates on any OS)."""
    try:
        names = [e.name for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(".dng")
                 and not e.name.startswith("._")  # skip macOS AppleDouble files on exFAT cards
                 and not OUR_DNG.search(e.name)]  # our own panorama DNG export saved next to the frames
    # shortcut: matched by default file name only; a renamed export in the frames folder would still be listed
    except OSError:
        return []
    return [os.path.join(folder, n) for n in sorted(names, key=str.lower)]


def default_output_path(folder: str, opt: "Options") -> str:
    base = os.path.basename(os.path.normpath(folder))
    size = f"_{opt.width}px" if opt.width else ""  # full resolution has no size tag
    if opt.fmt == "jpeg":
        return os.path.join(folder, f"{base}_360{size}.jpg")
    if opt.fmt == "dng":
        return os.path.join(folder, f"{base}_360{size}_16bit.dng")
    return os.path.join(folder, f"{base}_360{size}_{opt.bit_depth}bit.tif")


def prune_cache(cache_dir: str, max_gb: float = 8.0, keep: set | None = None) -> float:
    """Delete least-recently-used cache files beyond max_gb. Returns GB freed."""
    keep = keep or set()
    try:
        files = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(cache_dir) if e.is_file()]
    except OSError:
        return 0.0
    total = sum(f[1] for f in files)
    freed = 0
    for mt, sz, path in sorted(files):
        if total - freed <= max_gb * 2 ** 30:
            break
        if os.path.normcase(path) in keep:
            continue
        try:
            os.remove(path)
            freed += sz
        except OSError:
            pass
    return freed / 2 ** 30


def cache_size_gb(cache_dir: str) -> float:
    try:
        return sum(e.stat().st_size for e in os.scandir(cache_dir) if e.is_file()) / 2 ** 30
    except OSError:
        return 0.0


def _features_job(args):
    meta, cache = args
    return detect_features(load_developed(meta, cache))


class Pipeline:
    def __init__(self, folder: str, out_path: str | None = None, options: Options | None = None,
                 cache_dir: str | None = None, log=print, progress=None, cancel_event: threading.Event | None = None):
        self.folder = folder
        self.opt = options or Options()
        if self.opt.fmt == "jpeg":
            self.opt.bit_depth = 8
        elif self.opt.fmt == "dng":
            self.opt.bit_depth = 16
        self.cache = cache_dir or default_cache_dir()
        self.out_path = out_path or default_output_path(folder, self.opt)
        self.log = log
        self._progress_cb = progress or (lambda stage, frac: None)
        self.cancel_event = cancel_event or threading.Event()
        self.timings = {}

    def progress(self, stage, frac):
        if self.cancel_event.is_set():
            raise Cancelled()
        self._progress_cb(stage, frac)

    # ------------------------------------------------------------------ stages
    def load(self):
        files = list_dngs(self.folder)
        if len(files) < 2:
            raise FileNotFoundError(f"need at least 2 DNG files, found {len(files)} in {self.folder}")
        self.metas = []
        for k, f in enumerate(files):
            self.metas.append(read_frame_meta(f))
            self.progress("load", (k + 1) / len(files))
        self.log(f"{len(self.metas)} frames, model {self.metas[0].model}")

    def develop(self):
        t = time.time()
        n = len(self.metas)
        with ProcessPoolExecutor(self.opt.workers) as ex:
            futs = [ex.submit(develop_cached, m, self.cache) for m in self.metas]
            try:
                for k, fu in enumerate(futs):
                    fu.result()
                    self.progress("develop", (k + 1) / n)
            except Cancelled:
                for fu in futs:
                    fu.cancel()
                raise
        # Frame size comes from the developed images (4032x3024 on a Mini 3 Pro, 4000x3000 on others…)
        sizes = {np.load(developed_path(m, self.cache), mmap_mode="r").shape[:2] for m in self.metas}
        if len(sizes) != 1:
            raise ValueError(f"frames have different sizes {sorted(sizes)} — is this one panorama from one camera?")
        self.frame_h, self.frame_w = sizes.pop()
        self.timings["develop"] = time.time() - t

    def _align_cache_path(self):
        h = hashlib.sha1("|".join(cache_key(m) for m in self.metas).encode() + b"|align-v2").hexdigest()[:16]
        return os.path.join(self.cache, f"align_{h}.pkl")

    def align(self):
        t = time.time()
        ap = self._align_cache_path()
        if os.path.exists(ap):
            try:
                with open(ap, "rb") as fh:
                    d = pickle.load(fh)
                self.R, self.lens, self.align_report = d["R"], Lens(**d["lens"]), d["report"]
                self.log(f"alignment reused from cache (rms {self.align_report['rms_px']:.2f}px)")
                self.progress("align", 1.0)
                self.timings["align"] = time.time() - t
                return
            except Exception:
                pass
        with ProcessPoolExecutor(self.opt.workers) as ex:
            futs = [ex.submit(_features_job, (m, self.cache)) for m in self.metas]
            self.features = []
            try:
                for k, fu in enumerate(futs):
                    self.features.append(fu.result())
                    self.progress("align", 0.4 * (k + 1) / len(futs))
            except Cancelled:
                for fu in futs:
                    fu.cancel()
                raise
        m0 = self.metas[0]
        f35 = m0.focal_35mm or 24.0
        w, h = self.frame_w, self.frame_h
        lens = Lens(f=f35 * np.hypot(w, h) / np.hypot(36, 24), cx=w / 2, cy=h / 2, width=w, height=h)
        self.R, self.lens, self.align_report = align(self.metas, self.features, lens, log=self.log)
        del self.features
        try:
            with open(ap, "wb") as fh:
                pickle.dump(dict(R=self.R, lens=self.lens.to_dict(), report=self.align_report), fh)
        except OSError:
            pass
        self.progress("align", 1.0)
        self.timings["align"] = time.time() - t

    def _capture_times(self) -> np.ndarray:
        """Capture time per frame in seconds from EXIF; falls back to file order (DJI shoots in sequence)."""
        ts = [m.capture_time for m in self.metas]
        if all(x is not None for x in ts) and np.ptp(ts) > 0:
            return np.array(ts, float) - min(ts)
        return np.arange(len(self.metas), dtype=float)

    def render(self):
        t = time.time()
        opt = self.opt
        L = opt.levels
        q = 2 ** L
        native = 2 * np.pi * self.lens.f
        W = opt.width or int(round(native / (2 * q))) * 2 * q
        W = int(round(W / (2 * q))) * 2 * q
        H = W // 2
        M = 8 * q
        Wc = W + 2 * M
        self.W, self.H = W, H
        self.log(f"output {W}x{H} (native {native:.0f}px wide), multiband levels {L}")
        projs = [Projector(R, self.lens, W, H, heading=opt.heading) for R in self.R]
        fps = [footprint(p) for p in projs]
        n = len(projs)

        # ---- photometric inputs: 1/8-res frames ("recorded" = before exposure gain) + clip masks
        s = 1 / 8
        lumw = np.array([.2126, .7152, .0722], np.float32)
        smalls, clips_half, clips_small = [], [], []
        for i, m in enumerate(self.metas):
            sm = cv2.resize(load_developed(m, self.cache), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            c = load_clip(m, self.cache)
            if c is None:
                c = np.zeros((self.lens.height // 2, self.lens.width // 2), np.uint8)
            smalls.append(sm)
            clips_half.append(c)
            clips_small.append(cv2.resize(c.astype(np.float32), (sm.shape[1], sm.shape[0]),
                                          interpolation=cv2.INTER_AREA) > 0.02)
            self.progress("photometric", 0.3 * (i + 1) / n)
        g_exif = exif_gains(self.metas)
        ev_spread = float(np.ptp(np.log2(g_exif)))
        self.exposure_varied = ev_spread > 0.1
        self.log(f"EXIF exposure spread {ev_spread:.2f} EV" + (" (variable exposure)" if self.exposure_varied
                                                              else " (locked exposure)"))

        # residual vignetting (joint fit with per-frame exposure offsets, clipped pixels excluded)
        self.vig_corr = None
        self.vig_coef = np.zeros(3)
        if opt.refine_vignetting:
            lum = [cv2.GaussianBlur(sm @ lumw, (0, 0), 1.5) for sm in smalls]
            self.vig_coef = fit_residual_vignetting(lum, s, self.R, self.lens, gains=g_exif,
                                                    clips=clips_small, log=self.log)
            self.vig_corr = vignetting_correction_map(self.vig_coef, self.lens)
            vs = cv2.resize(self.vig_corr, (smalls[0].shape[1], smalls[0].shape[0]), interpolation=cv2.INTER_AREA)
            smalls = [sm * vs[:, :, None] for sm in smalls]
            del lum
        rec_lum = [np.ascontiguousarray(sm @ lumw) for sm in smalls]

        # low-res equirect renders of every frame (for exposure refinement + clip-fill consensus)
        lw, lh = 1024, 512
        lr_img, lr_w, lr_clip, lr_rec = [], [], [], []
        for i in range(n):
            pl = Projector(self.R[i], self.lens, lw, lh, heading=opt.heading)
            mx, my, w = pl.maps(0, lw, 0, lh)
            sx, sy = (mx + 0.5) * s - 0.5, (my + 0.5) * s - 0.5
            lr_img.append(cv2.remap(smalls[i], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            lr_rec.append(cv2.remap(rec_lum[i], sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            lr_clip.append(cv2.remap(clips_small[i].astype(np.uint8), sx, sy, cv2.INTER_NEAREST) > 0)
            lr_w.append(w)
        mode = opt.exposure
        self.light_drift_ev, self.light_drift_applied = 0.0, False
        self.odd_frames = []
        if mode == "none":
            self.gains = np.ones(n)
        elif mode == "overlap":
            self.gains = refine_gains(lr_rec, lr_w, lr_clip, np.ones(n), max_ev=2.0, log=self.log)
        else:
            # EXIF exposure is accurate to a few % on DJI; overlap statistics are not (moving clouds,
            # flare): on a locked-exposure set they suggest +-0.2 EV corrections that are pure bias.
            # Overlap matching is therefore only used when EXIF exposure data is missing.
            have_exif = all(m.exposure_time and m.iso and m.fnumber for m in self.metas)
            if have_exif or mode == "exif":
                self.gains = g_exif
                if mode == "auto":
                    # EXIF undoes the camera's own exposure changes, not changes of the light itself
                    times = self._capture_times()
                    f, self.light_drift_ev, self.light_drift_applied = fit_light_drift(
                        lr_rec, lr_w, lr_clip, self.gains, times, log=self.log)
                    self.gains = self.gains * f
                    # single frames whose real exposure differs from the recorded settings
                    f, fixed = fit_odd_frames(lr_rec, lr_w, lr_clip, self.gains, log=self.log,
                                              names=[m.name for m in self.metas])
                    self.gains = self.gains * f
                    self.odd_frames = [(self.metas[k].name, round(e, 3)) for k, e in fixed]
            else:
                self.log("no EXIF exposure data: matching exposure from overlaps")
                self.gains = refine_gains(lr_rec, lr_w, lr_clip, np.ones(n), max_ev=2.0, log=self.log)
        self.log(f"exposure gains {self.gains.min():.3f}..{self.gains.max():.3f} (mode {mode})")
        rel_gain = self.gains / np.max(self.gains)
        # for seam selection, avoid a wide zone around clipped areas so seams stay out of flare/halos
        # (frames differ most there); the exact masks are still used for the clip fill.
        clips_near = [cv2.dilate(c, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) for c in clips_half]
        # consensus low-res panorama: fills clipped regions so they cannot bleed into the blend
        num = np.zeros((lh, lw, 3), np.float32)
        den = np.zeros((lh, lw), np.float32)
        for i in range(n):
            qw = lr_w[i] * (exposure_quality(lr_rec[i], lr_clip[i], rel_gain[i]) if opt.clip_aware else 1.0)
            num += lr_img[i] * (self.gains[i] * qw)[:, :, None]
            den += qw
        consensus = num / np.maximum(den, 1e-9)[:, :, None]
        del num, den, lr_img, lr_w, lr_clip, lr_rec
        self.progress("photometric", 1.0)

        # ---- seam labels: centre-weighted Voronoi x exposure quality (avoid clipped / very dark pixels)
        best = np.zeros((H, W), np.float32)
        label = np.full((H, W), 255, np.uint8)
        CH = 1024
        for i, p in enumerate(projs):
            fp = fps[i]
            if fp is None:
                continue
            x0, x1, y0, y1, pole = fp
            pieces = [(0, W)] if pole else wrap_pieces(x0, x1, 0, W, W)
            for (a, b) in pieces:
                for ya in range(y0, y1, CH):
                    yb = min(y1, ya + CH)
                    mx, my, w = p.maps(a, b, ya, yb)
                    rl = cv2.remap(rec_lum[i], (mx + 0.5) * s - 0.5, (my + 0.5) * s - 0.5, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                    cl = cv2.remap(clips_near[i], (mx + 0.5) * 0.5 - 0.5, (my + 0.5) * 0.5 - 0.5,
                                   cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
                    if opt.clip_aware:
                        w *= exposure_quality(rl, cl, rel_gain[i])
                    del mx, my, rl, cl
                    bv = best[ya:yb, a:b]
                    upd = w > bv
                    bv[upd] = w[upd]
                    label[ya:yb, a:b][upd] = i
            self.progress("seams", (i + 1) / n)
        del best, rec_lum, smalls
        covered = label != 255
        self.log(f"coverage {covered.mean() * 100:.1f}% of sphere")

        # ---- multiband blending into a horizontally padded canvas (seamless 360° wrap)
        acc = PyramidAccumulator(Wc, H, L)
        margin = 4 * q
        n_filled = 0
        n_clip_used = 0
        for i, p in enumerate(projs):
            fp = fps[i]
            if fp is None:
                continue
            x0, x1, y0, y1, pole = fp
            img = load_developed(self.metas[i], self.cache)
            img *= self.gains[i]
            if self.vig_corr is not None:
                img *= self.vig_corr[:, :, None]
            cpieces = [(0, Wc)] if pole else wrap_pieces(x0 + M, x1 + M, 0, Wc, W)
            for (ca, cb) in cpieces:
                cols = (np.arange(ca, cb) - M) % W
                lab = label[y0:y1][:, cols]
                ys, xs = np.nonzero(lab == i)
                if len(ys) == 0:
                    continue
                rx0 = max(0, (ca + xs.min() - margin) // q * q)
                rx1 = min(Wc, -(-(ca + xs.max() + 1 + margin) // q) * q)
                ry0 = max(0, (y0 + ys.min() - margin) // q * q)
                ry1 = min(H, -(-(y0 + ys.max() + 1 + margin) // q) * q)
                del ys, xs, lab
                mask = (label[ry0:ry1][:, (np.arange(rx0, rx1) - M) % W] == i).astype(np.float32)
                mx, my, _ = p.maps(rx0 - M, rx1 - M, ry0, ry1)
                warped = cv2.remap(img, mx, my, INTERP.get(opt.interpolation, cv2.INTER_CUBIC),
                                   borderMode=cv2.BORDER_REPLICATE)
                cl = cv2.remap(clips_half[i], (mx + 0.5) * 0.5 - 0.5, (my + 0.5) * 0.5 - 0.5,
                               cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
                del mx, my
                n_clip_used += int((cl & (mask > 0)).sum())
                # Fill clipped pixels only where this frame is NOT the chosen source, so they cannot bleed
                # into neighbours through the low-frequency bands. Where it is the chosen source (every frame
                # clipped there), keep its own sharp data: a low-res fill would blur it.
                cl &= mask == 0
                if opt.clip_aware and cl.any():
                    cxs = ((np.arange(rx0, rx1) - M + 0.5) / W * lw - 0.5).astype(np.float32)
                    cys = ((np.arange(ry0, ry1) + 0.5) / H * lh - 0.5).astype(np.float32)
                    cmx = np.ascontiguousarray(np.broadcast_to(cxs[None, :], cl.shape))
                    cmy = np.ascontiguousarray(np.broadcast_to(cys[:, None], cl.shape))
                    croi = cv2.remap(consensus, cmx, cmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                    warped[cl] = croi[cl]
                    n_filled += int(cl.sum())
                    del croi, cmx, cmy
                del cl
                acc.add(warped, mask, rx0, ry0)
                del warped, mask
            self.progress("blend", (i + 1) / n)
            del img
        self.progress("blend", 1.0)
        res = acc.collapse()
        del acc
        self.clipped_source_pct = 100.0 * n_clip_used / max(1, int(covered.sum()))
        self.log(f"output pixels taken from clipped sensor data: {self.clipped_source_pct:.3f}%")
        self.timings["render"] = time.time() - t

        # ---- encode
        t = time.time()
        out = np.empty((H, W, 3), np.uint16)
        compress = opt.highlights == "compress" or (opt.highlights == "auto" and self.exposure_varied)
        dng = opt.fmt == "dng"
        if dng:  # linear data, EV baked in, no roll-off or clipping (within the headroom)
            stops = dng_headroom_stops(res[::4, M:M + W:4] * 2.0 ** opt.ev)
            self.log(f"DNG: linear, {stops} stop(s) of highlight headroom above white; clip-filled {n_filled} px")
        else:
            self.log(f"highlights: {'smooth roll-off' if compress else 'clip'}; clip-filled {n_filled} px")
        for ya in range(0, H, 512):
            yb = min(H, ya + 512)
            strip = res[ya:yb, M:M + W]
            if dng:
                linear_encode_u16(strip, opt.ev, stops, out=out[ya:yb])
            else:
                srgb_encode_u16(strip, opt.ev, out=out[ya:yb], rolloff=compress)
            out[ya:yb][~covered[ya:yb]] = 0
            self.progress("encode", 0.3 * yb / H)
        del res
        if opt.missing_sky != "black":
            pct = fill_missing(out, covered, opt.missing_sky, dither=opt.bit_depth == 8 or opt.fmt == "jpeg")
            what = "matching edge colours" if opt.missing_sky == "blend" else "a single edge colour"
            self.log(f"missing sky: {pct:.2f}% of the image filled with {what}")
        pw = min(self.opt.preview_width, W)
        prev = cv2.resize(out, (pw, pw // 2), interpolation=cv2.INTER_AREA)
        if dng:  # preview gets the TIFF look
            prev = srgb_encode_u16(prev.astype(np.float32) * (2.0 ** stops / 65535), 0.0, rolloff=compress)
        prev8 = u16_to_u8(prev)
        if opt.bit_depth == 8 or opt.fmt == "jpeg":
            out = u16_to_u8(out)
        self.progress("encode", 0.35)
        os.makedirs(os.path.dirname(os.path.abspath(self.out_path)), exist_ok=True)
        tmp = self.out_path + ".part"
        if opt.fmt == "jpeg":
            write_jpeg(tmp, out, heading=opt.heading)
        elif dng:
            write_dng(tmp, out, stops, heading=opt.heading)
        else:
            write_tiff(tmp, out, heading=opt.heading)
        os.replace(tmp, self.out_path)
        del out
        self.preview_path = os.path.splitext(self.out_path)[0] + "_preview.jpg"
        write_jpeg(self.preview_path, prev8, heading=opt.heading, quality=90)
        self.progress("encode", 1.0)
        self.timings["export"] = time.time() - t

    def write_report(self):
        rep = dict(
            folder=self.folder, output=self.out_path, size=[self.W, self.H],
            lens=self.lens.to_dict(), timings=self.timings,
            align={k: v for k, v in self.align_report.items() if k != "pair_err"},
            frames=[dict(name=m.name, gimbal=[m.yaw, m.pitch, m.roll],
                         solved=list(rotation_to_ypr(R)), gain=float(g))
                    for m, R, g in zip(self.metas, self.R, self.gains)],
            vignetting_coef=[float(c) for c in self.vig_coef],
            exposure_varied=bool(self.exposure_varied),
            light_drift_ev=round(float(self.light_drift_ev), 3),
            light_drift_corrected=bool(self.light_drift_applied),
            odd_frames=[{"name": nm, "ev": e} for nm, e in self.odd_frames],
            clipped_source_pct=float(self.clipped_source_pct),
            peak_memory_gb=round(sysinfo.peak_rss_gb(), 2),
            preview=self.preview_path,
            options=asdict(self.opt),
        )
        p = os.path.splitext(self.out_path)[0] + "_report.json"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1)
        self.report = rep
        self.report_path = p
        return p

    def run(self):
        self.load()
        self.develop()
        self.align()
        self.render()
        return self.write_report()
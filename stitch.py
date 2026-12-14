"""Command-line entry point: python stitch.py <folder-with-DNGs> [-o out.tif] [--width 8192]"""
import argparse
import sys
import time

from dronepano.pipeline import Options, Pipeline


def main():
    ap = argparse.ArgumentParser(description="DJI drone 360° DNG -> equirectangular TIFF / JPEG / DNG")
    ap.add_argument("folder")
    ap.add_argument("-o", "--output")
    ap.add_argument("--width", type=int, help="output width in px (height = width/2)")
    ap.add_argument("--format", choices=["tiff", "jpeg", "dng"], default="tiff",
                    help="dng = linear 16-bit DNG for Lightroom / Camera Raw (highlights above white kept)")
    ap.add_argument("--ev", type=float, default=0.0, help="global exposure adjustment in stops")
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--exposure", choices=["auto", "exif", "overlap", "none"], default="auto",
                    help="per-frame exposure matching: auto = EXIF shutter/ISO/aperture plus a correction for "
                         "light changing during the capture (dawn/dusk) and for single odd frames; exif = EXIF only; overlap = free "
                         "per-frame matching from overlaps")
    ap.add_argument("--highlights", choices=["auto", "clip", "compress"], default="auto",
                    help="auto = smooth highlight roll-off only when exposure varies")
    ap.add_argument("--no-vignette-refine", action="store_true")
    ap.add_argument("--missing-sky", choices=["black", "blend", "solid"], default="black",
                    help="area no frame covered: black, blend = match edge colours (smooth), solid = one edge colour")
    a = ap.parse_args()
    t0 = time.time()
    last = {}

    def progress(stage, frac):
        pct = int(frac * 10)
        if last.get(stage) != pct:
            last[stage] = pct
            print(f"  [{stage}] {frac * 100:.0f}%", flush=True)

    p = Pipeline(a.folder, a.output, Options(fmt=a.format, width=a.width, ev=a.ev, levels=a.levels, exposure=a.exposure, highlights=a.highlights,
                                                   refine_vignetting=not a.no_vignette_refine,
                                                   missing_sky=a.missing_sky), progress=progress)
    rep = p.run()
    print(f"done in {time.time() - t0:.0f}s -> {p.out_path}\nreport: {rep}\ntimings: {p.timings}")


if __name__ == "__main__":
    sys.exit(main())

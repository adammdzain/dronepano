"""DronePano as a native macOS app.

Starts the DronePano server inside this process (on 127.0.0.1, a free port) and shows the
existing web UI in a native window (WKWebView via pywebview) instead of an external browser.
Closing the window quits the app.

Also used as the entry point of the bundled DronePano.app:
    DronePano.app/Contents/MacOS/DronePano                       # normal app (window)
    DronePano.app/Contents/MacOS/DronePano --selftest            # check the bundle, print OK/FAIL
    DronePano.app/Contents/MacOS/DronePano --stitch <folder> ... # command-line stitch (stitch.py args)
"""
import multiprocessing
import os
import sys

# Must come first: in the bundled app, ProcessPoolExecutor workers re-launch this executable.
# freeze_support() turns those launches into workers instead of opening another window.
if __name__ == "__main__":
    multiprocessing.freeze_support()

import threading  # noqa: E402
import time  # noqa: E402

APP_NAME = "DronePano"
LOG_DIR = os.path.expanduser(f"~/Library/Logs/{APP_NAME}")


def _redirect_output_to_log():
    """A double-clicked .app has no terminal: send prints and tracebacks to a log file."""
    if sys.stdout is not None and sys.stdout.isatty():
        return
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, "DronePano.log")
        if os.path.exists(path) and os.path.getsize(path) > 5 * 2 ** 20:
            os.replace(path, path + ".1")
        fh = open(path, "a", buffering=1, encoding="utf-8")
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start =====\n")
        sys.stdout = sys.stderr = fh
    except OSError:
        pass


def selftest() -> int:
    """Exercise every native library the pipeline needs, from inside the bundle."""
    import tempfile
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"OK    {name}{': ' + str(detail) if detail else ''}", flush=True)
        except Exception as e:
            ok = False
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)

    def t_imports():
        import cv2, flask, rawpy, scipy, tifffile, imagecodecs, PIL, webview  # noqa: F401,E401
        from dronepano import __version__, align, develop, export, inspect_folder, meta, pipeline, render, server  # noqa
        return f"dronepano {__version__}, numpy {np.__version__}, cv2 {cv2.__version__}, rawpy {rawpy.__version__}"

    def t_sift():
        import cv2
        img = (np.random.default_rng(0).random((400, 400)) * 255).astype(np.uint8)
        kp = cv2.SIFT_create(nfeatures=200).detect(img, None)
        return f"{len(kp)} keypoints"

    def t_tiff():
        from dronepano.export import write_tiff
        import tifffile
        p = os.path.join(tempfile.mkdtemp(), "t.tif")
        a = (np.random.default_rng(1).random((64, 128, 3)) * 65535).astype(np.uint16)
        write_tiff(p, a)
        b = tifffile.imread(p)
        assert (a == b).all(), "LZW round trip mismatch"
        return "16-bit LZW + ICC + XMP round trip"

    def t_jpeg():
        from dronepano.export import write_jpeg
        p = os.path.join(tempfile.mkdtemp(), "t.jpg")
        write_jpeg(p, np.zeros((8, 16, 3), np.uint8))
        return f"{os.path.getsize(p)} bytes"

    def t_dng():
        # LibRaw must read back our linear DNG: same colours after undoing the headroom, panorama not taken as a frame
        from dronepano.export import dng_headroom_stops, linear_encode_u16, write_dng
        from dronepano.pipeline import list_dngs
        import rawpy
        d = tempfile.mkdtemp()
        p = os.path.join(d, "100_0001_360_16bit.dng")
        lin = np.zeros((64, 128, 3), np.float32)
        lin[:32] = (0.6, 0.1, 0.05)
        lin[32:] = (2.5, 2.5, 2.5)  # highlight above white
        stops = dng_headroom_stops(lin)
        assert stops == 2, stops
        write_dng(p, linear_encode_u16(lin, 0.0, stops, np.empty(lin.shape, np.uint16)), stops)
        with rawpy.imread(p) as r:
            got = r.postprocess(output_color=rawpy.ColorSpace.sRGB, gamma=(1, 1), no_auto_bright=True,
                                use_camera_wb=True, output_bps=16, user_flip=0) / 65535 * 2 ** stops
        assert np.allclose(got[16, 64], (0.6, 0.1, 0.05), atol=0.01), got[16, 64]
        assert np.allclose(got[48, 64], 2.5, atol=0.03), got[48, 64]
        assert b"GPano:ProjectionType" in open(p, "rb").read(), "no 360 tag"
        assert list_dngs(d) == [], "export listed as a source frame"
        return f"linear DNG round trip, {stops} stops headroom"

    def t_scipy():
        from scipy.optimize import least_squares
        r = least_squares(lambda x: x - 3.0, [0.0])
        return f"x={r.x[0]:.3f}"

    def t_pool():
        with ProcessPoolExecutor(2) as ex:
            return f"worker processes returned {sorted(ex.map(abs, [-1, -2]))}"

    def t_web():
        from dronepano.server import WEB_DIR
        missing = [f for f in ("index.html", "app.js", "viewer.js", "style.css")
                   if not os.path.isfile(os.path.join(WEB_DIR, f))]
        assert not missing, f"missing {missing} in {WEB_DIR}"
        return WEB_DIR

    for name, fn in [("imports", t_imports), ("opencv SIFT", t_sift), ("TIFF export", t_tiff), ("DNG export", t_dng),
                     ("JPEG export", t_jpeg), ("scipy", t_scipy), ("process pool", t_pool), ("web UI files", t_web)]:
        check(name, fn)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    return 0 if ok else 1


def run_app() -> int:
    _redirect_output_to_log()
    import webview
    from werkzeug.serving import make_server

    from app import free_port
    from dronepano import __version__
    from dronepano.server import create_app

    port = free_port(8765)
    flask_app = create_app(port)
    jobs = flask_app.config["jobs"]
    srv = make_server("127.0.0.1", port, flask_app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True, name="http").start()
    url = f"http://127.0.0.1:{port}/"
    print(f"DronePano {__version__} serving {url}", flush=True)

    def busy() -> bool:
        return any(j["status"] in ("running", "queued") for j in jobs.snapshot())

    window = webview.create_window(
        APP_NAME, url, width=1440, height=940, min_size=(900, 640), background_color="#0f1216",
        text_select=True)

    def on_closing():
        # Only ask when quitting would throw away work; otherwise close straight away.
        window.confirm_close = busy()

    window.events.closing += on_closing
    webview.start(localization={
        "global.quitConfirmation": "A panorama is still being stitched. Quit and cancel it?",
        "global.quit": "Quit",
    })

    # Window closed: cancel work, let worker processes stop, shut the server down.
    for j in jobs.snapshot():
        if j["status"] in ("running", "queued"):
            jobs.cancel(j["id"])
    deadline = time.time() + 10
    while busy() and time.time() < deadline:
        time.sleep(0.2)
    srv.shutdown()
    print("quit", flush=True)
    os._exit(0)  # daemon threads (job worker, SSE streams) would otherwise keep the process alive


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        return selftest()
    if len(sys.argv) > 1 and sys.argv[1] == "--stitch":
        import stitch
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        return stitch.main()
    return run_app()


if __name__ == "__main__":
    sys.exit(main())

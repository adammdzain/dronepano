"""DronePano web app launcher.

    python app.py              # starts the local server and opens your browser
    python app.py --port 9000 --no-browser

Works on Windows, macOS and Linux. The server only listens on this computer (127.0.0.1).
"""
import argparse
import multiprocessing
import socket
import sys
import threading
import webbrowser


def free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port found")


def main():
    ap = argparse.ArgumentParser(description="DronePano — DJI 360° DNG stitcher (web UI)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    from werkzeug.serving import make_server

    from dronepano import __version__
    from dronepano.server import create_app

    port = free_port(a.port)
    app = create_app(port)
    srv = make_server("127.0.0.1", port, app, threaded=True)
    url = f"http://127.0.0.1:{port}/"
    print(f"DronePano {__version__} running at {url}")
    print("Keep this window open while you use the app. Press Ctrl+C to quit.", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())

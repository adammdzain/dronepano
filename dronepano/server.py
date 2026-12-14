"""Local web server for DronePano: folder browser, job queue, live progress (SSE), results.

Binds to 127.0.0.1 only. Requests whose Host header is not this machine are refused
(protects against DNS-rebinding from web pages), and state-changing calls require JSON bodies.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import uuid
from dataclasses import asdict, fields

from flask import Flask, Response, abort, jsonify, request, send_file

from . import __version__, sysinfo
from .inspect_folder import inspect_folder, thumbnail_jpeg
from .pipeline import (STAGES, Cancelled, Options, Pipeline, cache_size_gb, default_cache_dir,
                       default_output_path, list_dngs, prune_cache)

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
SETTINGS_PATH = os.path.join(sysinfo.app_data_dir(), "settings.json")
DEFAULT_SETTINGS = {"cache_max_gb": 10.0, "last_folder": None, "options": {}}


def load_settings() -> dict:
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            return {**DEFAULT_SETTINGS, **json.load(fh)}
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)


def save_settings(s: dict) -> None:
    os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=1)


def options_from_dict(d: dict) -> Options:
    allowed = {f.name: f.type for f in fields(Options)}
    kw = {}
    defaults = Options()
    for k, v in (d or {}).items():
        if k not in allowed or v is None and k != "width":
            continue
        cur = getattr(defaults, k)
        if k == "width":
            kw[k] = int(v) if v else None
        elif isinstance(cur, bool):
            kw[k] = bool(v)
        elif isinstance(cur, int):
            kw[k] = int(v)
        elif isinstance(cur, float):
            kw[k] = float(v)
        else:
            kw[k] = str(v)
    opt = Options(**kw)
    if opt.interpolation not in ("bicubic", "bilinear", "lanczos"):
        opt.interpolation = "bicubic"
    if opt.fmt not in ("tiff", "jpeg", "dng"):
        opt.fmt = "tiff"
    if opt.bit_depth not in (8, 16):
        opt.bit_depth = 16
    if opt.exposure not in ("auto", "exif", "overlap", "none"):
        opt.exposure = "auto"
    if opt.highlights not in ("auto", "clip", "compress"):
        opt.highlights = "auto"
    if opt.missing_sky not in ("black", "blend", "solid"):
        opt.missing_sky = "black"
    opt.levels = min(9, max(4, opt.levels))
    opt.ev = max(-4.0, min(4.0, opt.ev))
    opt.heading = opt.heading % 360
    if opt.width:
        opt.width = max(2048, min(32768, opt.width))
    return opt


# --------------------------------------------------------------------------- jobs

class Job:
    def __init__(self, folder: str, options: Options, out_path: str):
        self.id = uuid.uuid4().hex[:10]
        self.folder = folder
        self.name = os.path.basename(os.path.normpath(folder))
        self.options = options
        self.out_path = out_path
        self.status = "queued"
        self.stage = ""
        self.stage_frac = 0.0
        self.progress = 0.0
        self.log: list[str] = []
        self.created = time.time()
        self.started = None
        self.finished = None
        self.error = None
        self.result = None
        self.mark = {}  # stage -> (time first seen, overall progress then)
        self.cancel_event = threading.Event()

    def to_dict(self, with_log=False):
        # ETA from the size-dependent stages only (seams/blend/encode): the earlier stages are often
        # near-instant thanks to the cache and would make a whole-job estimate far too optimistic.
        eta = None
        t0 = self.mark.get("seams")
        if self.status == "running" and t0 and self.progress - t0[1] > 0.03:
            rate = (self.progress - t0[1]) / max(1e-3, time.time() - t0[0])
            eta = (1 - self.progress) / rate
        d = dict(id=self.id, folder=self.folder, name=self.name, out_path=self.out_path, status=self.status,
                 stage=self.stage, stage_frac=self.stage_frac, progress=self.progress, eta=eta,
                 created=self.created, started=self.started, finished=self.finished, error=self.error,
                 result=self.result, options=asdict(self.options), log_tail=self.log[-6:])
        if with_log:
            d["log"] = self.log
        return d


class JobManager:
    def __init__(self, cache_dir: str, settings: dict):
        self.cache_dir = cache_dir
        self.settings = settings
        self.jobs: list[Job] = []
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.version = 0
        self.worker = threading.Thread(target=self._run, daemon=True, name="stitch-worker")
        self.worker.start()

    def _changed(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def submit(self, job: Job):
        with self.lock:
            self.jobs.append(job)
        self._changed()

    def get(self, jid) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs if j.id == jid), None)

    def cancel(self, jid) -> bool:
        j = self.get(jid)
        if not j:
            return False
        if j.status == "queued":
            j.status = "cancelled"
            j.finished = time.time()
        elif j.status == "running":
            j.cancel_event.set()
            j.log.append("cancelling…")
        self._changed()
        return True

    def remove(self, jid) -> bool:
        with self.lock:
            j = next((x for x in self.jobs if x.id == jid), None)
            if not j or j.status in ("running", "queued"):
                return False
            self.jobs.remove(j)
        self._changed()
        return True

    def snapshot(self):
        with self.lock:
            return [j.to_dict() for j in self.jobs]

    def _next(self) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs if j.status == "queued"), None)

    def _run(self):
        weights = dict(STAGES)
        order = [s for s, _ in STAGES]
        while True:
            job = self._next()
            if job is None:
                time.sleep(0.3)
                continue
            job.status = "running"
            job.started = time.time()
            self._changed()
            last_emit = [0.0]

            def log(msg, job=job):
                job.log.append(f"[{time.time() - job.started:6.1f}s] {msg}")
                self._changed()

            def progress(stage, frac, job=job):
                job.stage, job.stage_frac = stage, float(frac)
                if stage in weights:
                    done = sum(weights[s] for s in order[:order.index(stage)])
                    if stage not in job.mark:
                        job.mark[stage] = (time.time(), done)
                    job.progress = min(0.999, done + weights[stage] * float(frac))
                now = time.time()
                if now - last_emit[0] > 0.25 or frac >= 1.0:
                    last_emit[0] = now
                    self._changed()

            try:
                p = Pipeline(job.folder, job.out_path, job.options, cache_dir=self.cache_dir, log=log,
                             progress=progress, cancel_event=job.cancel_event)
                p.run()
                rep = p.report
                job.result = dict(output=p.out_path, preview=p.preview_path, report=p.report_path,
                                  size=rep["size"], timings=rep["timings"], align_rms_px=rep["align"]["rms_px"],
                                  n_points=rep["align"]["n_points"], unconnected=rep["align"]["unconnected"],
                                  exposure_varied=rep["exposure_varied"],
                                  light_drift_ev=rep["light_drift_ev"], light_drift_corrected=rep["light_drift_corrected"],
                                  odd_frames=rep.get("odd_frames", []),
                                  peak_memory_gb=rep["peak_memory_gb"],
                                  file_size=os.path.getsize(p.out_path))
                job.status = "done"
                job.progress = 1.0
                log(f"saved {p.out_path}")
            except Cancelled:
                job.status = "cancelled"
                job.log.append("cancelled")
            except MemoryError:
                job.status = "error"
                job.error = "Out of memory — choose a smaller output size."
                job.log.append(job.error)
            except Exception as e:  # report and continue with the next job
                job.status = "error"
                job.error = f"{type(e).__name__}: {e}"
                job.log.append(traceback.format_exc())
            finally:
                job.finished = time.time()
                try:
                    part = job.out_path + ".part"
                    if os.path.exists(part):
                        os.remove(part)
                except OSError:
                    pass
                try:
                    freed = prune_cache(self.cache_dir, float(self.settings.get("cache_max_gb", 10)))
                    if freed > 0.01:
                        job.log.append(f"cache trimmed by {freed:.1f} GB")
                except Exception:
                    pass
                self._changed()


# --------------------------------------------------------------------------- app

def create_app(port: int) -> Flask:
    app = Flask(__name__, static_folder=None)
    settings = load_settings()
    cache_dir = default_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    jm = JobManager(cache_dir, settings)
    app.config["jobs"] = jm
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    ram = sysinfo.total_ram_gb()

    @app.before_request
    def _guard():
        if request.host not in allowed_hosts:
            abort(403)
        if request.method == "POST" and not request.is_json:
            abort(415)

    @app.after_request
    def _headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Cache-Control"] = "no-store"
        return resp

    # ---- static UI
    @app.get("/")
    def index():
        return send_file(os.path.join(WEB_DIR, "index.html"))

    @app.get("/static/<path:name>")
    def static_file(name):
        p = os.path.normpath(os.path.join(WEB_DIR, name))
        if not p.startswith(WEB_DIR) or not os.path.isfile(p):
            abort(404)
        return send_file(p)

    # ---- system / settings
    @app.get("/api/system")
    def system():
        return jsonify(version=__version__, platform=sys.platform, ram_gb=round(ram, 1), cpu=sysinfo.cpu_name(),
                       cpus=os.cpu_count(), recommended_width=sysinfo.recommended_width(ram),
                       bytes_per_pixel=sysinfo.BYTES_PER_PIXEL, base_memory_gb=sysinfo.BASE_MEMORY_GB,
                       cache_dir=cache_dir,
                       cache_gb=round(cache_size_gb(cache_dir), 2), settings=settings,
                       defaults=asdict(Options()))

    @app.post("/api/settings")
    def set_settings():
        d = request.get_json()
        if "cache_max_gb" in d:
            settings["cache_max_gb"] = max(1.0, min(500.0, float(d["cache_max_gb"])))
        if "options" in d and isinstance(d["options"], dict):
            settings["options"] = asdict(options_from_dict(d["options"]))
        save_settings(settings)
        return jsonify(settings)

    @app.post("/api/cache/clear")
    def clear_cache():
        if any(j["status"] == "running" for j in jm.snapshot()):
            return jsonify(error="A job is running."), 409
        freed = prune_cache(cache_dir, 0.0)
        return jsonify(freed_gb=round(freed, 2), cache_gb=round(cache_size_gb(cache_dir), 2))

    # ---- browsing
    @app.get("/api/browse")
    def browse():
        path = request.args.get("path") or settings.get("last_folder") or os.path.expanduser("~")
        path = os.path.abspath(os.path.expanduser(path))
        while not os.path.isdir(path):
            parent = os.path.dirname(path)
            if parent == path:
                path = os.path.expanduser("~")
                break
            path = parent
        dirs = []
        try:
            entries = sorted(os.scandir(path), key=lambda e: e.name.lower())
        except OSError as e:
            return jsonify(error=str(e), path=path, roots=sysinfo.browse_roots()), 400
        for e in entries:
            try:
                if e.is_dir() and not e.name.startswith((".", "$")):
                    n = len(list_dngs(e.path))
                    dirs.append(dict(name=e.name, path=e.path, dng_count=n))
            except OSError:
                continue
        parent = os.path.dirname(path)
        return jsonify(path=path, parent=parent if parent != path else None, dirs=dirs,
                       dng_count=len(list_dngs(path)), roots=sysinfo.browse_roots(), sep=os.sep)

    @app.get("/api/inspect")
    def inspect():
        folder = request.args.get("path", "")
        if not os.path.isdir(folder):
            return jsonify(error="Folder not found"), 404
        info = inspect_folder(folder)
        settings["last_folder"] = folder
        try:
            save_settings(settings)
        except OSError:
            pass
        return jsonify(info)

    @app.get("/api/thumb")
    def thumb():
        folder = request.args.get("folder", "")
        name = os.path.basename(request.args.get("name", ""))
        path = os.path.join(folder, name)
        if not name.lower().endswith(".dng") or not os.path.isfile(path):
            abort(404)
        try:
            data = thumbnail_jpeg(path)
        except Exception:
            abort(404)
        resp = Response(data, mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "max-age=3600"
        return resp

    @app.get("/api/output_path")
    def output_path():
        folder = request.args.get("folder", "")
        opt = options_from_dict({"fmt": request.args.get("fmt", "tiff"),
                                 "bit_depth": request.args.get("bit_depth", 16),
                                 "width": request.args.get("width") or None})
        p = default_output_path(folder, opt)
        return jsonify(path=p, exists=os.path.exists(p))

    @app.get("/api/exists")
    def exists():
        p = request.args.get("path", "")
        d = os.path.dirname(os.path.abspath(p)) if p else ""
        return jsonify(exists=os.path.exists(p), dir_ok=os.path.isdir(d) and os.access(d, os.W_OK))

    # ---- jobs
    @app.get("/api/jobs")
    def jobs():
        return jsonify(jobs=jm.snapshot())

    @app.post("/api/jobs")
    def add_job():
        d = request.get_json()
        folder = d.get("folder", "")
        if not os.path.isdir(folder):
            return jsonify(error="Folder not found"), 400
        if len(list_dngs(folder)) < 2:
            return jsonify(error="Folder has fewer than 2 DNG files"), 400
        opt = options_from_dict(d.get("options", {}))
        out = d.get("out_path") or default_output_path(folder, opt)
        out = os.path.abspath(os.path.expanduser(out))
        exts = {"jpeg": (".jpg", ".jpeg"), "dng": (".dng",)}.get(opt.fmt, (".tif", ".tiff"))
        if not out.lower().endswith(exts):
            out = os.path.splitext(out)[0] + exts[0]
        od = os.path.dirname(out)
        if not os.path.isdir(od) or not os.access(od, os.W_OK):
            return jsonify(error=f"Cannot write to {od}"), 400
        job = Job(folder, opt, out)
        jm.submit(job)
        settings["options"] = asdict(opt)
        try:
            save_settings(settings)
        except OSError:
            pass
        return jsonify(job.to_dict())

    @app.get("/api/jobs/<jid>")
    def job_detail(jid):
        j = jm.get(jid)
        if not j:
            abort(404)
        return jsonify(j.to_dict(with_log=True))

    @app.post("/api/jobs/<jid>/cancel")
    def job_cancel(jid):
        return jsonify(ok=jm.cancel(jid))

    @app.post("/api/jobs/<jid>/remove")
    def job_remove(jid):
        return jsonify(ok=jm.remove(jid))

    @app.get("/api/jobs/<jid>/preview")
    def job_preview(jid):
        j = jm.get(jid)
        if not j or not j.result or not os.path.isfile(j.result["preview"]):
            abort(404)
        return send_file(j.result["preview"], mimetype="image/jpeg")

    @app.post("/api/reveal")
    def reveal():
        d = request.get_json()
        jid = d.get("job")
        j = jm.get(jid) if jid else None
        path = (j.result or {}).get("output") if j else None
        if not path or not os.path.exists(path):
            return jsonify(error="File not found"), 404
        sysinfo.reveal(path)
        return jsonify(ok=True)

    @app.get("/api/events")
    def events():
        def stream():
            last = -1
            while True:
                with jm.cond:
                    if jm.version == last:
                        jm.cond.wait(timeout=15)
                    v = jm.version
                if v == last:
                    yield ": keepalive\n\n"
                    continue
                last = v
                yield f"data: {json.dumps({'jobs': jm.snapshot()})}\n\n"
                time.sleep(0.1)
        return Response(stream(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    return app

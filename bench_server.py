"""Bench server v2: run this ON THE BENCH PC. Remote control of every instrument.

    py -3.10 bench_server.py              # real hardware, port 8765
    py -3.10 bench_server.py --no-laser   # devices up, emission stays off
    py -3.10 bench_server.py --sim        # simulators, any machine (no SDKs)
    py -3.10 bench_server.py --no-run     # disable /run (method calls only)

The A100 reaches it over the direct Ethernet link at http://10.0.0.1:8765
(Windows Firewall only lets 10.0.0.2 in). Local scripts use http://127.0.0.1:8765.

Same single-owner idea as onn_server.py, plus:

  * Every v1 endpoint is kept with identical request/response formats
    (/status /frame /forward /slm /slm_lut /exposure /laser /timing_burst
    /metrics /calibrate /upload). They call onn_server.py's own helpers
    (decode_array, encode_array, SLM_WRITE_REPEATS, set_frame_rate,
    continuous_timing_burst...), so v1 fixes carry over automatically.
    tests/test_v1_parity.py fails if onn_server.py gains an endpoint this lacks.
  * GET  /devices  every device and its remotely callable methods
  * POST /call     {"device", "method", "args", "kwargs"}  -> {"result"}
  * POST /run      {"source", "name", "kwargs"}            -> {"result", "stdout"}
                   runs a function from the A100s here, next to the hardware
  * GET  /health   liveness only (no auth, touches no hardware)
  * ONE hardware lock around every instrument action: concurrent clients are
    serialized, a waiting client gets HTTP 423 "bench busy" after its wait.
  * Token is MANDATORY. Source, in order:
        ONN_TOKEN env var -> config/.onn_token -> generated once and saved there.
    Clients send it as the X-ONN-Token header (RemoteONN(url, token=...),
    RemoteBench reads ONN_TOKEN). The value is never printed or logged;
    read it from config/.onn_token, which is gitignored.
  * Audit log: every /call, /run and /laser is appended to data/bench_audit.log.

Shutdown (laser off, DMD freed, SLM blanked) runs on Ctrl+C, Ctrl+Break and
closing the console window. A hard kill (taskkill /F, Stop-Process, Task
Manager "End task") cannot be intercepted by any code: the laser stays in
whatever state it was in. Stop the server with Ctrl+C.
"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import pathlib
import re
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import onn_server as v1
from hardware.base import load_profile
from onn import wire
from onn.forward import ONNForward
from onn.remote_api import (Bench, BenchBusy, HardwareLock, RemoteCallError,
                            error_payload, source_digest)
from onn.tensor_bitmap import to_slm_phase

VERSION = "2.0.0-trackA"
TOKEN_FILE = pathlib.Path("config/.onn_token")
AUDIT_LOG = pathlib.Path("data/bench_audit.log")
DEFAULT_WAIT_S = 120.0

# v1 routes this server must keep (checked by tests/test_v1_parity.py).
V1_GET = ("/status", "/frame")
V1_POST = ("/forward", "/slm", "/upload", "/slm_lut", "/exposure", "/laser",
           "/timing_burst", "/metrics", "/calibrate")


def log(msg):
    """Server console output. Uses the real stdout so /run capture never eats it."""
    sys.__stdout__.write(msg + "\n")
    sys.__stdout__.flush()


def audit(client, action):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {client}  {action}"
    log(f"  [audit] {line}")
    try:
        AUDIT_LOG.parent.mkdir(exist_ok=True)
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def resolve_token():
    tok = os.environ.get("ONN_TOKEN", "").strip()
    if tok:
        return tok, "ONN_TOKEN environment variable", False
    if TOKEN_FILE.exists():
        tok = TOKEN_FILE.read_text().strip()
        if tok:
            return tok, str(TOKEN_FILE), False
    tok = secrets.token_urlsafe(24)
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(tok + "\n")
    return tok, str(TOKEN_FILE), True


# ------------------------------------------------------------ "onn" device
class OnnFacade:
    """The forward pass and the v1 measurement routines, as a callable device."""

    name = "onn"
    REMOTE_METHODS = ("status", "config", "configure", "forward", "metrics",
                      "calibrate", "get_exposure_us", "set_exposure_us",
                      "exposure", "set_slm", "timing_burst")

    def __init__(self, onn, laser, dmd, slm, camera, profile, sim=False):
        self.onn, self.laser, self.dmd, self.slm, self.camera = onn, laser, dmd, slm, camera
        self.profile, self.sim = profile, sim

    def config(self) -> dict:
        """Live forward-pass settings (same fields as v1 /status 'config')."""
        o = self.onn
        return {"profile_path": v1.PROFILE_PATH,
                "detector_roi": list(o.detector_roi) if o.detector_roi else None,
                "detector_grid": list(o.detector_grid),
                "settle_s": o.settle_s,
                "frames_per_input": o.frames_per_input,
                "exposure_us": v1.get_exposure_us(self.camera),
                "timing_burst_version": v1.TIMING_BURST_VERSION}

    def status(self) -> dict:
        return self.config()

    def configure(self, settle_s=None, detector_roi=None, detector_grid=None,
                  frames_per_input=None, normalize_y=None) -> dict:
        """Change forward-pass settings live (not written to the yaml)."""
        o = self.onn
        if settle_s is not None:
            o.settle_s = float(settle_s)
        if detector_roi is not None:
            o.detector_roi = tuple(int(v) for v in detector_roi)
        if detector_grid is not None:
            o.detector_grid = tuple(int(v) for v in detector_grid)
        if frames_per_input is not None:
            o.frames_per_input = int(frames_per_input)
        if normalize_y is not None:
            o.normalize_y = bool(normalize_y)
        return self.config()

    def forward(self, X, keep_frames: bool = False) -> dict:
        """X (T, h, w) or (h, w) -> {"Y": (T, gh, gw), "t_wall", "frames"?}."""
        r = self.onn.forward(np.asarray(X), keep_frames=bool(keep_frames), progress=False)
        out = {"Y": r.Y, "t_wall": r.t_wall}
        if r.frames is not None:
            out["frames"] = r.frames
        return out

    def metrics(self, n: int = 20, warmup: int = 6) -> dict:
        """Interleaved ON/OFF contrast with warm-up discard (v1 /metrics)."""
        return v1.contrast_metric(self.onn, n=int(n), warmup=int(warmup))

    def calibrate(self, target_peak: float = 200.0, n: int = 20, warmup: int = 6,
                  write_yaml: bool = True) -> dict:
        """Exposure sweep -> ROI -> verify, reverting if worse (v1 /calibrate)."""
        return v1.calibrate(self.onn, self.dmd, self.camera, self.profile,
                            target_peak=float(target_peak), n=int(n), warmup=int(warmup),
                            write_yaml=bool(write_yaml) and not self.sim)

    def get_exposure_us(self) -> float:
        return v1.get_exposure_us(self.camera)

    def set_exposure_us(self, us: float) -> bool:
        return v1.set_exposure_us(self.camera, float(us))

    def exposure(self, us=None, slm_frames=None, fps=None) -> dict:
        """Set exposure in us or in whole SLM frames; optionally pin fps (v1 /exposure)."""
        if slm_frames is not None:
            us = float(slm_frames) * v1.SLM_FRAME_US
        else:
            us = float(us)
        took = v1.set_exposure_us(self.camera, us)
        # Applied after the exposure because set_exposure_us resets fps to the maximum.
        if fps is not None:
            v1.set_frame_rate(self.camera, float(fps))
        now = v1.get_exposure_us(self.camera)
        return {"ok": bool(took), "requested_us": us, "exposure_us": now,
                "fps": v1.get_frame_rate(self.camera), "fps_pin": v1._FPS_PIN,
                "slm_frames": now / v1.SLM_FRAME_US, "slm_frame_us": v1.SLM_FRAME_US}

    def set_slm(self, phase=None, blank=False, vmin=None, vmax=None, wrap=None,
                macropixel=None, tile=None, repeats=None, verify=False) -> dict:
        """Numerical phase -> SLM, written SLM_WRITE_REPEATS times by default (v1 /slm)."""
        repeats = max(1, int(v1.SLM_WRITE_REPEATS if repeats is None else repeats))
        if blank:
            rep = self.slm.blank(repeats=repeats)
            out = {"ok": True, "blank": True}
        else:
            w = np.asarray(phase, dtype=np.float64)
            kw = {k: v for k, v in (("vmin", vmin), ("vmax", vmax), ("wrap", wrap),
                                     ("macropixel", macropixel), ("tile", tile))
                  if v is not None}
            H, W = self.slm.resolution[1], self.slm.resolution[0]
            img = to_slm_phase(w, (H, W), **kw)
            rep = self.slm.write(img, repeats=repeats)
            out = {"ok": True, "input_shape": list(w.shape),
                   "phase_min": int(img.min()), "phase_max": int(img.max())}
        rep = rep or {}
        out["repeats"] = rep.get("repeats")
        out["write_seconds"] = rep.get("write_seconds")
        if verify:
            out["verify"] = self.slm.verify_last_write()
            out["window"] = self.slm.window_health()
        return out

    def timing_burst(self, request: dict) -> dict:
        """Server-side camera burst around one hardware command (v1 /timing_burst)."""
        return v1.continuous_timing_burst(self.onn, self.laser, self.dmd, self.slm,
                                          self.camera, dict(request))


# ------------------------------------------------------------- bench setup
def build(profile, sim: bool, use_laser: bool):
    if sim:
        from hardware.simulators import make_sim_bench
        _, laser, dmd, slm, camera = make_sim_bench(profile, seed=0)
        for dev in (laser, dmd, slm, camera):
            dev.connect()
            log(f"  {dev.name}: ready (sim)")
        if use_laser:
            laser.emission_on()
    else:
        laser, dmd, slm, camera = v1.build_bench(profile, use_laser)
    onn = ONNForward.from_profile(dmd, camera, profile)
    facade = OnnFacade(onn, laser, dmd, slm, camera, profile, sim=sim)
    return laser, dmd, slm, camera, facade


# ------------------------------------------------------------------ server
def make_handler(bench: Bench, token: str, allow_run: bool, sim: bool):
    laser = bench.devices["laser"]
    dmd = bench.devices["dmd"]
    slm = bench.devices["slm"]
    camera = bench.devices["camera"]
    facade = bench.devices["onn"]
    lock = bench.lock

    class Handler(BaseHTTPRequestHandler):
        # ---- plumbing ------------------------------------------------
        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self._send_bytes(body, code)

        def _send_wire(self, obj, code=200):
            self._send_bytes(wire.dumps(obj), code)

        def _send_bytes(self, body, code):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _client(self):
            # The real TCP peer. No proxy headers are trusted: on the direct
            # link anyone could set them and forge the audit log.
            who = self.headers.get("X-ONN-Client", "anonymous")
            return f"{who}@{self.client_address[0]}"

        def _authed(self):
            given = self.headers.get("X-ONN-Token", "")
            if given and hmac.compare_digest(given.encode(), token.encode()):
                return True
            self._send_json({"error": "missing or bad X-ONN-Token"}, 401)
            return False

        def _wait_s(self):
            try:
                return float(self.headers.get("X-ONN-Wait", DEFAULT_WAIT_S))
            except ValueError:
                return DEFAULT_WAIT_S

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return self.rfile.read(n) if n else b""

        # ---- GET -----------------------------------------------------------
        def do_GET(self):
            if self.path == "/health":
                return self._send_json({"ok": True, "version": VERSION, "sim": sim,
                                        "lock": lock.info()})
            if not self._authed():
                return
            try:
                if self.path == "/devices":
                    self._send_json({"version": VERSION, "sim": sim, "run_enabled": allow_run,
                                     "lock": lock.info(), "devices": bench.describe()})
                    return
                if self.path not in V1_GET:
                    return self._send_json({"error": "unknown path"}, 404)
                with lock.hold(f"{self._client()} GET {self.path}", self._wait_s()):
                    if self.path == "/status":                       # v1 format
                        s = {d.name: d.status() for d in (laser, dmd, slm, camera)}
                        s["config"] = facade.config()
                        self._send_json(s)
                    elif self.path == "/frame":                      # v1 format
                        self._send_json({"frame": camera.grab().tolist()})
            except BenchBusy as e:
                # v1 clients only show "error"; put the holder in it.
                self._send_json({"error": str(e), "holder": e.holder}, 423)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        # ---- POST ------------------------------------------------------------
        def do_POST(self):
            if not self._authed():
                return
            if self.path in ("/call", "/run"):
                return self._v2(self.path)
            try:
                req = json.loads(self._body() or b"{}")
                if self.path == "/upload":                   # file drop, no hardware
                    return self._upload(req)
                if self.path not in V1_POST:
                    return self._send_json({"error": "unknown path"}, 404)
                with lock.hold(f"{self._client()} POST {self.path}", self._wait_s()):
                    self._v1_post(req)
            except BenchBusy as e:
                self._send_json({"error": str(e), "holder": e.holder}, 423)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        def _v1_post(self, req):
            """v1 endpoints, request/response formats unchanged (see onn_server.py)."""
            if self.path == "/forward":
                X = v1.decode_array(req, "X")                # JSON lists or packed X_b64
                r = facade.onn.forward(X, keep_frames=bool(req.get("keep_frames", False)),
                                       progress=False)
                out = {"Y": r.Y.tolist(), "t_wall": r.t_wall.tolist()}
                if r.frames is not None:
                    if bool(req.get("binary_frames", False)):
                        out["frames_packed"] = v1.encode_array(r.frames)
                    else:
                        out["frames"] = r.frames.tolist()
                self._send_json(out)
            elif self.path == "/slm":
                self._send_json(facade.set_slm(
                    phase=req.get("phase"), blank=bool(req.get("blank")),
                    vmin=req.get("vmin"), vmax=req.get("vmax"), wrap=req.get("wrap"),
                    macropixel=req.get("macropixel"), tile=req.get("tile"),
                    repeats=req.get("repeats"), verify=bool(req.get("verify", False))))
            elif self.path == "/slm_lut":
                self._send_json(slm.load_lut(req["lut"]) if req.get("lut") else slm.status())
            elif self.path == "/exposure":
                self._send_json(facade.exposure(us=req.get("us"),
                                                slm_frames=req.get("slm_frames"),
                                                fps=req.get("fps")))
            elif self.path == "/laser":
                audit(self._client(), f"/laser {json.dumps(req)}")
                if "power_mw" in req:
                    laser.set_power_mw(float(req["power_mw"]))
                if req.get("emission") is True:
                    laser.emission_on()
                if req.get("emission") is False:
                    laser.emission_off()
                self._send_json(laser.status())
            elif self.path == "/timing_burst":
                self._send_json(facade.timing_burst(req))
            elif self.path == "/metrics":
                self._send_json(facade.metrics(n=int(req.get("n", 20)),
                                               warmup=int(req.get("warmup", 6))))
            elif self.path == "/calibrate":
                self._send_json(facade.calibrate(
                    target_peak=float(req.get("target_peak", 200.0)),
                    n=int(req.get("n", 20)), warmup=int(req.get("warmup", 6)),
                    write_yaml=bool(req.get("write_yaml", True))))

        def _upload(self, req):
            """v1 /upload: PNG drop into outcomes/v1_live, needs ONN_UPLOAD_KEY."""
            if not v1.UPLOAD_KEY or self.headers.get("X-Upload-Key") != v1.UPLOAD_KEY:
                return self._send_json({"error": "uploads disabled or bad key"}, 403)
            name = os.path.basename(str(req.get("name", "")))
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}\.png", name):
                return self._send_json({"error": "name must be a plain .png filename"}, 400)
            blob = base64.b64decode(req.get("b64", ""), validate=True)
            if not blob.startswith(b"\x89PNG") or len(blob) > v1.UPLOAD_MAX_BYTES:
                return self._send_json({"error": "not a PNG, or too large"}, 400)
            os.makedirs(v1.UPLOAD_DIR, exist_ok=True)
            with open(os.path.join(v1.UPLOAD_DIR, name), "wb") as f:
                f.write(blob)
            self._send_json({"ok": True, "saved": name, "bytes": len(blob)})

        def _v2(self, path):
            """/call and /run: wire-encoded in and out, structured errors."""
            client = self._client()
            try:
                req = wire.loads(self._body()) or {}
                if path == "/call":
                    dev, meth = req.get("device"), req.get("method")
                    audit(client, f"/call {dev}.{meth}")
                    with lock.hold(f"{client} {dev}.{meth}", self._wait_s()):
                        result = bench.call(dev, meth, req.get("args") or [],
                                            req.get("kwargs") or {})
                    self._send_wire({"result": result})
                else:
                    if not allow_run:
                        raise RemoteCallError("/run is disabled on this server (--no-run)", 403)
                    src, name = req.get("source", ""), req.get("name", "")
                    audit(client, f"/run {name} sha={source_digest(src)} "
                                  f"kwargs={sorted((req.get('kwargs') or {}).keys())}")
                    t0 = time.time()
                    with lock.hold(f"{client} run:{name}", self._wait_s()):
                        result, out = bench.run(src, name, req.get("kwargs") or {})
                    self._send_wire({"result": result, "stdout": out,
                                     "elapsed_s": round(time.time() - t0, 3)})
            except BenchBusy as e:
                self._send_wire({"error": "BenchBusy", "message": str(e),
                                 "holder": e.holder}, 423)
            except RemoteCallError as e:
                self._send_wire({"error": "RemoteCallError", "message": str(e),
                                 "traceback": ""}, e.http_status)
            except Exception as e:
                self._send_wire(error_payload(e), 500)

        def log_message(self, fmt, *args):
            log(f"  [{self._client()}] {fmt % args}")

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim", action="store_true", help="use simulators (no hardware)")
    ap.add_argument("--no-laser", action="store_true", help="keep emission off")
    ap.add_argument("--no-run", action="store_true", help="disable /run")
    ap.add_argument("--port", type=int, default=v1.PORT)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args(argv)

    token, source, new = resolve_token()
    profile = load_profile(v1.PROFILE_PATH)
    log(f"bench server {VERSION} ({'SIM' if args.sim else 'HARDWARE'})")
    log("connecting bench...")
    laser, dmd, slm, camera, facade = build(profile, args.sim, not args.no_laser)
    bench = Bench({"laser": laser, "dmd": dmd, "slm": slm, "camera": camera,
                   "onn": facade}, HardwareLock())

    if new:
        log(f"  auth: NEW token generated and saved to {source}")
        log("        open that file to copy it to A100 users; keep it out of git")
    else:
        log(f"  auth: token loaded from {source}")
    log(f"  /run: {'DISABLED' if args.no_run else 'enabled'}")

    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(bench, token, not args.no_run, args.sim))
    server.daemon_threads = True

    # Closing the console window and Ctrl+Break must still turn the laser off:
    # route them through the same KeyboardInterrupt path as Ctrl+C.
    import signal

    def _stop(signum, frame):
        raise KeyboardInterrupt
    for sig in ("SIGTERM", "SIGBREAK"):          # SIGBREAK = Windows console close/Ctrl+Break
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _stop)
    log(f"\nserving bench on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        v1.shutdown_bench(laser, dmd, slm, camera, not args.no_laser)


if __name__ == "__main__":
    main()

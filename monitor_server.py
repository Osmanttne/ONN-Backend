"""Bench monitor — a standalone live-view server for the ONN box.

This is DELIBERATELY separate from onn_server.py: it owns only a plain webcam
(the one watching the hardware from the corner of the box), touches none of the
optical devices, and runs behind its OWN cloudflare tunnel. Ray can watch the
bench from anywhere without any connection to the experiment notebook — if the
notebook, the ONN server, or the whole optical stack is down, this still works.

    py monitor_server.py                 # first camera, port 8080
    py monitor_server.py --camera 1      # pick a specific webcam index
    py monitor_server.py --port 9000 --fps 15 --quality 70

Then open http://localhost:8080 locally, or run the companion tunnel:

    cloudflared tunnel --url http://127.0.0.1:8080

and open the printed URL from anywhere. The page shows the live feed; the raw
stream is at /stream (an <img src> target) and one-shot at /snapshot.

Auth (optional): set MONITOR_TOKEN in the environment; the page then asks for
it once and every stream/snapshot request must carry ?token=... . Unset = open.
"""
from __future__ import annotations

import argparse
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


class CameraFeed:
    """Owns the webcam on a background thread and always holds the latest JPEG.

    One thread reads the camera continuously; every HTTP client is served the
    most recent encoded frame. This decouples capture rate from client count,
    so many viewers don't multiply the camera load.
    """

    def __init__(self, index=0, fps=15, quality=70, width=None, height=None):
        self.index, self.fps, self.quality = index, fps, quality
        self.width, self.height = width, height
        self._cap = None
        self._latest_jpeg = None
        self._latest_t = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._frames = 0

    def start(self):
        if not _HAS_CV2:
            raise ImportError("opencv-python not installed: pip install opencv-python")
        self._cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW if os.name == "nt" else 0)
        if self.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open camera index {self.index}. "
                               "Try a different --camera index (0,1,2...); "
                               "check the webcam is plugged in and not held by another app.")
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        interval = 1.0 / max(1, self.fps)
        enc = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.quality)]
        fail = 0
        while self._running:
            t0 = time.time()
            ok, frame = self._cap.read()
            if not ok:
                fail += 1
                if fail > 30:
                    self._overlay_message("camera read failing - check connection")
                time.sleep(0.1)
                continue
            fail = 0
            # timestamp overlay so a frozen feed is obvious at a glance
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(frame, stamp, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", frame, enc)
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
                    self._latest_t = time.time()
                    self._frames += 1
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def _overlay_message(self, msg):
        if not _HAS_CV2:
            return
        import numpy as np
        img = np.zeros((240, 640, 3), dtype="uint8")
        cv2.putText(img, msg, (20, 120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def latest(self):
        with self._lock:
            return self._latest_jpeg, self._latest_t

    def stats(self):
        with self._lock:
            age = time.time() - self._latest_t if self._latest_t else None
            return {"frames": self._frames, "last_frame_age_s": age,
                    "fps_target": self.fps, "camera_index": self.index}

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()


PAGE = """<!doctype html><html><head><title>ONN Bench Monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{{margin:0;background:#111;color:#ddd;font-family:system-ui,sans-serif;text-align:center}}
 h1{{font-size:16px;font-weight:500;padding:10px;margin:0;color:#9cf}}
 img{{max-width:100%;height:auto;border:1px solid #333}}
 .bar{{padding:8px;font-size:13px;color:#888}}
</style></head><body>
<h1>ONN Bench Monitor &mdash; live view</h1>
<img src="/stream{q}" alt="live feed (if blank, the camera or token may be wrong)">
<div class="bar">independent monitor &middot; not connected to the experiment notebook</div>
</body></html>"""


def make_handler(feed, token):
    class Handler(BaseHTTPRequestHandler):
        def _check_token(self):
            if not token:
                return True
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            return q.get("token", [None])[0] == token

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                q = f"?token={token}" if token else ""
                body = PAGE.format(q=q).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/healthz":
                import json
                body = json.dumps(feed.stats()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if not self._check_token():
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"missing or bad token")
                return

            if path == "/snapshot":
                jpeg, _ = feed.latest()
                if jpeg is None:
                    self.send_response(503); self.end_headers(); return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return

            if path == "/stream":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpeg, _ = feed.latest()
                        if jpeg is not None:
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(
                                f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                        time.sleep(1.0 / max(1, feed.fps))
                except (BrokenPipeError, ConnectionResetError):
                    pass         # viewer closed the tab; normal
                return

            self.send_response(404); self.end_headers()

        def log_message(self, *a):
            pass                 # keep the console quiet; healthz covers status

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="webcam index (0,1,2...)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--quality", type=int, default=70, help="JPEG quality 1-100")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    args = ap.parse_args()

    if not _HAS_CV2:
        raise SystemExit("opencv-python not installed. Run: pip install opencv-python")

    token = os.environ.get("MONITOR_TOKEN")
    feed = CameraFeed(args.camera, args.fps, args.quality, args.width, args.height).start()
    time.sleep(1.0)             # let the first frame land
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(feed, token))
    print(f"bench monitor on http://0.0.0.0:{args.port}  (camera {args.camera}, "
          f"{args.fps} fps, quality {args.quality})")
    print(f"  open http://localhost:{args.port}  or tunnel with:")
    print(f"  cloudflared tunnel --url http://127.0.0.1:{args.port}")
    if token:
        print("  auth: ON (MONITOR_TOKEN set)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        feed.stop()
        print("\nmonitor stopped")


if __name__ == "__main__":
    main()

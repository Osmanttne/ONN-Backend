"""Remote bench client — use this FROM THE CLUSTER / any other machine.

    from remote_onn import RemoteONN
    onn = RemoteONN("http://10.0.0.1:8765", token="<contents of config/.onn_token on the bench PC>")

    onn.status()                   # devices + the config the server actually loaded
    Y = onn.forward(X)             # X: (T,h,w) torch tensor or ndarray -> Y: (T,gh,gw)
    onn.frame()                    # one live camera frame
    onn.laser(power_mw=12.0)       # adjust laser (capped server-side)
    onn.set_slm(w, vmin=-3, vmax=3)  # numerical data -> SLM phase pattern
    onn.metrics(n=20)              # ON/OFF contrast: mean, std, sem, snr
    onn.calibrate()                # exposure sweep + ROI auto-find + verify

bench_server.py always requires the token; onn_server.py (v1) only when it was
started with ONN_TOKEN set. Either way pass it as token="...".

Dependencies: numpy + requests. torch is optional (tensors are duck-typed).
"""
from __future__ import annotations

import base64
import zlib

import numpy as np
import requests


def _pack(key, a):
    """Send an array as compressed raw bytes instead of nested JSON lists.

    JSON spends ~20 bytes per number, so one 1080x1920 input plane went over the
    tunnel as ~6 MB of text that this side had to build and the bench had to
    parse. That was where a forward spent its 24 s; the camera itself spent 0.3.
    The DMD plane is a binary mirror map, so raw bytes plus zlib carry exactly
    the same array in about 100 kB.
    """
    a = np.ascontiguousarray(a)
    if (a.dtype.kind == "f" and a.size
            and a.min() >= 0 and a.max() <= 1 and np.array_equal(a, np.rint(a))):
        a = a.astype(np.uint8)          # lossless: it really is a 0/1 mirror map
    raw = zlib.compress(a.tobytes(), 1)
    return {key + "_b64": base64.b64encode(raw).decode("ascii"),
            key + "_shape": list(a.shape), key + "_dtype": a.dtype.str,
            key + "_zlib": True}


def _unpack(d):
    """Inverse of _pack, for arrays the bench sends back packed."""
    raw = base64.b64decode(d["b64"])
    if d.get("zlib"):
        raw = zlib.decompress(raw)
    a = np.frombuffer(raw, dtype=np.dtype(d["dtype"]))
    return a.reshape(tuple(d["shape"])) if d.get("shape") else a


def _to_numpy(t):
    """torch tensor (any device, grad or not) or array-like -> numpy array."""
    if hasattr(t, "detach"):
        t = t.detach()
        if hasattr(t, "cpu"):
            t = t.cpu()
        t = t.numpy()
    return np.asarray(t)


class RemoteONN:
    def __init__(self, base_url: str, timeout: float = 300.0, token: str | None = None):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"X-ONN-Token": token} if token else {}

    # -- plumbing ------------------------------------------------------
    @staticmethod
    def _handle(r):
        """Surface the bench's error message instead of a bare HTTP status."""
        try:
            out = r.json()
        except ValueError:
            out = None
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"bench error ({r.status_code}): {out['error']}")
        r.raise_for_status()
        return out

    def _get(self, path):
        return self._handle(requests.get(self.base + path, timeout=self.timeout,
                                         headers=self.headers))

    def _post(self, path, payload):
        return self._handle(requests.post(self.base + path, json=payload,
                                          timeout=self.timeout, headers=self.headers))

    # -- the API -------------------------------------------------------
    def status(self) -> dict:
        return self._get("/status")

    def config(self) -> dict:
        """What the server has actually loaded (ROI, grid, settle, exposure)."""
        return self._get("/status")["config"]

    def forward(self, X, keep_frames: bool = False):
        """X: numpy array or torch tensor, (T, h, w) or (h, w)."""
        X = _to_numpy(X)
        payload = {"keep_frames": keep_frames}
        payload.update(_pack("X", X))
        if keep_frames:
            payload["binary_frames"] = True
        out = self._post("/forward", payload)
        Y = np.asarray(out["Y"])
        if keep_frames:
            if "frames_packed" in out:
                return Y, _unpack(out["frames_packed"])
            if "frames" in out:
                return Y, np.asarray(out["frames"])
        return Y

    def frame(self) -> np.ndarray:
        return np.asarray(self._get("/frame")["frame"])

    def laser(self, power_mw: float | None = None, emission: bool | None = None) -> dict:
        payload = {}
        if power_mw is not None:
            payload["power_mw"] = power_mw
        if emission is not None:
            payload["emission"] = emission
        return self._post("/laser", payload)

    def set_slm(self, phase, vmin=None, vmax=None, wrap: bool = False,
                macropixel=None) -> dict:
        """Numerical matrix (numpy or torch) -> SLM phase pattern.

        Values map linearly [vmin, vmax] -> 0..255 (defaults: data min/max);
        pass explicit vmin/vmax in any training loop so the scale is fixed.
        """
        return self._post("/slm", {"phase": _to_numpy(phase).tolist(), "vmin": vmin,
                                   "vmax": vmax, "wrap": wrap, "macropixel": macropixel})

    def blank_slm(self) -> dict:
        return self._post("/slm", {"blank": True})

    def metrics(self, n: int = 20, warmup: int = 6) -> dict:
        """Interleaved ON/OFF contrast with warm-up discard — the bench vital sign."""
        return self._post("/metrics", {"n": n, "warmup": warmup})

    def calibrate(self, target_peak: float = 200.0, n: int = 20, warmup: int = 6,
                  write_yaml: bool = True) -> dict:
        """Sweep exposure, auto-locate the ROI from the ON/OFF diff, verify contrast.

        Run this after any bench realignment; it replaces the manual
        frame-stats -> diff-map -> ROI -> restart ritual.
        """
        return self._post("/calibrate", {"target_peak": target_peak, "n": n,
                                         "warmup": warmup, "write_yaml": write_yaml})

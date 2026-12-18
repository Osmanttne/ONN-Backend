"""A100-side client for bench_server.py. Copy next to your notebook.

    import os
    os.environ["ONN_TOKEN"] = "<contents of config/.onn_token on the bench PC>"
    from remote_bench import RemoteBench

    bench = RemoteBench("http://10.0.0.1:8765")   # direct Ethernet link to the bench PC
    bench.devices()                    # what is callable, with signatures
    bench.laser.set_power_mw(5)        # runs on the bench PC
    frame = bench.camera.grab()        # uint8 ndarray, exact dtype/shape
    Y = bench.forward(X)               # (T, gh, gw), same as RemoteONN.forward
    bench.metrics(n=20)
    bench.onn.set_slm(w, vmin=0, vmax=6.283)   # same as v1 /slm: 7 writes by default

    def sweep(bench, powers):          # runs ON the bench PC, one round trip
        out = []
        for p in powers:
            bench.laser.set_power_mw(p)
            out.append(bench.camera.grab_mean(5).mean())
        return out
    bench.run(sweep, powers=[2, 4, 6, 8])

Notes
  * Functions passed to run() must be plain `def` functions taking `bench`
    first, self-contained (do imports inside). `np` and `time` are provided.
  * Everything is serialized on the bench: if someone else holds it, calls
    wait up to `wait_s`, then raise BenchBusyError naming who has it.
  * Dependencies: stdlib + numpy (+ onn/wire.py logic inlined below, so this
    single file is all the A100 needs).
"""
from __future__ import annotations

import base64
import getpass
import inspect
import io
import json
import os
import socket
import textwrap
import urllib.error
import urllib.request
import zlib

import numpy as np

__all__ = ["RemoteBench", "RemoteError", "BenchBusyError"]


# ---------------------------------------------------------------- wire format
# Mirror of onn/wire.py (kept inline so the A100 needs only this file).
_ZLIB_MIN_BYTES = 64 * 1024     # same threshold as onn/wire.py


def _to_wire(obj):
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):          # torch tensor
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(obj), allow_pickle=False)
        raw = buf.getvalue()
        if len(raw) >= _ZLIB_MIN_BYTES:
            return {"__ndz__": base64.b64encode(zlib.compress(raw, 1)).decode("ascii")}
        return {"__nd__": base64.b64encode(raw).decode("ascii")}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_wire(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return {"__tuple__": [_to_wire(v) for v in obj]}
    if isinstance(obj, (list, set)):
        return [_to_wire(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return {"__float__": repr(obj)}
    return obj


def _from_wire(obj):
    if isinstance(obj, dict):
        if len(obj) == 1 and "__nd__" in obj:
            return np.load(io.BytesIO(base64.b64decode(obj["__nd__"])), allow_pickle=False)
        if len(obj) == 1 and "__ndz__" in obj:
            raw = zlib.decompress(base64.b64decode(obj["__ndz__"]))
            return np.load(io.BytesIO(raw), allow_pickle=False)
        if len(obj) == 1 and "__tuple__" in obj:
            return tuple(_from_wire(v) for v in obj["__tuple__"])
        if len(obj) == 1 and "__float__" in obj:
            return float(obj["__float__"])
        return {k: _from_wire(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_wire(v) for v in obj]
    return obj


# --------------------------------------------------------------------- errors
class RemoteError(RuntimeError):
    """An exception raised on the bench PC. .remote_type / .remote_traceback."""

    def __init__(self, remote_type, message, remote_traceback="", status=None):
        super().__init__(f"{remote_type}: {message}")
        self.remote_type, self.remote_traceback, self.status = \
            remote_type, remote_traceback, status


class BenchBusyError(RemoteError):
    """Someone else held the bench longer than wait_s."""


# ---------------------------------------------------------------------- client
class _DeviceProxy:
    def __init__(self, bench, name, methods):
        self._bench, self._name, self._methods = bench, name, dict(methods)

    def __getattr__(self, method):
        if method.startswith("_"):
            raise AttributeError(method)
        if method not in self._methods:
            raise AttributeError(f"{self._name}.{method} is not remotely callable; "
                                 f"available: {sorted(self._methods)}")

        def remote_method(*args, **kwargs):
            return self._bench.call(self._name, method, *args, **kwargs)
        remote_method.__name__ = method
        remote_method.__doc__ = (f"{self._name}.{method}{self._methods[method]['signature']}"
                                 f"  [runs on bench]\n{self._methods[method]['doc']}")
        return remote_method

    def __dir__(self):
        return sorted(self._methods)

    def __repr__(self):
        return f"<remote {self._name}: {', '.join(sorted(self._methods))}>"


class RemoteBench:
    def __init__(self, url: str, token: str | None = None, timeout: float = 900.0,
                 wait_s: float = 120.0, client: str | None = None):
        self.url = url.rstrip("/")
        self.token = token or os.environ.get("ONN_TOKEN", "")
        if not self.token:
            raise ValueError("no token: pass token=... or set os.environ['ONN_TOKEN']")
        self.timeout, self.wait_s = timeout, wait_s
        self.client = client or f"{getpass.getuser()}@{socket.gethostname()}"
        self._catalog = None

    # ---- transport ------------------------------------------------------------
    def _request(self, method, path, body: bytes | None = None, wait_s=None):
        req = urllib.request.Request(self.url + path, data=body, method=method)
        req.add_header("X-ONN-Token", self.token)
        req.add_header("X-ONN-Client", self.client)
        req.add_header("X-ONN-Wait", str(self.wait_s if wait_s is None else wait_s))
        if body is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def _json(self, method, path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        status, data = self._request(method, path, body)
        obj = json.loads(data or b"null")
        self._raise_for(status, obj)
        return obj

    def _wire(self, path, payload, wait_s=None):
        status, data = self._request("POST", path, json.dumps(_to_wire(payload)).encode(), wait_s)
        obj = _from_wire(json.loads(data or b"null"))
        self._raise_for(status, obj)
        return obj

    @staticmethod
    def _raise_for(status, obj):
        if status < 400:
            return
        obj = obj if isinstance(obj, dict) else {}
        etype = obj.get("error", f"HTTP {status}")
        msg = obj.get("message", obj.get("error", ""))
        cls = BenchBusyError if status == 423 else RemoteError
        raise cls(etype, msg, obj.get("traceback", ""), status)

    # ---- discovery ----------------------------------------------------------------
    def health(self) -> dict:
        status, data = self._request("GET", "/health")
        return json.loads(data)

    def devices(self, refresh: bool = False) -> dict:
        if self._catalog is None or refresh:
            self._catalog = self._json("GET", "/devices")
        return self._catalog

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        devs = self.devices()["devices"]
        if name not in devs:
            raise AttributeError(f"no device {name!r} on the bench; have {sorted(devs)}")
        return _DeviceProxy(self, name, devs[name]["methods"])

    def __dir__(self):
        base = set(super().__dir__())
        try:
            base |= set(self.devices()["devices"])
        except Exception:
            pass
        return sorted(base)

    # ---- generic ------------------------------------------------------------------
    def call(self, device: str, method: str, *args, **kwargs):
        """Call one whitelisted driver method on the bench PC."""
        return self._wire("/call", {"device": device, "method": method,
                                    "args": list(args), "kwargs": kwargs})["result"]

    def run(self, fn, wait_s=None, echo: bool = True, **kwargs):
        """Ship fn's source to the bench PC and run fn(bench, **kwargs) there."""
        if not inspect.isfunction(fn) or fn.__name__ == "<lambda>":
            raise TypeError("run() needs a plain `def` function taking `bench` first")
        source = textwrap.dedent(inspect.getsource(fn))
        return self.run_source(source, fn.__name__, wait_s=wait_s, echo=echo, **kwargs)

    def run_source(self, source: str, name: str, wait_s=None, echo: bool = True, **kwargs):
        """Like run(), from source text that defines `name(bench, ...)`."""
        r = self._wire("/run", {"source": source, "name": name, "kwargs": kwargs},
                       wait_s=wait_s)
        if echo and r.get("stdout"):
            print(r["stdout"], end="" if r["stdout"].endswith("\n") else "\n")
        return r["result"]

    # ---- v1-compatible conveniences ------------------------------------------------
    def status(self) -> dict:
        """Same JSON as v1 /status."""
        return self._json("GET", "/status")

    def forward(self, X, keep_frames: bool = False):
        """X (T, h, w) -> Y (T, gh, gw) ndarray, measured on the optics."""
        r = self.call("onn", "forward", X, keep_frames=keep_frames)
        return (r["Y"], r["frames"]) if keep_frames else r["Y"]

    def frame(self) -> np.ndarray:
        """One raw camera frame (uint8, binary transfer)."""
        return self.call("camera", "grab")

    def metrics(self, n: int = 20, warmup: int = 6) -> dict:
        return self.call("onn", "metrics", n=n, warmup=warmup)

    def calibrate(self, target_peak: float = 200.0, n: int = 20, warmup: int = 6,
                  write_yaml: bool = True) -> dict:
        return self.call("onn", "calibrate", target_peak=target_peak, n=n,
                         warmup=warmup, write_yaml=write_yaml)

    def __repr__(self):
        return f"<RemoteBench {self.url} as {self.client}>"

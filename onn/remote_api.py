"""Remote-control core: one hardware lock, a method whitelist, server-side run.

Used by bench_server.py. Nothing here touches HTTP; it is the policy layer
between "a request arrived" and "a device method ran".

  HardwareLock  every instrument action goes through ONE lock, so two clients
                (Oz + Ray, or two notebook cells) can never interleave DMD
                writes and camera grabs. Each request is atomic.
  Bench         maps device names to driver objects and decides which methods
                are remotely callable. A driver can declare its own
                REMOTE_METHODS tuple; the four v1 drivers use the defaults
                below, so their files do not need editing.
  Bench.run     executes a function shipped from the A100s INSIDE the server
                process, next to the hardware, holding the lock for its whole
                duration. Use it for loops (sweeps, calibrations) so they do
                not pay a network round trip per step.

Safety model: driver-level checks (laser power cap, SLM lockouts) apply to
every /call. Code sent through run() is full Python and can reach anything,
so the token is the only thing protecting it; bench_server refuses to start
without one.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import threading
import time
import traceback
import types

import numpy as np

# Remotely callable methods for drivers that do not declare REMOTE_METHODS.
# Deliberately excludes low-level or risky calls (raw SDK handles, connect/
# disconnect, SLM native probes that can access-violate the process).
DEFAULT_REMOTE_METHODS = {
    "laser":  ("status", "get_power_mw", "set_power_mw", "emission_on", "emission_off"),
    "dmd":    ("status", "project", "project_input", "project_sequence", "stop", "free"),
    # write()/blank() default to ONE write; pass repeats=7 (v1's SLM_WRITE_REPEATS)
    # for the liquid-crystal resettle, or use onn.set_slm which defaults to it.
    "slm":    ("status", "write", "write_sequence", "blank", "load_lut",
               "verify_last_write", "window_health"),
    "camera": ("status", "grab", "grab_mean", "apply_preset", "start", "stop"),
}


class BenchBusy(RuntimeError):
    def __init__(self, holder, since):
        self.holder, self.since = holder, since
        held = f" for {time.time() - since:.1f} s" if since else ""
        super().__init__(f"bench busy: held by {holder}{held}")


class HardwareLock:
    """Re-entrant lock that remembers who holds it (for 'bench busy' replies)."""

    def __init__(self):
        self._lock = threading.RLock()
        self._depth = 0
        self.holder: str | None = None
        self.since: float | None = None

    @contextlib.contextmanager
    def hold(self, who: str, wait_s: float = 120.0):
        if not self._lock.acquire(timeout=max(0.0, float(wait_s))):
            raise BenchBusy(self.holder, self.since)
        self._depth += 1
        if self._depth == 1:
            self.holder, self.since = who, time.time()
        try:
            yield
        finally:
            self._depth -= 1
            if self._depth == 0:
                self.holder, self.since = None, None
            self._lock.release()

    def info(self) -> dict:
        return {"busy": self.holder is not None, "holder": self.holder,
                "held_s": round(time.time() - self.since, 2) if self.since else None}


class RemoteCallError(Exception):
    """Raised for requests the policy layer refuses (unknown device/method)."""

    def __init__(self, message, http_status=400):
        super().__init__(message)
        self.http_status = http_status


def _first_line(doc):
    return (inspect.cleandoc(doc).splitlines() or [""])[0] if doc else ""


class Bench:
    """Device registry + dispatch. `devices` maps name -> driver object."""

    def __init__(self, devices: dict, lock: HardwareLock | None = None):
        self.devices = dict(devices)
        self.lock = lock or HardwareLock()

    # -- policy ---------------------------------------------------------
    def allowed_methods(self, name: str) -> tuple:
        dev = self.devices[name]
        declared = getattr(dev, "REMOTE_METHODS", None)
        methods = declared if declared is not None else DEFAULT_REMOTE_METHODS.get(name, ())
        return tuple(m for m in methods if callable(getattr(dev, m, None)))

    def describe(self) -> dict:
        out = {}
        for name, dev in self.devices.items():
            out[name] = {
                "class": type(dev).__name__,
                "methods": {m: {"signature": _signature(getattr(dev, m)),
                                "doc": _first_line(getattr(dev, m).__doc__)}
                            for m in self.allowed_methods(name)},
            }
        return out

    # -- /call --------------------------------------------------------------
    def call(self, device: str, method: str, args=(), kwargs=None):
        if device not in self.devices:
            raise RemoteCallError(f"unknown device {device!r}; have {sorted(self.devices)}", 404)
        if method not in self.allowed_methods(device):
            raise RemoteCallError(
                f"{device}.{method} is not remotely callable; allowed: "
                f"{list(self.allowed_methods(device))}", 403)
        return getattr(self.devices[device], method)(*(args or ()), **(kwargs or {}))

    # -- /run ---------------------------------------------------------------
    def run(self, source: str, name: str, kwargs=None):
        """exec `source`, then call name(bench, **kwargs) on the bench PC.

        `bench` here is a plain namespace of the REAL driver objects
        (bench.laser, bench.dmd, bench.slm, bench.camera, bench.onn), not
        the whitelisted proxy: this is full Python by design.
        Returns (result, captured_stdout).
        """
        ns = {"__name__": "remote_run", "np": np, "time": time}
        code = compile(source, f"<remote:{name}>", "exec")
        exec(code, ns)                                    # noqa: S102 (by design)
        fn = ns.get(name)
        if not callable(fn):
            raise RemoteCallError(f"source defines no callable named {name!r}", 400)
        local = types.SimpleNamespace(**self.devices, devices=self.devices)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result = fn(local, **(kwargs or {}))
        return result, buf.getvalue()


def source_digest(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def _signature(fn) -> str:
    try:
        return str(inspect.signature(fn))
    except (TypeError, ValueError):
        return "(...)"


def error_payload(exc: BaseException) -> dict:
    return {"error": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc()}

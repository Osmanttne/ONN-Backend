"""Bench hardware server — run this ON THE BENCH PC (the one with the ports).

    py -3.10 onn_server.py             # connect all devices, serve on port 8765
    py -3.10 onn_server.py --no-laser  # devices up, emission stays off

It is THE single process that owns the laser/DMD/SLM/camera. Everything else
(cluster notebooks, scripts, GUIs) talks to it over HTTP:

    GET  /status     -> per-device status + the config actually loaded
    POST /forward    {"X": [[..]] or [[[..]]], "keep_frames": bool}
                     -> {"Y": [...], "t_wall": [...]}
                     X may instead be sent packed, which is ~20x smaller and
                     needs no JSON number parsing:
                       {"X_b64": <base64 of raw bytes>, "X_shape": [..],
                        "X_dtype": "uint8", "X_zlib": true}
                     Add "binary_frames": true to get kept frames back the same
                     way, under "frames_packed".
    GET  /frame      -> one camera frame
    POST /laser      {"power_mw": 12.0} and/or {"emission": true/false}
    POST /slm        {"phase": [[..]], "vmin":?, "vmax":?, "wrap":?} | {"blank": true}
    POST /metrics    {"n": 20, "warmup": 6}
                     -> interleaved ON/OFF contrast: mean, std, sem, snr
    POST /calibrate  {"target_peak": 200, "n": 20, "warmup": 6, "write_yaml": true}
                     -> sweeps exposure, finds the ROI from the ON/OFF diff map,
                        verifies contrast, optionally writes both back to the yaml
    POST /timing_burst {"device": "laser|dmd|slm|both", ...}
                     -> server-side continuous camera burst around exactly one
                        hardware command; returns compact previews + timestamps

Optional auth: set the ONN_TOKEN environment variable before starting, and every
request must then carry the header  X-ONN-Token: <value>.  Unset = open (default).

Ctrl+C shuts the bench down safely; one dead device can no longer prevent the
others from being released.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from hardware.base import load_profile
from onn.forward import ONNForward, pool_to_grid
from onn.tensor_bitmap import to_slm_phase

PORT = 8765
PROFILE_PATH = "config/onn_nico.yaml"
TOKEN = os.environ.get("ONN_TOKEN")            # None = auth disabled

# Camera frame-rate pin. None = run as fast as the exposure allows. Once set via
# POST /exposure {"fps": N}, every later exposure change respects it, so a
# calibration step cannot silently move the camera out of the regime the SLM
# gate validated. {"fps": 0} clears it.
_FPS_PIN = None

# Every new SLM pattern is sent this many times in quick succession. Liquid
# crystal resettles far more reliably that way - a single write can leave the
# panel only partly switched, which is invisible to every software check.
SLM_WRITE_REPEATS = 7

# Optional image drop for live run reports. Disabled unless ONN_UPLOAD_KEY is set;
# every upload must carry the same value in X-Upload-Key. Only .png files, only
# into UPLOAD_DIR, name reduced to a safe basename, size capped.
UPLOAD_KEY = os.environ.get("ONN_UPLOAD_KEY")
UPLOAD_DIR = os.path.join("outcomes", "v1_live")
UPLOAD_MAX_BYTES = 8 * 1024 * 1024

# The SLM refreshes at ~31 Hz (32.3 ms). Liquid crystal does not hold phase
# steady inside a frame, so an exposure much shorter than one SLM period
# samples a random point in the LC cycle and diffraction efficiency scatters
# frame to frame. Integrating over whole SLM frames averages that out, so the
# cap has to be well above 32.3 ms.
EXPOSURE_MIN_US, EXPOSURE_MAX_US = 20.0, 200000.0
SLM_FRAME_US = 1e6 / 31.0


# --------------------------------------------------------------- bench setup
def build_bench(profile, use_laser=True):
    from hardware.laser import LaserOBIS
    from hardware.dmd import DmdViALUX
    from hardware.slm import SlmMeadowlark
    from hardware.camera import CameraFLIR
    laser = LaserOBIS(port=profile["laser"]["port"],
                      default_power_mw=profile["laser"]["default_power_mw"],
                      max_power_mw=profile["laser"]["max_power_mw"])
    dmd = DmdViALUX(macropixel=profile["dmd"]["macropixel"],
                    invert=profile["dmd"]["invert"],
                    picture_time_us=profile["dmd"]["picture_time_us"])
    slm = SlmMeadowlark(lut_file=profile["slm"]["lut_file"],
                        wfc_file=profile["slm"]["wfc_file"],
                        resolution=profile["slm"]["resolution"],
                        coverglass_threshold_v=profile["slm"]["coverglass"]["threshold_v"])
    camera = CameraFLIR(preset=profile["camera"])
    for dev in (laser, dmd, slm, camera):
        dev.connect()
        print(f"  {dev.name}: ready")
    if use_laser:
        laser.emission_on()
        time.sleep(1.0)
        print(f"  laser emitting at {laser.get_power_mw():.1f} mW")
    return laser, dmd, slm, camera


def shutdown_bench(laser, dmd, slm, camera, use_laser=True):
    """Release everything. Each step is independent: a dead device must never
    prevent the others from being freed (that cascade orphans the DMD)."""
    print("\nshutting bench down safely...")
    # Emission is always turned off, including under --no-laser: that flag only
    # means "do not turn it on at startup", and POST /laser can enable emission
    # at any point afterwards. Shutting down while still emitting is never right.
    for label, action in (("dmd free",  lambda: dmd.free()),
                          ("slm blank", lambda: slm.blank()),
                          ("laser off", lambda: laser.emission_off()),
                          ("camera disconnect", lambda: camera.disconnect()),
                          ("slm disconnect",    lambda: slm.disconnect()),
                          ("dmd disconnect",    lambda: dmd.disconnect()),
                          ("laser disconnect",  lambda: laser.disconnect())):
        try:
            action()
        except Exception as e:
            print(f"  [warn] {label}: {e}")
    print("done")


# ----------------------------------------------------------- camera exposure
def get_exposure_us(camera):
    if hasattr(camera, "exposure_us"):
        return float(camera.exposure_us)
    cam = getattr(camera, "_cam", None)
    if cam is not None:
        try:
            return float(cam.ExposureTime.GetValue())
        except Exception:
            pass
    return float("nan")


def _unlock_frame_rate(cam):
    """Make AcquisitionFrameRate writable on a Grasshopper3.

    Out of the box AcquisitionFrameRateAuto is Continuous, which makes
    AcquisitionFrameRate read-only and silently caps ExposureTime at one frame
    period (23.0 ms at 43 fps). That is below one SLM frame, so long exposures
    are impossible until this is turned off. Note the node is
    AcquisitionFrameRateAuto here; AcquisitionFrameRateEnable does not exist on
    this model.
    """
    try:
        import PySpin
    except Exception:
        return False
    ok = False
    nm = cam.GetNodeMap()
    for name in ("AcquisitionFrameRateAuto", "pgrExposureCompensationAuto"):
        try:
            node = PySpin.CEnumerationPtr(nm.GetNode(name))
            if node and PySpin.IsAvailable(node) and PySpin.IsWritable(node):
                entry = node.GetEntryByName("Off")
                if entry:
                    node.SetIntValue(entry.GetValue())
                    ok = True
        except Exception:
            pass
    return ok


def set_exposure_us(camera, us):
    """Live exposure change — no server restart. Returns True if it took.

    Exposure can never exceed the frame period, so the frame rate has to come
    down before a long exposure will be accepted. Anything at or beyond one SLM
    frame (32.3 ms) needs this, and SLM measurements need whole SLM frames or
    liquid-crystal flicker aliases into the result.
    """
    us = float(np.clip(us, EXPOSURE_MIN_US, EXPOSURE_MAX_US))
    if hasattr(camera, "set_exposure_us"):
        camera.set_exposure_us(us)
        return True
    cam = getattr(camera, "_cam", None)
    if cam is None:
        return False

    # The frame rate has to track the exposure in BOTH directions: down so a long
    # exposure fits inside one frame period, and back up once it no longer needs
    # to. Only lowering it leaves the camera pinned slow for the rest of the
    # session - one 83 ms calibration exposure dropped this camera from 43 fps to
    # 12 and it stayed there through every later measurement.
    try:
        _unlock_frame_rate(cam)
        needed_fps = 1e6 / (us * 1.05)
        if _FPS_PIN is not None:
            needed_fps = min(needed_fps, _FPS_PIN)
        try:
            lo = float(cam.AcquisitionFrameRate.GetMin())
            hi = float(cam.AcquisitionFrameRate.GetMax())
            cam.AcquisitionFrameRate.SetValue(min(hi, max(lo, needed_fps)))
        except Exception:
            pass
    except Exception:
        pass

    try:
        cam.ExposureTime.SetValue(us)
        return True
    except Exception:
        try:
            cam.ExposureTime.SetValue(float(cam.ExposureTime.GetMax()))
            return True
        except Exception:
            return False


def set_frame_rate(camera, fps):
    """Pin the camera frame rate without touching exposure. Returns the fps set.

    set_exposure_us always runs the camera as fast as the exposure allows. That
    is right for throughput, but the SLM measurement turned out to depend on it:
    the grating lock-in passed with the camera held at 12 fps and failed at the
    43 fps it defaults to. This lets the frame rate be set as an experimental
    variable instead of being a side effect of whatever exposure ran last.
    """
    global _FPS_PIN
    cam = getattr(camera, "_cam", None)
    if cam is None:
        return None
    _unlock_frame_rate(cam)
    lo = float(cam.AcquisitionFrameRate.GetMin())
    hi = float(cam.AcquisitionFrameRate.GetMax())
    if float(fps) <= 0:
        _FPS_PIN = None
        cam.AcquisitionFrameRate.SetValue(hi)
    else:
        _FPS_PIN = float(fps)
        cam.AcquisitionFrameRate.SetValue(min(hi, max(lo, float(fps))))
    return float(cam.AcquisitionFrameRate.GetValue())


def get_frame_rate(camera):
    cam = getattr(camera, "_cam", None)
    try:
        return float(cam.AcquisitionFrameRate.GetValue())
    except Exception:
        return None


# ------------------------------------------------------------ array transport
def decode_array(req, key):
    """Read an array sent either as nested JSON lists or as raw bytes in base64.

    JSON spends ~20 bytes per number, so a 1080x1920 input plane arrives as tens
    of MB of text that both ends must serialise and parse. That, not the optics,
    was the cost of a forward: 24 s per sample, of which the camera was 0.3 s.
    The base64 form carries the same array at its natural width and needs no
    number parsing at all. The list form still works, so older clients are
    unaffected.
    """
    b64 = req.get(key + "_b64")
    if b64 is None:
        return np.asarray(req[key])
    raw = base64.b64decode(b64)
    if req.get(key + "_zlib"):
        # The DMD plane is a binary mirror map, so it compresses by more than an
        # order of magnitude. That matters because the link to the cluster is a
        # Cloudflare quick tunnel, where bytes on the wire - not CPU - is what
        # a forward actually costs.
        raw = zlib.decompress(raw)
    a = np.frombuffer(raw, dtype=np.dtype(str(req.get(key + "_dtype", "uint8"))))
    shape = tuple(int(v) for v in req.get(key + "_shape", ()) or ())
    return a.reshape(shape) if shape else a


def encode_array(a, compress=True):
    """Inverse of decode_array. Only used when the client asks for it."""
    a = np.ascontiguousarray(a)
    raw = a.tobytes()
    if compress:
        raw = zlib.compress(raw, 1)
    return {"b64": base64.b64encode(raw).decode("ascii"), "zlib": bool(compress),
            "shape": list(a.shape), "dtype": a.dtype.str}


# ------------------------------------------------------------ measurements
def settled_grab(camera, flush=6):
    """Grab a frame after discarding queued ones.

    GenICam pipelines buffer several frames, so the first grabs after any
    change (exposure, DMD pattern) can still show the OLD state. Every
    measurement here goes through this or it reads the past.
    """
    f = None
    for _ in range(max(1, int(flush))):
        f = camera.grab()
    return f


def contrast_metric(onn, n=20, warmup=6):
    """Interleaved ON/OFF paired contrast with warm-up discard.

    Alternating ON,OFF,ON,OFF... so slow drift cancels within each pair; the
    first `warmup` pairs are dropped (a cold bench needs a few measurements to
    settle) and the statistics come from the steady state.
    """
    n = int(max(2, n))
    warmup = int(np.clip(warmup, 0, n - 2))
    stack = np.zeros((2 * n, 4, 4), dtype=int)
    stack[0::2] = 1
    Y = onn.forward(stack, progress=False).Y
    on = Y[0::2].reshape(n, -1).mean(axis=1)
    off = Y[1::2].reshape(n, -1).mean(axis=1)
    d = on - off
    d_ss = d[warmup:]
    std = float(d_ss.std(ddof=1)) if len(d_ss) > 1 else 0.0
    mean = float(d_ss.mean())
    return {
        "n": n, "warmup_discarded": warmup,
        "contrast_mean": mean,
        "contrast_std": std,
        "sem": (std / np.sqrt(len(d_ss))) if len(d_ss) > 1 else 0.0,
        "snr": (abs(mean) / std) if std > 0 else float("inf"),
        "on_mean": float(on[warmup:].mean()), "off_mean": float(off[warmup:].mean()),
        "per_run": [float(v) for v in d],
    }


def sweep_exposure(onn, dmd, camera, target_peak=200.0, max_iter=14, flush=6):
    """Bisect exposure until the all-ON frame peaks near target_peak.

    Guards against the classic trap: if the peak barely moves while exposure
    changes a lot, the frames are stale — the flush depth is raised and the
    point re-measured rather than believing the reading.
    """
    trace, notes = [], []
    dmd.project_input(np.ones((4, 4), dtype=int))
    time.sleep(max(onn.settle_s, 0.05))
    settled_grab(camera, flush)

    exposure = get_exposure_us(camera)
    if not np.isfinite(exposure) or exposure <= 0:
        exposure = 300.0
    lo_known = hi_known = None
    best = None

    def probe(exp_us, fl):
        if not set_exposure_us(camera, exp_us):
            return None, None
        time.sleep(0.2 + 3e-6 * exp_us)
        peak = float(settled_grab(camera, fl).max())
        return float(get_exposure_us(camera)), peak

    for _ in range(max_iter):
        readback, peak = probe(exposure, flush)
        if readback is None:
            return {"ok": False, "reason": "camera exposure not settable from Python",
                    "trace": trace}
        # stale-frame detector: big exposure change, negligible peak change
        if trace:
            de = abs(readback - trace[-1]["exposure_us"]) / max(trace[-1]["exposure_us"], 1)
            dp = abs(peak - trace[-1]["peak"])
            if de > 0.3 and dp < 3 and peak < 250:
                flush = min(24, flush * 2)
                notes.append(f"stale frames suspected -> flush raised to {flush}")
                readback, peak = probe(exposure, flush)
        trace.append({"exposure_us": round(readback, 1), "peak": peak})
        if best is None or abs(peak - target_peak) < abs(best[1] - target_peak):
            best = (exposure, peak)
        if 0.85 * target_peak <= peak <= 1.12 * target_peak:
            break
        if peak >= 250:
            # saturated: the reading carries no gradient, so step down hard
            hi_known = exposure
            exposure = (0.5 * (lo_known + exposure)) if lo_known is not None else exposure * 0.35
        elif peak < target_peak:
            lo_known = exposure
            exposure = (0.5 * (lo_known + hi_known)) if hi_known is not None else \
                exposure * float(np.clip(target_peak / max(peak, 1.0), 1.2, 3.0))
        else:
            hi_known = exposure
            exposure = (0.5 * (lo_known + exposure)) if lo_known is not None else \
                exposure * float(np.clip(target_peak / max(peak, 1.0), 0.3, 0.85))
        exposure = float(np.clip(exposure, EXPOSURE_MIN_US, EXPOSURE_MAX_US))

    if best is not None:
        set_exposure_us(camera, best[0])
        time.sleep(0.2)
        settled_grab(camera, flush)
    dmd.stop()
    final_peak = trace[-1]["peak"] if trace else None
    ok = best is not None and best[1] < 250
    return {"ok": ok, "exposure_us": round(float(get_exposure_us(camera)), 1),
            "final_peak": best[1] if best else final_peak, "flush_used": flush,
            "notes": notes, "trace": trace,
            "reason": None if ok else "could not find an unsaturated exposure"}


def find_roi(frame_on, frame_off, grid=(4, 4), pad=20, max_area_frac=0.5):
    """Locate the region where the DMD's light actually lands.

    Subtracting the two frames cancels everything static; whichever sign
    dominates (ON-bright or OFF-bright) is the region we read. The threshold
    is tightened until the bounding box is compact — a box covering most of
    the sensor means "found nothing", not "signal everywhere".
    """
    if float(frame_on.max()) >= 254 or float(frame_off.max()) >= 254:
        return {"ok": False, "reason": "frames are saturated - fix exposure before ROI"}
    diff = frame_on.astype(np.float64) - frame_off.astype(np.float64)
    sign = 1 if abs(diff.max()) >= abs(diff.min()) else -1
    s = diff * sign
    peak = float(s.max())
    if peak < 5.0:
        return {"ok": False, "reason": f"no modulated light found (peak diff {peak:.1f})"}

    H, W = frame_on.shape
    gh, gw = grid
    chosen = None
    for thr in (0.25, 0.4, 0.55, 0.7, 0.82):
        mask = s > thr * peak
        rows, cols = mask.mean(axis=1), mask.mean(axis=0)
        if rows.max() <= 0 or cols.max() <= 0:
            continue
        r_idx = np.where(rows > 0.25 * rows.max())[0]
        c_idx = np.where(cols > 0.25 * cols.max())[0]
        if len(r_idx) == 0 or len(c_idx) == 0:
            continue
        y0, y1 = max(0, int(r_idx[0]) - pad), min(H, int(r_idx[-1]) + pad + 1)
        x0, x1 = max(0, int(c_idx[0]) - pad), min(W, int(c_idx[-1]) + pad + 1)
        if ((y1 - y0) * (x1 - x0)) / float(H * W) <= max_area_frac:
            chosen = (x0, y0, x1, y1, thr)
            break
    if chosen is None:
        return {"ok": False, "reason": "modulated region too diffuse to bound "
                                       "(is the camera imaging the DMD plane?)"}

    x0, y0, x1, y1, thr = chosen
    h = max(gh, ((y1 - y0) // gh) * gh)
    w = max(gw, ((x1 - x0) // gw) * gw)
    roi = [int(x0), int(y0), int(w), int(h)]
    on_roi = float(pool_to_grid(frame_on, grid, roi).mean())
    off_roi = float(pool_to_grid(frame_off, grid, roi).mean())
    delta = abs(on_roi - off_roi)
    if delta < 3.0:
        return {"ok": False, "reason": f"candidate ROI has almost no contrast "
                                       f"({delta:.1f} counts)"}
    return {"ok": True, "roi": roi, "sign": "ON-bright" if sign > 0 else "OFF-bright",
            "threshold_used": thr, "peak_diff": peak, "roi_on": on_roi,
            "roi_off": off_roi, "roi_delta": delta,
            "area_frac": round((w * h) / float(H * W), 3)}


def write_yaml_values(path, roi=None, exposure_us=None):
    """Patch the yaml in place, preserving comments and layout."""
    try:
        with open(path) as f:
            text = f.read()
        stamp = time.strftime('%Y-%m-%d %H:%M')
        if roi is not None:
            text = re.sub(r"(?m)^(\s*detector_roi:).*$",
                          rf"\1 [{roi[0]}, {roi[1]}, {roi[2]}, {roi[3]}]"
                          f"   # set by /calibrate {stamp}", text)
        if exposure_us is not None:
            text = re.sub(r"(?m)^(\s*exposure_time_us:).*$",
                          rf"\1 {exposure_us}   # set by /calibrate {stamp}", text)
        with open(path, "w") as f:
            f.write(text)
        return {"written": True, "path": path}
    except Exception as e:
        return {"written": False, "error": str(e)}


def calibrate(onn, dmd, camera, profile, target_peak=200.0, n=20, warmup=6,
              write_yaml=True, flush=6):
    """The full tuning ritual in one call: exposure -> ROI -> verify.

    Safety: the pre-tuning contrast is measured first, and if the new settings
    come out WORSE the previous ROI/exposure are restored. Calibration must
    never leave a healthy bench in a worse state than it found it.
    """
    report = {}
    prev_roi = list(onn.detector_roi) if onn.detector_roi else None
    prev_exposure = get_exposure_us(camera)

    baseline = contrast_metric(onn, n=max(6, n // 2), warmup=min(warmup, max(2, n // 4)))
    report["baseline_metrics"] = {k: baseline[k] for k in
                                  ("contrast_mean", "contrast_std", "snr")}

    report["exposure"] = sweep_exposure(onn, dmd, camera, target_peak, flush=flush)
    flush = report["exposure"].get("flush_used", flush)

    dmd.project_input(np.ones((4, 4), dtype=int))
    time.sleep(max(onn.settle_s, 0.05))
    f_on = settled_grab(camera, flush).astype(np.float64)
    dmd.project_input(np.zeros((4, 4), dtype=int))
    time.sleep(max(onn.settle_s, 0.05))
    f_off = settled_grab(camera, flush).astype(np.float64)
    dmd.stop()

    roi_res = find_roi(f_on, f_off, grid=onn.detector_grid)
    report["roi"] = roi_res
    if roi_res.get("ok"):
        onn.detector_roi = tuple(roi_res["roi"])      # live, no restart needed
        profile["onn"]["detector_roi"] = roi_res["roi"]

    after = contrast_metric(onn, n=n, warmup=warmup)
    report["metrics"] = after

    worse = (baseline["snr"] > 3 and after["snr"] < baseline["snr"])
    if worse or not roi_res.get("ok"):
        if prev_roi is not None:
            onn.detector_roi = tuple(prev_roi)
            profile["onn"]["detector_roi"] = prev_roi
        if np.isfinite(prev_exposure):
            set_exposure_us(camera, prev_exposure)
            try:
                settled_grab(camera, flush)      # flush so the restored setting is live
            except Exception:
                pass
        report["reverted"] = True
        report["revert_reason"] = ("new settings scored worse than the previous ones"
                                   if worse else roi_res.get("reason"))
        report["restored"] = {"detector_roi": prev_roi,
                              "exposure_us": round(float(prev_exposure), 1)}
        report["ok"] = False
        return report

    report["reverted"] = False
    if write_yaml:
        report["yaml"] = write_yaml_values(PROFILE_PATH, roi=roi_res["roi"],
                                           exposure_us=report["exposure"].get("exposure_us"))
    report["ok"] = after["snr"] > 3
    return report


# ---------------------------------------------------- continuous timing burst
TIMING_BURST_VERSION = 1


_LAST_TIMING_SLM_IMAGE = None


def _timing_write_slm(slm, phase, *, vmin=0.0, vmax=2 * np.pi,
                      wrap=True, macropixel=None, tile="auto", repeats=1, resettle="rapid"):
    """Write one numerical phase mask without involving the HTTP handler.

    repeats>1 re-sends the same image back to back. Liquid crystal settles
    faster when the frame is refreshed a few times, and a single write here was
    the reason server-side SLM sweeps never got the same reset the client-side
    7-write path uses.
    """
    if phase is None:
        return None
    w = np.asarray(phase, dtype=np.float64)
    kw = {"vmin": vmin, "vmax": vmax, "wrap": wrap, "tile": tile}
    if macropixel is not None:
        kw["macropixel"] = macropixel
    H, W = slm.resolution[1], slm.resolution[0]
    image = to_slm_phase(w, (H, W), **kw)
    global _LAST_TIMING_SLM_IMAGE
    n = max(1, int(repeats))
    mode = str(resettle or "rapid").lower()
    prev = _LAST_TIMING_SLM_IMAGE if _LAST_TIMING_SLM_IMAGE is not None else np.zeros_like(image)
    if mode == "none":
        rep = slm.write(image, repeats=1)
    elif mode == "paced":             # one write per panel refresh
        rep = slm.write_sequence([image] * n, interval_s=SLM_FRAME_US / 1e6)
    elif mode == "toggle":            # switch old <-> new, landing on new: n writes
        rep = slm.write_sequence([image if i % 2 == 0 else prev for i in range(n | 1)])
    elif mode == "rapid":             # same frame n times, back to back
        rep = slm.write(image, repeats=n)
    else:
        raise ValueError(f"unknown slm_resettle {resettle!r}")
    _LAST_TIMING_SLM_IMAGE = image
    return {
        "input_shape": list(w.shape),
        "phase_min": int(image.min()),
        "phase_max": int(image.max()),
        "repeats": n,
        "resettle": mode,
        "write_seconds": rep.get("write_seconds"),
    }


def _timing_project_dmd(dmd, value):
    if value is None:
        return None
    x = np.asarray(value, dtype=np.uint8)
    if x.ndim != 2:
        raise ValueError(f"timing DMD state must be 2-D; got {x.shape}")
    if not np.all((x == 0) | (x == 1)):
        raise ValueError("timing DMD state must contain only 0 and 1")
    shown = dmd.project_input(x)
    return {"input_shape": list(x.shape), "shown_shape": list(np.asarray(shown).shape)}


def _timing_frame_summary(frame, *, preview_grid, feature_grid, feature_roi):
    f = np.asarray(frame, dtype=np.float64)
    preview = pool_to_grid(f, tuple(preview_grid), None)
    feature = pool_to_grid(f, tuple(feature_grid), feature_roi)
    return {
        "preview": preview.tolist(),
        "feature": feature.tolist(),
        "mean": float(f.mean()),
        "std": float(f.std()),
        "min": float(f.min()),
        "max": float(f.max()),
    }


def continuous_timing_burst(onn, laser, dmd, slm, camera, request):
    """Acquire a true server-side camera burst around one hardware command.

    No dark frame is subtracted. No full camera frame crosses the network. The
    camera is grabbed repeatedly inside one server request, so Cloudflare/JSON
    latency cannot be mistaken for hardware latency. The returned frame index is
    therefore the camera-queue delay observed by the physical server.
    """
    device = str(request.get("device", "")).lower().strip()
    if device not in {"laser", "dmd", "slm", "both"}:
        raise ValueError("device must be laser, dmd, slm, or both")

    pre_frames = max(2, int(request.get("pre_frames", 4)))
    post_frames = max(3, int(request.get("post_frames", 10)))
    prime_frames = max(0, int(request.get("prime_frames", 4)))
    preview_grid = tuple(int(v) for v in request.get("preview_grid", [45, 80]))
    feature_grid = tuple(int(v) for v in request.get("feature_grid", [16, 32]))
    feature_roi = request.get("feature_roi", None)
    if feature_roi is None:
        feature_roi = list(onn.detector_roi) if onn.detector_roi else None
    if feature_roi is not None:
        feature_roi = tuple(int(v) for v in feature_roi)

    laser_power_mw = request.get("laser_power_mw", None)
    if laser_power_mw is not None:
        laser.set_power_mw(float(laser_power_mw))

    # Establish baseline before the continuous burst.
    if request.get("laser_before") is True:
        laser.emission_on()
    elif request.get("laser_before") is False:
        laser.emission_off()
    dmd_before_info = _timing_project_dmd(dmd, request.get("dmd_before"))
    slm_before_info = _timing_write_slm(
        slm,
        request.get("slm_before"),
        vmin=float(request.get("slm_vmin", 0.0)),
        vmax=float(request.get("slm_vmax", 2 * np.pi)),
        wrap=bool(request.get("slm_wrap", True)),
        macropixel=request.get("slm_macropixel", None),
        repeats=int(request.get("slm_repeats", SLM_WRITE_REPEATS)),
        resettle=request.get("slm_resettle", "rapid"),
    )
    baseline_wait_s = max(0.0, float(request.get("baseline_wait_s", 0.0)))
    if baseline_wait_s:
        time.sleep(baseline_wait_s)

    # Drain old camera buffers locally. These frames are intentionally omitted.
    for _ in range(prime_frames):
        camera.grab()

    records = []
    frame_times = []
    start = time.perf_counter()
    for index in range(pre_frames):
        f0 = time.perf_counter()
        frame = camera.grab()
        f1 = time.perf_counter()
        rec = _timing_frame_summary(
            frame,
            preview_grid=preview_grid,
            feature_grid=feature_grid,
            feature_roi=feature_roi,
        )
        rec.update({"phase": "pre", "index": index, "grab_start": f0,
                    "grab_end": f1, "grab_seconds": f1 - f0})
        records.append(rec)
        frame_times.append(f1)

    command_start = time.perf_counter()
    command_info = {}
    if device == "laser":
        if request.get("laser_after") is True:
            laser.emission_on()
        elif request.get("laser_after") is False:
            laser.emission_off()
        else:
            raise ValueError("laser timing requires laser_after")
        command_info["laser"] = laser.status()
    elif device == "dmd":
        command_info["dmd"] = _timing_project_dmd(dmd, request.get("dmd_after"))
    elif device == "slm":
        command_info["slm"] = _timing_write_slm(
            slm,
            request.get("slm_after"),
            vmin=float(request.get("slm_vmin", 0.0)),
            vmax=float(request.get("slm_vmax", 2 * np.pi)),
            wrap=bool(request.get("slm_wrap", True)),
            macropixel=request.get("slm_macropixel", None),
            repeats=int(request.get("slm_repeats", SLM_WRITE_REPEATS)),
            resettle=request.get("slm_resettle", "rapid"),
        )
    else:  # both
        command_info["dmd"] = _timing_project_dmd(dmd, request.get("dmd_after"))
        command_info["slm"] = _timing_write_slm(
            slm,
            request.get("slm_after"),
            vmin=float(request.get("slm_vmin", 0.0)),
            vmax=float(request.get("slm_vmax", 2 * np.pi)),
            wrap=bool(request.get("slm_wrap", True)),
            macropixel=request.get("slm_macropixel", None),
            repeats=int(request.get("slm_repeats", SLM_WRITE_REPEATS)),
            resettle=request.get("slm_resettle", "rapid"),
        )
    command_end = time.perf_counter()

    for index in range(post_frames):
        f0 = time.perf_counter()
        frame = camera.grab()
        f1 = time.perf_counter()
        rec = _timing_frame_summary(
            frame,
            preview_grid=preview_grid,
            feature_grid=feature_grid,
            feature_roi=feature_roi,
        )
        rec.update({"phase": "post", "index": index, "grab_start": f0,
                    "grab_end": f1, "grab_seconds": f1 - f0})
        records.append(rec)
        frame_times.append(f1)

    # Relative timestamps are easier to interpret than machine perf_counter values.
    for rec in records:
        rec["seconds_from_command_start"] = float(rec.pop("grab_end") - command_start)
        rec["seconds_from_command_end"] = float(
            rec["seconds_from_command_start"] - (command_end - command_start)
        )
        rec.pop("grab_start", None)

    if request.get("laser_off_after", False):
        laser.emission_off()

    return {
        "ok": True,
        "timing_burst_version": TIMING_BURST_VERSION,
        "device": device,
        "pre_frames": pre_frames,
        "post_frames": post_frames,
        "prime_frames": prime_frames,
        "preview_grid": list(preview_grid),
        "feature_grid": list(feature_grid),
        "feature_roi": list(feature_roi) if feature_roi is not None else None,
        "command_seconds": float(command_end - command_start),
        "burst_seconds": float(time.perf_counter() - start),
        "command_info": command_info,
        "baseline_info": {"dmd": dmd_before_info, "slm": slm_before_info},
        "records": records,
    }


# ------------------------------------------------------------------- server
def main():
    use_laser = "--no-laser" not in sys.argv
    profile = load_profile(PROFILE_PATH)
    print("connecting bench...")
    laser, dmd, slm, camera = build_bench(profile, use_laser)
    onn = ONNForward.from_profile(dmd, camera, profile)
    bench_lock = threading.RLock()
    if TOKEN:
        print("  auth: ON (X-ONN-Token header required)")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self):
            if not TOKEN:
                return True
            if self.headers.get("X-ONN-Token") == TOKEN:
                return True
            self._send({"error": "missing or bad X-ONN-Token"}, 401)
            return False

        def _config_echo(self):
            return {"profile_path": PROFILE_PATH,
                    "detector_roi": list(onn.detector_roi) if onn.detector_roi else None,
                    "detector_grid": list(onn.detector_grid),
                    "settle_s": onn.settle_s,
                    "frames_per_input": onn.frames_per_input,
                    "exposure_us": get_exposure_us(camera),
                    "timing_burst_version": TIMING_BURST_VERSION}

        def do_GET(self):
            if not self._authed():
                return
            try:
                if self.path == "/status":
                    s = {d.name: d.status() for d in (laser, dmd, slm, camera)}
                    s["config"] = self._config_echo()
                    self._send(s)
                elif self.path == "/frame":
                    self._send({"frame": camera.grab().tolist()})
                else:
                    self._send({"error": "unknown path"}, 404)
            except Exception as e:
                self._send({"error": str(e)}, 500)

        def do_POST(self):
            if not self._authed():
                return
            try:
                n_bytes = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n_bytes) or b"{}")

                if self.path == "/forward":
                    X = decode_array(req, "X")
                    r = onn.forward(X, keep_frames=bool(req.get("keep_frames", False)),
                                    progress=False)
                    out = {"Y": r.Y.tolist(), "t_wall": r.t_wall.tolist()}
                    if r.frames is not None:
                        # Camera frames are the one big thing going back. Only
                        # send them packed when the client says it understands
                        # the packed form.
                        if bool(req.get("binary_frames", False)):
                            out["frames_packed"] = encode_array(r.frames)
                        else:
                            out["frames"] = r.frames.tolist()
                    self._send(out)

                elif self.path == "/slm":
                    # verify=True reads the SLM monitor back and compares it to the
                    # frame that was sent. The SDK's return codes cannot tell you
                    # whether a pattern physically reached the panel; this can.
                    verify = bool(req.get("verify", False))
                    repeats = max(1, int(req.get("repeats", SLM_WRITE_REPEATS)))
                    if req.get("blank"):
                        rep = slm.blank(repeats=repeats)
                        out = {"ok": True, "blank": True}
                    else:
                        w = np.asarray(req["phase"], dtype=np.float64)
                        kw = {k: req[k] for k in ("vmin", "vmax", "wrap", "macropixel", "tile")
                              if req.get(k) is not None}
                        H, W = slm.resolution[1], slm.resolution[0]
                        img = to_slm_phase(w, (H, W), **kw)
                        rep = slm.write(img, repeats=repeats)
                        out = {"ok": True, "input_shape": list(w.shape),
                               "phase_min": int(img.min()), "phase_max": int(img.max())}
                    out["repeats"] = rep.get("repeats")
                    out["write_seconds"] = rep.get("write_seconds")
                    if verify:
                        out["verify"] = slm.verify_last_write()
                        out["window"] = slm.window_health()
                    self._send(out)

                elif self.path == "/upload":
                    if not UPLOAD_KEY or self.headers.get("X-Upload-Key") != UPLOAD_KEY:
                        self._send({"error": "uploads disabled or bad key"}, 403)
                        return
                    name = os.path.basename(str(req.get("name", "")))
                    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}\.png", name):
                        self._send({"error": "name must be a plain .png filename"}, 400)
                        return
                    blob = base64.b64decode(req.get("b64", ""), validate=True)
                    if not blob.startswith(b"\x89PNG") or len(blob) > UPLOAD_MAX_BYTES:
                        self._send({"error": "not a PNG, or too large"}, 400)
                        return
                    os.makedirs(UPLOAD_DIR, exist_ok=True)
                    with open(os.path.join(UPLOAD_DIR, name), "wb") as f:
                        f.write(blob)
                    self._send({"ok": True, "saved": name, "bytes": len(blob)})

                elif self.path == "/slm_lut":
                    # Swap the phase LUT at runtime. The LUT is what turns a grey
                    # level into a drive voltage, so a bad one leaves the SLM
                    # accepting every pattern while barely modulating the light.
                    # A/B-ing two LUTs against the camera is the only way to tell.
                    out = slm.load_lut(req["lut"]) if req.get("lut") else slm.status()
                    self._send(out)

                elif self.path == "/exposure":
                    # Set camera exposure directly. "slm_frames": N sets it to N
                    # whole SLM frame periods, which is what makes SLM measurements
                    # immune to liquid-crystal flicker.
                    if req.get("slm_frames") is not None:
                        us = float(req["slm_frames"]) * SLM_FRAME_US
                    else:
                        us = float(req["us"])
                    took = set_exposure_us(camera, us)
                    # Optional: pin the frame rate too. Applied after the
                    # exposure because set_exposure_us resets it to the maximum.
                    if req.get("fps") is not None:
                        set_frame_rate(camera, float(req["fps"]))
                    now = get_exposure_us(camera)
                    self._send({"ok": bool(took), "requested_us": us,
                                "exposure_us": now,
                                "fps": get_frame_rate(camera),
                                "fps_pin": _FPS_PIN,
                                "slm_frames": now / SLM_FRAME_US,
                                "slm_frame_us": SLM_FRAME_US})

                elif self.path == "/laser":
                    if "power_mw" in req:
                        laser.set_power_mw(float(req["power_mw"]))
                    if req.get("emission") is True:
                        laser.emission_on()
                    if req.get("emission") is False:
                        laser.emission_off()
                    self._send(laser.status())

                elif self.path == "/timing_burst":
                    with bench_lock:
                        self._send(continuous_timing_burst(
                            onn, laser, dmd, slm, camera, req
                        ))

                elif self.path == "/metrics":
                    self._send(contrast_metric(onn, n=int(req.get("n", 20)),
                                               warmup=int(req.get("warmup", 6))))

                elif self.path == "/calibrate":
                    self._send(calibrate(onn, dmd, camera, profile,
                                         target_peak=float(req.get("target_peak", 200.0)),
                                         n=int(req.get("n", 20)),
                                         warmup=int(req.get("warmup", 6)),
                                         write_yaml=bool(req.get("write_yaml", True))))
                else:
                    self._send({"error": "unknown path"}, 404)
            except Exception as e:
                self._send({"error": str(e)}, 500)

        def log_message(self, fmt, *args):
            print(f"  [{self.address_string()}] {fmt % args}")

    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"\nserving bench on http://0.0.0.0:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_bench(laser, dmd, slm, camera, use_laser)


if __name__ == "__main__":
    main()

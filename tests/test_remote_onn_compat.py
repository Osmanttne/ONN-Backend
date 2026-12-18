"""v1 compatibility suite. SIM ONLY: it fires the laser and moves devices.

Drives bench_server.py exactly the way Ray's notebook (remote_onn.RemoteONN)
and the local SLM_* / LASER_POWER_SWEEP scripts do.

    py -3.10 bench_server.py --sim --port 8799      (window 1, repo root)
    py -3.10 tests/test_remote_onn_compat.py        (window 2, repo root)
"""
import json, os, sys, urllib.request, urllib.error
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from remote_onn import RemoteONN

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8799"
TOKEN = os.environ.get("ONN_TOKEN") or open(os.path.join(ROOT, "config", ".onn_token")).read().strip()
ok = lambda m: print(f"PASS  {m}")

h = json.loads(urllib.request.urlopen(URL + "/health").read())
if not h.get("sim"):
    raise SystemExit("refusing to run: server is on REAL hardware (start it with --sim)")

# 1. RemoteONN, exactly as Ray constructs it
try:
    RemoteONN(URL).status(); raise SystemExit("no-token call accepted")
except RuntimeError as e:
    assert "401" in str(e); ok("RemoteONN without token -> 401")
onn = RemoteONN(URL, token=TOKEN)
st = onn.status()
assert {"laser", "dmd", "slm", "camera", "config"} <= set(st); ok("status()")
assert onn.config()["timing_burst_version"] == 1; ok("config() incl. timing_burst_version")

X = (np.random.default_rng(1).random((5, 4, 4)) > 0.5).astype(np.float32)
Y = onn.forward(X)                                   # packed X_b64 + zlib
assert Y.shape == (5, 4, 4); ok(f"forward() packed input {X.shape} -> {Y.shape}")
Y2, frames = onn.forward(X, keep_frames=True)        # binary_frames
assert frames.ndim == 3 and frames.shape[0] == 5, frames.shape   # float64: grab_mean, as in v1
ok(f"forward(keep_frames=True) -> frames_packed {frames.shape} {frames.dtype}")
f = onn.frame(); assert f.ndim == 2; ok(f"frame() {f.shape}")
assert onn.laser(power_mw=8.0)["power_mw"] == 8.0; ok("laser(power_mw=8)")
try:
    onn.laser(power_mw=999); raise SystemExit("cap bypassed")
except RuntimeError as e:
    assert "cap" in str(e); ok("laser cap enforced via v1 path")
r = onn.set_slm(np.eye(4), vmin=0, vmax=1)
assert r["ok"] and r["repeats"] == 7, r; ok("set_slm() -> 7 writes by default (SLM_WRITE_REPEATS)")
assert onn.blank_slm()["blank"]; ok("blank_slm()")
assert "snr" in onn.metrics(n=6, warmup=2); ok("metrics()")
assert "ok" in onn.calibrate(n=6, warmup=2); ok("calibrate()")

# 2. v1 extras used by the local scripts and notebooks
def post(path, payload, extra=None):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
        headers={"X-ONN-Token": TOKEN, "Content-Type": "application/json", **(extra or {})})
    try:
        return 200, json.loads(urllib.request.urlopen(req, timeout=60).read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())

c, r = post("/slm", {"phase": np.eye(4).tolist(), "repeats": 3, "tile": True, "verify": True})
assert c == 200 and r["repeats"] == 3 and "verify" in r and "window" in r, r
ok("/slm repeats + tile + verify")
c, r = post("/exposure", {"us": 5000, "fps": 12}); assert c == 200 and "fps_pin" in r, r
ok("/exposure us + fps")
c, r = post("/exposure", {"slm_frames": 2}); assert c == 200 and abs(r["requested_us"] - 2e6 / 31) < 1, r
ok("/exposure slm_frames")
c, r = post("/slm_lut", {}); assert c == 200 and "lut" in r, r; ok("/slm_lut (status)")
c, r = post("/timing_burst", {"device": "slm", "slm_after": np.eye(4).tolist(), "pre_frames": 2,
                               "post_frames": 3, "prime_frames": 0, "preview_grid": [9, 16],
                               "feature_grid": [4, 4], "slm_repeats": 7})
assert c == 200 and r["ok"] and len(r["records"]) == 5 and r["command_info"]["slm"]["repeats"] == 7, r
ok("/timing_burst device=slm, 7 repeats")
c, r = post("/timing_burst", {"device": "laser", "laser_after": False, "pre_frames": 2,
                               "post_frames": 3, "prime_frames": 0})
assert c == 200 and r["ok"], r; ok("/timing_burst device=laser")
c, r = post("/upload", {"name": "x.png", "b64": ""})
assert c == 403, (c, r); ok("/upload refused without ONN_UPLOAD_KEY")

# 3. the same features through the v2 client
from remote_bench import RemoteBench
b = RemoteBench(URL, token=TOKEN, client="oz@compat")
assert b.onn.set_slm(np.eye(4))["repeats"] == 7; ok("RemoteBench onn.set_slm -> 7 writes")
assert b.slm.verify_last_write()["ok"]; ok("RemoteBench slm.verify_last_write")
big = (np.random.default_rng(2).random((3, 64, 64)) > 0.5).astype(np.int64)   # > 64 kB -> zlib
assert b.forward(big).shape[0] == 3; ok("RemoteBench forward with compressed (__ndz__) input")

print("\nALL V1 COMPAT TESTS PASSED")

"""Remote-bench test suite. SIM ONLY: it fires the laser and moves devices.

    py -3.10 bench_server.py --sim --port 8799      (window 1, repo root)
    py -3.10 tests/test_remote_bench.py              (window 2, repo root)
"""
import json, os, sys, threading, time, urllib.request, urllib.error
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from remote_bench import RemoteBench, RemoteError, BenchBusyError

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8799"
TOKEN = os.environ.get("ONN_TOKEN") or open(os.path.join(os.path.dirname(__file__), "..", "config", ".onn_token")).read().strip()
ok = lambda m: print(f"PASS  {m}")

# 1. auth
code = None
try:
    urllib.request.urlopen(urllib.request.Request(URL + "/status"), timeout=10)
except urllib.error.HTTPError as e:
    code = e.code
assert code == 401, code; ok("no token -> 401")
try:
    RemoteBench(URL, token="wrong").devices(); raise SystemExit("bad token accepted")
except RemoteError as e:
    assert e.status == 401; ok("bad token -> 401")
h = json.loads(urllib.request.urlopen(URL + "/health").read())
if not h.get("sim"):
    raise SystemExit("refusing to run: server is on REAL hardware (start it with --sim)")
assert h["ok"]; ok("/health open, no hardware; server is in sim mode")

bench = RemoteBench(URL, token=TOKEN, client="oz@test")

# 2. discovery + device proxies
cat = bench.devices()
assert set(cat["devices"]) == {"laser", "dmd", "slm", "camera", "onn"}, cat["devices"].keys()
print("      devices:", {k: list(v["methods"]) for k, v in cat["devices"].items()})
ok("devices listed with methods")

bench.laser.set_power_mw(5)
assert abs(bench.laser.get_power_mw() - 5) < 1e-9; ok("bench.laser.set_power_mw(5) round trip")
try:
    bench.laser.set_power_mw(999); raise SystemExit("cap bypassed")
except RemoteError as e:
    assert e.remote_type == "ValueError" and "cap" in str(e); ok(f"driver safety cap enforced remotely: {e}")
try:
    bench.laser.connect
    raise SystemExit("non-whitelisted method exposed")
except AttributeError:
    ok("non-whitelisted method hidden client-side")
try:
    bench.call("laser", "_query", "SYST:INF:MOD?"); raise SystemExit("private call allowed")
except RemoteError as e:
    assert e.status == 403; ok("non-whitelisted method refused server-side (403)")
bench.laser.set_power_mw(10)

# 3. binary frames keep dtype/shape
f = bench.frame()
assert f.dtype == np.uint8 and f.ndim == 2, (f.dtype, f.shape); ok(f"camera.grab -> {f.shape} {f.dtype} (binary)")

# 4. forward / metrics
X = (np.random.default_rng(0).random((6, 4, 4)) > 0.5).astype(int)
Y = bench.forward(X)
assert Y.shape == (6, 4, 4); ok(f"forward {X.shape} -> {Y.shape}")
m = bench.metrics(n=8, warmup=2)
assert "snr" in m; ok(f"metrics snr={m['snr']:.1f}")
cfg = bench.onn.configure(settle_s=0.0)
assert cfg["settle_s"] == 0.0; ok("onn.configure live")

# 5. torch tensors accepted if torch present
try:
    import torch
    Yt = bench.forward(torch.tensor(X)); assert Yt.shape == (6, 4, 4); ok("torch tensor input")
except ImportError:
    print("SKIP  torch not installed here")

# 6. run(): code executes on the server, loop in one round trip
def sweep(bench, powers, n=2):
    out = []
    for p in powers:
        bench.laser.set_power_mw(p)
        out.append(float(bench.camera.grab_mean(n).mean()))
    print(f"swept {len(powers)} powers on the bench")
    bench.laser.set_power_mw(10)
    return {"powers": powers, "mean_counts": np.array(out)}
r = bench.run(sweep, powers=[2, 4, 6, 8])
assert r["mean_counts"].shape == (4,); ok(f"run(sweep) -> {np.round(r['mean_counts'], 1)}")

def boom(bench):
    return 1 / 0
try:
    bench.run(boom); raise SystemExit("error swallowed")
except RemoteError as e:
    assert e.remote_type == "ZeroDivisionError" and "boom" in e.remote_traceback; ok("remote exception + traceback returned")

# 7. lock: two clients at once never overlap on hardware
def slow(bench, tag, dur):
    t0 = time.time(); time.sleep(dur); return (tag, t0, time.time())
spans, errs = [], []
def worker(tag):
    try:
        spans.append(RemoteBench(URL, token=TOKEN, client=tag).run(slow, tag=tag, dur=1.0, echo=False))
    except Exception as e:
        errs.append(e)
ts = [threading.Thread(target=worker, args=(f"user{i}",)) for i in range(3)]
t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]
assert not errs, errs
spans.sort(key=lambda s: s[1])
overlap = any(spans[i + 1][1] < spans[i][2] - 1e-3 for i in range(len(spans) - 1))
assert not overlap, spans
ok(f"3 concurrent clients serialized, total {time.time() - t0:.1f}s (no overlap)")

# 8. busy: short wait while someone holds it -> 423 naming the holder
holder = threading.Thread(target=lambda: RemoteBench(URL, token=TOKEN, client="ray@a100").run(slow, tag="ray", dur=2.0, echo=False))
holder.start(); time.sleep(0.3)
try:
    RemoteBench(URL, token=TOKEN, client="oz@a100", wait_s=0.2).laser.status(); raise SystemExit("no busy")
except BenchBusyError as e:
    assert "ray@a100" in str(e); ok(f"busy -> 423: {e}")
holder.join()

# 9. v1 endpoints unchanged (what RemoteONN / Ray's notebook send)
def v1(method, path, payload=None):
    req = urllib.request.Request(URL + path, method=method,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"X-ONN-Token": TOKEN, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())
st = v1("GET", "/status")
assert {"laser", "dmd", "slm", "camera", "config"} <= set(st); ok("v1 GET /status format")
out = v1("POST", "/forward", {"X": X.tolist()})
assert np.asarray(out["Y"]).shape == (6, 4, 4) and len(out["t_wall"]) == 6; ok("v1 POST /forward format")
assert "snr" in v1("POST", "/metrics", {"n": 6, "warmup": 2}); ok("v1 POST /metrics")
assert v1("POST", "/slm", {"phase": np.eye(4).tolist()})["ok"]; ok("v1 POST /slm")
assert "power_mw" in v1("POST", "/laser", {"power_mw": 10.0}); ok("v1 POST /laser")
cal = v1("POST", "/calibrate", {"n": 6, "warmup": 2})
assert "metrics" in cal or "roi" in cal; ok(f"v1 POST /calibrate (sim: yaml not written), ok={cal.get('ok')}")

print("\nALL TRACK A TESTS PASSED")

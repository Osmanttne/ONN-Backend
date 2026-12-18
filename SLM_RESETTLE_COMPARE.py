"""Which SLM write procedure makes a grating show up at the camera?

The SLM's effect has been coming and going on a timescale of minutes, so
comparing methods in separate runs cannot separate "this method helps" from
"it happened to be a good few minutes". Here every cycle runs every condition
once, in an order that rotates each cycle, so any on/off drift lands on all of
them equally. Directions alternate by cycle so slow drift cancels in the lock-in.

Conditions (all: flat <-> binary grating at grey 128 = pi, the efficiency peak)
    none    one write per pattern change
    rapid   the same frame sent 7x back to back (~75 ms)
    paced   the same frame sent 7x, one per 31 Hz panel refresh (~230 ms)
    toggle  switch old <-> new 7 times, landing on new
    NULL    flat <-> flat with rapid writes: the noise floor

    py -3.10 SLM_RESETTLE_COMPARE.py
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

URL = "http://127.0.0.1:8765"
# bench_server.py requires the token; onn_server.py ignores it unless ONN_TOKEN is set.
import os as _os
from pathlib import Path as _Path
_TOKEN_FILE = _Path(__file__).resolve().parent / "config" / ".onn_token"
AUTH = {"X-ONN-Token": _os.environ.get("ONN_TOKEN") or
        (_TOKEN_FILE.read_text().strip() if _TOKEN_FILE.exists() else "")}
LASER_MW = 12.0
WARMUP_S = 8.0
CYCLES = 12
PRE, POST, TAIL = 6, 26, 18
PREVIEW = (54, 96)
PERIOD_PX = 8
DMD_N = 16
SIG_T = 5.0
MODES = ("none", "rapid", "paced", "toggle")


def post(path, payload, timeout=300):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **AUTH}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=AUTH), timeout=timeout) as r:
        return json.loads(r.read())


def ab(**kw):
    p = dict(device="slm", pre_frames=PRE, post_frames=POST, prime_frames=2,
             preview_grid=list(PREVIEW), feature_grid=[4, 4],
             laser_power_mw=LASER_MW, laser_before=True, laser_after=True, slm_repeats=7)
    p.update(kw)
    recs = post("/timing_burst", p)["records"]
    a = np.array([x["preview"] for x in recs if x["phase"] == "pre"], dtype=float)
    b = np.array([x["preview"] for x in recs if x["phase"] == "post"], dtype=float)
    return b[-TAIL:].mean(axis=0) - a[-TAIL:].mean(axis=0)


def stats(fwd, rev):
    m = min(len(fwd), len(rev))
    D = (np.asarray(fwd[:m]) - np.asarray(rev[:m])) / 2.0
    mean_img = D.mean(axis=0)
    sem = D.std(axis=0, ddof=1) / math.sqrt(len(D))
    t = np.divide(mean_img, sem, out=np.zeros_like(mean_img), where=sem > 0)
    return dict(frac=float((np.abs(t) > SIG_T).mean()), max_t=float(np.abs(t).max()),
                rms=float(np.sqrt((mean_img ** 2).mean())), n_pairs=int(len(D)))


def main() -> int:
    st = get("/status")
    W = st["slm"].get("shape", [1152, 1920])[1]
    x = np.arange(W)
    flat = np.zeros((1, W)).tolist()
    grating = np.where((x // (PERIOD_PX // 2)) % 2 == 1, math.pi, 0.0)[None, :].tolist()
    ZERO = np.zeros((DMD_N, DMD_N), int).tolist()
    ONE = np.ones((DMD_N, DMD_N), int).tolist()
    print(f"camera {st['camera'].get('fps')} fps | laser {LASER_MW} mW | {CYCLES} interleaved cycles\n",
          flush=True)

    conds = list(MODES) + ["NULL"]
    fwd = {c: [] for c in conds}
    rev = {c: [] for c in conds}
    try:
        post("/laser", {"power_mw": LASER_MW, "emission": True})
        time.sleep(WARMUP_S)
        # DMD bright state, measured, not assumed
        p = dict(device="dmd", pre_frames=PRE, post_frames=POST, prime_frames=2,
                 preview_grid=list(PREVIEW), feature_grid=[4, 4], laser_power_mw=LASER_MW,
                 laser_before=True, laser_after=True, dmd_before=ONE, dmd_after=ZERO)
        recs = post("/timing_burst", p)["records"]
        a = np.mean([r["mean"] for r in recs if r["phase"] == "pre"][-TAIL:])
        b = np.mean([r["mean"] for r in recs if r["phase"] == "post"][-TAIL:])
        BRIGHT = ZERO if b > a else ONE

        t0 = time.time()
        for c in range(CYCLES):
            order = conds[c % len(conds):] + conds[:c % len(conds)]
            forward = (c % 2 == 0)
            for cond in order:
                if cond == "NULL":
                    kw = dict(slm_before=flat, slm_after=flat, slm_resettle="rapid")
                else:
                    before, after = (flat, grating) if forward else (grating, flat)
                    kw = dict(slm_before=before, slm_after=after, slm_resettle=cond)
                d = ab(dmd_before=BRIGHT, slm_vmin=0.0, slm_vmax=2 * math.pi, slm_wrap=False, **kw)
                (fwd if forward else rev)[cond].append(d)
            print(f"  cycle {c+1:2d}/{CYCLES} done ({time.time()-t0:5.0f} s)", flush=True)
    finally:
        try:
            post("/slm", {"blank": True})
        finally:
            post("/laser", {"emission": False})

    res = {c: stats(fwd[c], rev[c]) for c in conds}
    floor = max(res["NULL"]["frac"], 1e-3)
    print()
    print("=" * 74)
    print(f"  {'condition':10} {'sig pixels':>11} {'max|t|':>8} {'RMS':>7} {'vs NULL':>9}")
    for c in conds:
        r = res[c]
        tag = "" if c == "NULL" else f"{r['frac']/floor:8.1f}x"
        print(f"  {c:10} {100*r['frac']:10.1f}% {r['max_t']:8.1f} {r['rms']:7.3f} {tag:>9}")
    print("=" * 74)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path("outcomes") / f"slm_resettle_compare_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "slm_resettle_compare.json").write_text(json.dumps(
        dict(cycles=CYCLES, laser_mw=LASER_MW, camera_fps=st["camera"].get("fps"), results=res), indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    cols = ["#4C78A8"] * len(MODES) + ["0.6"]
    a1.bar(conds, [100 * res[c]["frac"] for c in conds], color=cols)
    a1.set_ylabel(f"significant pixels (%), |t| > {SIG_T:g}")
    a2.bar(conds, [res[c]["max_t"] for c in conds], color=cols)
    a2.set_ylabel("max |t|")
    fig.suptitle(f"SLM write procedure vs grating visibility (interleaved, {CYCLES} cycles, "
                 f"{LASER_MW:g} mW, camera {st['camera'].get('fps'):g} fps)")
    fig.tight_layout()
    fig.savefig(d / "slm_resettle_compare.pdf")
    plt.close(fig)
    print(f"  saved: {d / 'slm_resettle_compare.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Show what the camera actually sees: flat SLM vs the strongest SLM patterns.

The lock-in gates probe a faint 8-pixel binary grating. This uses the biggest
effects the SLM can produce - a full-depth blazed grating (steers the whole beam
into one order) and a coarse pi grating - and saves the camera images side by
side, so the result can be judged by eye as well as by number.

Each pattern is measured in drift-cancelling pairs (flat -> P, then P -> flat).

    py -3.10 SLM_VISUAL_CHECK.py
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
PAIRS = 3
PRE, POST, TAIL = 6, 26, 18
GRID = (216, 384)          # 10x10-pixel pooling of the 2160x4096 camera
DMD_N = 16
SIG_T = 5.0


def post(path, payload, timeout=600):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **AUTH}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=AUTH), timeout=timeout) as r:
        return json.loads(r.read())


def burst(before, after, bright):
    p = dict(device="slm", pre_frames=PRE, post_frames=POST, prime_frames=2,
             preview_grid=list(GRID), feature_grid=[4, 4], laser_power_mw=LASER_MW,
             laser_before=True, laser_after=True, dmd_before=bright, slm_repeats=7,
             slm_before=before, slm_after=after, slm_vmin=0.0, slm_vmax=2 * math.pi, slm_wrap=False)
    recs = post("/timing_burst", p)["records"]
    a = np.array([x["preview"] for x in recs if x["phase"] == "pre"], dtype=float)[-TAIL:].mean(0)
    b = np.array([x["preview"] for x in recs if x["phase"] == "post"], dtype=float)[-TAIL:].mean(0)
    return a, b


def main() -> int:
    st = get("/status")
    W = st["slm"].get("shape", [1152, 1920])[1]
    x = np.arange(W)
    flat = np.zeros((1, W)).tolist()
    patterns = {
        "blazed, period 4 px, full depth": (((x % 4) / 4.0) * 2 * math.pi)[None, :].tolist(),
        "binary pi, period 64 px": np.where((x // 32) % 2 == 1, math.pi, 0.0)[None, :].tolist(),
    }
    ZERO = np.zeros((DMD_N, DMD_N), int).tolist()
    ONE = np.ones((DMD_N, DMD_N), int).tolist()
    res = {}
    try:
        post("/laser", {"power_mw": LASER_MW, "emission": True})
        time.sleep(WARMUP_S)
        p = dict(device="dmd", pre_frames=PRE, post_frames=POST, prime_frames=2, preview_grid=[54, 96],
                 feature_grid=[4, 4], laser_power_mw=LASER_MW, laser_before=True, laser_after=True,
                 dmd_before=ONE, dmd_after=ZERO)
        recs = post("/timing_burst", p)["records"]
        a = np.mean([r["mean"] for r in recs if r["phase"] == "pre"][-TAIL:])
        b = np.mean([r["mean"] for r in recs if r["phase"] == "post"][-TAIL:])
        bright = ZERO if b > a else ONE

        for name, pat in patterns.items():
            flats, pats, d_f, d_r = [], [], [], []
            for _ in range(PAIRS):
                f0, p1 = burst(flat, pat, bright)       # flat -> pattern
                p0, f1 = burst(pat, flat, bright)       # pattern -> flat
                flats += [f0, f1]
                pats += [p1, p0]
                d_f.append(p1 - f0)
                d_r.append(f1 - p0)
            D = (np.asarray(d_f) - np.asarray(d_r)) / 2.0        # pattern - flat, drift cancelled
            m = D.mean(0)
            sem = D.std(0, ddof=1) / math.sqrt(len(D))
            t = np.divide(m, sem, out=np.zeros_like(m), where=sem > 0)
            res[name] = dict(flat=np.mean(flats, 0), pat=np.mean(pats, 0), diff=m, t=t,
                             sig=float((np.abs(t) > SIG_T).mean()), max_t=float(np.abs(t).max()),
                             mean_change=float(m.mean()), rms_change=float(np.sqrt((m ** 2).mean())))
            r = res[name]
            print(f"  {name:32} | mean change {r['mean_change']:+6.2f} DN | rms change {r['rms_change']:5.2f} DN"
                  f" | sig {100*r['sig']:5.1f}%  max|t| {r['max_t']:6.1f}", flush=True)
    finally:
        try:
            post("/slm", {"blank": True})
        finally:
            post("/laser", {"emission": False})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path("outcomes") / f"slm_visual_check_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(res), 4, figsize=(18, 4.2 * len(res)), squeeze=False)
    for row, (name, r) in zip(axes, res.items()):
        vmax = max(r["flat"].max(), r["pat"].max())
        row[0].imshow(r["flat"], cmap="gray", vmin=0, vmax=vmax); row[0].set_title("camera, SLM flat")
        row[1].imshow(r["pat"], cmap="gray", vmin=0, vmax=vmax); row[1].set_title(f"camera, SLM {name}")
        lim = max(1e-6, np.abs(r["diff"]).max())
        im = row[2].imshow(r["diff"], cmap="RdBu_r", vmin=-lim, vmax=lim)
        row[2].set_title(f"pattern - flat (DN), rms {r['rms_change']:.2f}"); fig.colorbar(im, ax=row[2], fraction=0.03)
        im = row[3].imshow(np.clip(r["t"], -20, 20), cmap="RdBu_r", vmin=-20, vmax=20)
        row[3].set_title(f"t-map: {100*r['sig']:.1f}% |t|>{SIG_T:g}, max|t| {r['max_t']:.1f}")
        fig.colorbar(im, ax=row[3], fraction=0.03)
        for a in row:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"What the camera sees: flat SLM vs strong SLM patterns ({LASER_MW:g} mW, {PAIRS} drift-cancelling pairs)")
    fig.tight_layout()
    fig.savefig(d / "slm_visual_check.png", dpi=90)
    fig.savefig(d / "slm_visual_check.pdf")
    plt.close(fig)
    print(f"saved: {d / 'slm_visual_check.png'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

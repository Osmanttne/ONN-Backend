"""How long does the SLM keep modulating the light after a reset?

Repeats a short drift-cancelling lock-in, roughly once a minute: flat <-> pi
grating against flat <-> flat, interleaved, so every round carries its own noise
floor. Prints one line per round and writes JSON + PDF at the end. Laser stays
on at LASER_MW for the whole run and is switched off on exit, however it exits.

    py -3.10 SLM_MONITOR.py            # 24 rounds, ~20 min
    py -3.10 SLM_MONITOR.py 40         # 40 rounds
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
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
LASER_MW = 12.0
WARMUP_S = 8.0
CYCLES = 8
PRE, POST, TAIL = 6, 26, 18
PREVIEW = (54, 96)
PERIOD_PX = 8
DMD_N = 16
SIG_T = 5.0


def post(path, payload, timeout=300):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **AUTH}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=AUTH), timeout=timeout) as r:
        return json.loads(r.read())


def diff(**kw):
    p = dict(device="slm", pre_frames=PRE, post_frames=POST, prime_frames=2,
             preview_grid=list(PREVIEW), feature_grid=[4, 4],
             laser_power_mw=LASER_MW, laser_before=True, laser_after=True, slm_repeats=7,
             slm_vmin=0.0, slm_vmax=2 * math.pi, slm_wrap=False)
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
    return float((np.abs(t) > SIG_T).mean()), float(np.abs(t).max())


def main() -> int:
    st = get("/status")
    W = st["slm"].get("shape", [1152, 1920])[1]
    x = np.arange(W)
    flat = np.zeros((1, W)).tolist()
    grating = np.where((x // (PERIOD_PX // 2)) % 2 == 1, math.pi, 0.0)[None, :].tolist()
    ZERO = np.zeros((DMD_N, DMD_N), int).tolist()
    ONE = np.ones((DMD_N, DMD_N), int).tolist()
    rows = []
    t_start = time.time()
    print(f"camera {st['camera'].get('fps')} fps | laser {LASER_MW} mW | {ROUNDS} rounds of "
          f"{CYCLES} interleaved cycles", flush=True)
    try:
        post("/laser", {"power_mw": LASER_MW, "emission": True})
        time.sleep(WARMUP_S)
        p = dict(device="dmd", pre_frames=PRE, post_frames=POST, prime_frames=2,
                 preview_grid=list(PREVIEW), feature_grid=[4, 4], laser_power_mw=LASER_MW,
                 laser_before=True, laser_after=True, dmd_before=ONE, dmd_after=ZERO)
        recs = post("/timing_burst", p)["records"]
        a = np.mean([r["mean"] for r in recs if r["phase"] == "pre"][-TAIL:])
        b = np.mean([r["mean"] for r in recs if r["phase"] == "post"][-TAIL:])
        BRIGHT = ZERO if b > a else ONE

        for k in range(ROUNDS):
            g_f, g_r, n_f, n_r = [], [], [], []
            for c in range(CYCLES):
                fwd = (c % 2 == 0)
                order = ("g", "n") if c % 4 < 2 else ("n", "g")
                for cond in order:
                    if cond == "g":
                        before, after = (flat, grating) if fwd else (grating, flat)
                        (g_f if fwd else g_r).append(diff(dmd_before=BRIGHT, slm_before=before, slm_after=after))
                    else:
                        (n_f if fwd else n_r).append(diff(dmd_before=BRIGHT, slm_before=flat, slm_after=flat))
            gs, gt = stats(g_f, g_r)
            ns, nt = stats(n_f, n_r)
            ratio = gs / max(ns, 1e-3)
            alive = ratio >= 3.0 and gt > 2 * nt
            s = get("/status")
            rows.append(dict(minute=(time.time() - t_start) / 60, clock=time.strftime("%H:%M:%S"),
                             grating_sig=gs, grating_max_t=gt, null_sig=ns, null_max_t=nt,
                             ratio=ratio, alive=alive, slm_temp_c=s["slm"].get("temperature_c")))
            print(f"  {time.strftime('%H:%M:%S')}  +{rows[-1]['minute']:5.1f} min | grating "
                  f"{100*gs:5.1f}%  max|t| {gt:6.1f} | null {100*ns:4.1f}%  max|t| {nt:5.1f} | "
                  f"{ratio:5.1f}x  {'ALIVE' if alive else '-----'} | slm {s['slm'].get('temperature_c', 0):.2f} C",
                  flush=True)
    finally:
        try:
            post("/slm", {"blank": True})
        finally:
            post("/laser", {"emission": False})
            print("laser off, SLM blank", flush=True)

    if rows:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = Path("outcomes") / f"slm_monitor_{stamp}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "slm_monitor.json").write_text(json.dumps(dict(laser_mw=LASER_MW, cycles=CYCLES, rounds=rows), indent=2))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m = [r["minute"] for r in rows]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(m, [100 * r["grating_sig"] for r in rows], "o-", color="#4C78A8", label="pi grating")
        ax.plot(m, [100 * r["null_sig"] for r in rows], "s--", color="0.55", label="flat vs flat")
        ax.set_xlabel("minutes since start")
        ax.set_ylabel(f"significant pixels (%), |t| > {SIG_T:g}")
        ax.legend()
        fig.suptitle(f"SLM effect over time after reset ({LASER_MW:g} mW, {CYCLES} cycles per round)")
        fig.tight_layout()
        fig.savefig(d / "slm_monitor.pdf")
        plt.close(fig)
        print(f"saved: {d / 'slm_monitor.pdf'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

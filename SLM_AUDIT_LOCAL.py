"""SLM control audit, run locally against the bench server with real camera data.

Same logic as SLM_CONTROL_AUDIT.ipynb but pointed at 127.0.0.1, so it needs no
tunnel and no A100. Camera frames come from /timing_burst (server-side pooled
previews), not a screen scrape, so this is the real measurement.

Four lock-ins through identical analysis:
  NULL     flat vs flat        pipeline noise floor
  DMD      full-field flip     a change known to be real -> proves the method works
  UNIFORM  flat vs uniform     a global phase CANNOT diffract -> artifact floor
  GRATING  flat vs grating     the actual question, at several phase depths

A grating moves light around, so the whole-image mean is blind to it. The metric
that matters is spatial: RMS of the mean difference image and per-pixel t.
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request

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
# Camera runs at 43 fps, SLM at 31 Hz, so consecutive frames sample the liquid
# crystal's cycle 0.72 turns apart. Averaging ~16 frames walks the whole cycle
# and cancels the flicker; averaging 3 leaves it aliased into every difference.
PRE, POST, TAIL = 6, 26, 18
PREVIEW = (54, 96)
PERIOD_PX = 8
GREYS = (64, 128, 192, 254)
DMD_N = 16
SIG_T = 5.0


def post(path, payload, timeout=180):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **AUTH}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL + path, headers=AUTH), timeout=timeout) as r:
        return json.loads(r.read())


def rad(g):
    return float(g) / 255.0 * 2 * math.pi


def row(width, depth):
    x = np.arange(width)
    return np.where((x // max(1, PERIOD_PX // 2)) % 2 == 1, depth, 0.0)[None, :].tolist()


def flat_row(width, val=0.0):
    return np.full((1, width), float(val)).tolist()


def burst(device, **kw):
    p = dict(device=device, pre_frames=PRE, post_frames=POST, prime_frames=2,
             preview_grid=list(PREVIEW), feature_grid=[4, 4],
             laser_power_mw=LASER_MW, laser_before=True, laser_after=True)
    p.update(kw)
    return post("/timing_burst", p)


def ab(device, **kw):
    r = burst(device, **kw)
    recs = r["records"]
    a = np.array([x["preview"] for x in recs if x["phase"] == "pre"], dtype=float)
    b = np.array([x["preview"] for x in recs if x["phase"] == "post"], dtype=float)
    return a[-TAIL:].mean(axis=0), b[-TAIL:].mean(axis=0)


def lockin(label, device, n=CYCLES, swap=None, **kw):
    """Drift-cancelling lock-in.

    timing_burst always captures "pre" before "post", so anything that drifts
    during a burst (laser settling, thermal) lands in every difference with the
    SAME sign and masquerades as signal - which is why flat-vs-flat stopped
    reading zero once the averaging window got longer.

    So half the cycles are run reversed. With d1 = B-A = S + drift and
    d2 = A-B = -S + drift, (d1 - d2)/2 recovers S and the drift cancels.
    """
    fwd, rev = [], []
    for i in range(n):
        if i % 2 == 0 or swap is None:
            x, y = ab(device, **kw)
            fwd.append(y - x)
        else:
            x, y = ab(device, **swap)
            rev.append(y - x)
    if rev:
        m = min(len(fwd), len(rev))
        D = (np.asarray(fwd[:m]) - np.asarray(rev[:m])) / 2.0
    else:
        D = np.asarray(fwd)
    n = len(D)
    mean_img = D.mean(axis=0)
    sem = D.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full_like(mean_img, np.inf)
    t_img = np.divide(mean_img, sem, out=np.zeros_like(mean_img), where=sem > 0)
    rms = float(np.sqrt((mean_img ** 2).mean()))
    out = dict(label=label, rms=rms,
               max_t=float(np.abs(t_img).max()),
               frac=float((np.abs(t_img) > SIG_T).mean()),
               peak=float(np.abs(mean_img).max()),
               mean=float(D.reshape(n, -1).mean()))
    print(f"  {label:24} RMS {rms:7.3f}  max|t| {out['max_t']:7.1f}  "
          f"sig {100*out['frac']:5.1f}%  peak {out['peak']:7.2f}  mean {out['mean']:+7.3f}", flush=True)
    return out


def main() -> int:
    st = get("/status")
    W = st["slm"].get("shape", [1152, 1920])[1]
    print(f"bench: slm={st['slm']['state']} hung={st['slm'].get('window',{}).get('is_hung')} "
          f"vcom={st['slm'].get('coverglass_v', float('nan')):.3f} | "
          f"camera={st['camera']['state']} | dmd={st['dmd']['state']}")

    post("/laser", {"power_mw": LASER_MW, "emission": True})
    print(f"laser on at {LASER_MW} mW; warming {WARMUP_S}s")
    time.sleep(WARMUP_S)

    ZERO = np.zeros((DMD_N, DMD_N), int).tolist()
    ONE = np.ones((DMD_N, DMD_N), int).tolist()
    a, b = ab("dmd", dmd_before=ONE, dmd_after=ZERO)
    bright_bit = 0 if b.mean() > a.mean() else 1
    BRIGHT = (np.zeros if bright_bit == 0 else np.ones)((DMD_N, DMD_N), int).tolist()
    DARK = (np.ones if bright_bit == 0 else np.zeros)((DMD_N, DMD_N), int).tolist()
    print(f"bright DMD bit = {bright_bit}  ({a.mean():.1f} -> {b.mean():.1f} DN)\n")

    res = {}
    res["null"] = lockin("NULL flat vs flat", "slm", dmd_before=BRIGHT,
                         slm_before=flat_row(W), slm_after=flat_row(W), slm_repeats=7,
                         swap=dict(dmd_before=BRIGHT, slm_before=flat_row(W),
                                   slm_after=flat_row(W), slm_repeats=7))
    res["dmd"] = lockin("DMD field flip", "dmd", dmd_before=DARK, dmd_after=BRIGHT,
                        swap=dict(dmd_before=BRIGHT, dmd_after=DARK))
    res["uniform"] = lockin("UNIFORM phase (grey128)", "slm", dmd_before=BRIGHT,
                            slm_before=flat_row(W), slm_after=flat_row(W, rad(128)), slm_repeats=7,
                            swap=dict(dmd_before=BRIGHT, slm_before=flat_row(W, rad(128)),
                                      slm_after=flat_row(W), slm_repeats=7))
    grats = []
    for g in GREYS:
        grats.append(lockin(f"GRATING grey {g}", "slm", dmd_before=BRIGHT,
                            slm_before=flat_row(W), slm_after=row(W, rad(g)), slm_repeats=7,
                            swap=dict(dmd_before=BRIGHT, slm_before=row(W, rad(g)),
                                      slm_after=flat_row(W), slm_repeats=7)))

    post("/slm", {"blank": True})
    post("/laser", {"emission": False})

    # RMS mixes signal with variance, so a noisy-but-meaningless difference can
    # outrank a small reproducible one - which is exactly what the uniform
    # control does. What separates diffraction from noise is REPRODUCIBILITY
    # (per-pixel t across cycles) and a DOSE-RESPONSE in phase depth, neither of
    # which drift can fake.
    floor_frac = max(res["null"]["frac"], res["uniform"]["frac"])
    floor_t = max(res["null"]["max_t"], res["uniform"]["max_t"])
    best = max(grats, key=lambda r: r["frac"])
    ratio = best["frac"] / floor_frac if floor_frac > 0 else float("inf")
    fracs = [g["frac"] for g in grats]
    # A binary phase grating diffracts most at pi (grey 128) and not at all at 2*pi
    # (grey 254 wraps to flat), so the 2*pi grating is a built-in negative control.
    # The earlier rule here demanded grey 254 > grey 64, which is backwards.
    by_grey = dict(zip(GREYS, fracs))
    dose = by_grey[128] > by_grey[254] and max(fracs) > 3 * floor_frac
    passed = (best["frac"] > 3 * floor_frac and best["max_t"] > 2 * floor_t and dose)

    print()
    print("=" * 78)
    print(f"  DMD control (known real) : RMS {res['dmd']['rms']:7.3f}  max|t| {res['dmd']['max_t']:7.1f}  sig {100*res['dmd']['frac']:.1f}%")
    print(f"  noise floor (flat/flat)  : RMS {res['null']['rms']:7.3f}  sig {100*res['null']['frac']:.1f}%")
    print(f"  artifact floor (uniform) : RMS {res['uniform']['rms']:7.3f}  sig {100*res['uniform']['frac']:.1f}%")
    print(f"  best grating             : RMS {best['rms']:7.3f}  max|t| {best['max_t']:7.1f}  sig {100*best['frac']:.1f}%   ({best['label']})")
    print(f"  significant-pixel ratio  : {ratio:.2f}x the higher control")
    print(f"  dose-response over depth : " + " -> ".join(f"{100*g['frac']:.1f}%" for g in grats)
          + ("   (pi beats 2*pi, as diffraction requires)" if dose else "   (pi does not beat 2*pi)"))
    print("-" * 78)
    print("  RESULT: THE SLM IS MODULATING THE LIGHT AT THIS CAMERA." if passed
          else "  RESULT: no grating-specific effect above the artifact floor.")
    print("=" * 78)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

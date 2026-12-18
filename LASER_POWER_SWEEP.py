"""Pick the laser power for PAT: where is the SLM's effect on the camera clearest?

For each power: the worst-case brightness (full-bright DMD, and during grating
bursts, since a grating can concentrate light into hot spots) and the same
drift-cancelling SLM lock-in the V1 gate uses. The best power is the one where
the gratings stand furthest above the controls with nothing saturated.

    py -3.10 LASER_POWER_SWEEP.py              # 4 8 12 18 25 mW
    py -3.10 LASER_POWER_SWEEP.py 6 12 20      # custom powers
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
POWERS = [float(v) for v in sys.argv[1:]] or [4.0, 8.0, 12.0, 18.0, 25.0]
WARMUP_S = 8.0
CYCLES = 8
PRE, POST, TAIL = 6, 26, 18
PREVIEW = (54, 96)
PERIOD_PX = 8
DMD_N = 16
SIG_T = 5.0
SATURATED = 250.0          # 8-bit camera; anything this high is clipping or about to


def post(path, payload, timeout=300):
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


class Sweep:
    def __init__(self, width):
        self.W = width
        self.peak = 0.0            # worst pixel seen at the current power

    def burst(self, device, power, **kw):
        p = dict(device=device, pre_frames=PRE, post_frames=POST, prime_frames=2,
                 preview_grid=list(PREVIEW), feature_grid=[4, 4],
                 laser_power_mw=power, laser_before=True, laser_after=True)
        p.update(kw)
        r = post("/timing_burst", p)
        self.peak = max(self.peak, max(x["max"] for x in r["records"]))
        return r

    def ab(self, device, power, **kw):
        recs = self.burst(device, power, **kw)["records"]
        a = np.array([x["preview"] for x in recs if x["phase"] == "pre"], dtype=float)
        b = np.array([x["preview"] for x in recs if x["phase"] == "post"], dtype=float)
        return a[-TAIL:].mean(axis=0), b[-TAIL:].mean(axis=0), recs

    def lockin(self, power, fwd, rev):
        """Drift-cancelling: half the cycles reversed, (d1 - d2) / 2 keeps only the signal."""
        f, rv = [], []
        for i in range(CYCLES):
            x, y, _ = self.ab("slm", power, **(fwd if i % 2 == 0 else rev))
            (f if i % 2 == 0 else rv).append(y - x)
        m = min(len(f), len(rv))
        D = (np.asarray(f[:m]) - np.asarray(rv[:m])) / 2.0
        mean_img = D.mean(axis=0)
        sem = D.std(axis=0, ddof=1) / math.sqrt(len(D))
        t = np.divide(mean_img, sem, out=np.zeros_like(mean_img), where=sem > 0)
        return dict(frac=float((np.abs(t) > SIG_T).mean()), max_t=float(np.abs(t).max()),
                    rms=float(np.sqrt((mean_img ** 2).mean())))


def main() -> int:
    st = get("/status")
    W = st["slm"].get("shape", [1152, 1920])[1]
    fps = st["camera"].get("fps")
    print(f"bench: camera {fps} fps, exposure {st['camera'].get('exposure_us', 0):.1f} us | "
          f"powers {POWERS} mW | {CYCLES} lock-in cycles each\n", flush=True)
    s = Sweep(W)
    ZERO = np.zeros((DMD_N, DMD_N), int).tolist()
    ONE = np.ones((DMD_N, DMD_N), int).tolist()
    out = []
    try:
        for P in POWERS:
            post("/laser", {"power_mw": P, "emission": True})
            time.sleep(WARMUP_S)
            s.peak = 0.0
            a, b, _ = s.ab("dmd", P, dmd_before=ONE, dmd_after=ZERO)
            bright_bit = 0 if b.mean() > a.mean() else 1
            BRIGHT = ZERO if bright_bit == 0 else ONE
            lit, dark = max(a.mean(), b.mean()), min(a.mean(), b.mean())
            peak_dmd = s.peak

            base = dict(dmd_before=BRIGHT, slm_repeats=7)
            s.peak = 0.0
            null = s.lockin(P, dict(slm_before=flat_row(W), slm_after=flat_row(W), **base),
                            dict(slm_before=flat_row(W), slm_after=flat_row(W), **base))
            uni = s.lockin(P, dict(slm_before=flat_row(W), slm_after=flat_row(W, rad(128)), **base),
                           dict(slm_before=flat_row(W, rad(128)), slm_after=flat_row(W), **base))
            g128 = s.lockin(P, dict(slm_before=flat_row(W), slm_after=row(W, rad(128)), **base),
                            dict(slm_before=row(W, rad(128)), slm_after=flat_row(W), **base))
            g192 = s.lockin(P, dict(slm_before=flat_row(W), slm_after=row(W, rad(192)), **base),
                            dict(slm_before=row(W, rad(192)), slm_after=flat_row(W), **base))
            peak_slm = s.peak

            floor = max(null["frac"], uni["frac"], 1e-6)
            best = max(g128, g192, key=lambda r: r["frac"])
            peak = max(peak_dmd, peak_slm)
            rec = dict(power_mw=P, lit_dn=float(lit), dark_dn=float(dark), contrast_dn=float(lit - dark),
                       peak_dn=float(peak), saturated=bool(peak >= SATURATED),
                       null=null, uniform=uni, grating128=g128, grating192=g192,
                       ratio=float(best["frac"] / floor),
                       t_margin=float(best["max_t"] / max(null["max_t"], uni["max_t"], 1e-6)))
            out.append(rec)
            sat = " SAT" if rec["saturated"] else "    "
            print(f"  {P:5.1f} mW | lit {lit:6.1f} dark {dark:5.1f} peak {peak:5.0f}{sat}"
                  f" | ctrl sig {100*null['frac']:4.1f}/{100*uni['frac']:4.1f}%"
                  f" | grating sig {100*g128['frac']:4.1f}/{100*g192['frac']:4.1f}%"
                  f"  max|t| {g128['max_t']:5.1f}/{g192['max_t']:5.1f}"
                  f" | {rec['ratio']:5.1f}x floor, t {rec['t_margin']:4.2f}x", flush=True)
    finally:
        try:
            post("/slm", {"blank": True})
        finally:
            post("/laser", {"emission": False})

    # Best = gratings furthest above the control floor, with the max|t| margin as a
    # tie-break (capped so one outlier pixel cannot dominate), among unsaturated powers.
    ok = [r for r in out if not r["saturated"]]
    pick = max(ok, key=lambda r: r["ratio"] * min(r["t_margin"], 3.0)) if ok else None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = Path("outcomes") / f"laser_power_sweep_{stamp}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "laser_power_sweep.json").write_text(json.dumps(dict(
        powers=POWERS, cycles=CYCLES, camera_fps=fps, results=out,
        recommended_mw=pick["power_mw"] if pick else None), indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = [r["power_mw"] for r in out]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(P, [100 * r["grating128"]["frac"] for r in out], "o-", label="grating grey 128")
    ax[0].plot(P, [100 * r["grating192"]["frac"] for r in out], "o-", label="grating grey 192")
    ax[0].plot(P, [100 * r["null"]["frac"] for r in out], "s--", color="0.5", label="flat vs flat")
    ax[0].plot(P, [100 * r["uniform"]["frac"] for r in out], "s:", color="0.5", label="uniform phase")
    ax[0].set_ylabel(f"significant pixels (%), |t| > {SIG_T:g}")
    ax[1].plot(P, [r["ratio"] for r in out], "o-", color="#4C78A8", label="best grating / floor")
    ax[1].axhline(3.0, color="#E45756", ls="--", lw=1, label="gate threshold 3x")
    ax[1].set_ylabel("best grating / control floor")
    ax[2].plot(P, [r["peak_dn"] for r in out], "o-", color="#E45756", label="peak pixel")
    ax[2].plot(P, [r["lit_dn"] for r in out], "o-", color="#4C78A8", label="mean lit")
    ax[2].plot(P, [r["dark_dn"] for r in out], "o-", color="0.5", label="mean dark")
    ax[2].axhline(255, color="k", lw=1, ls=":", label="8-bit ceiling")
    ax[2].set_ylabel("camera DN")
    for a in ax:
        a.set_xlabel("laser power (mW)")
        a.legend(fontsize=8)
        if pick:
            a.axvline(pick["power_mw"], color="#54A24B", lw=6, alpha=0.18)
    fig.suptitle(f"Laser power sweep: SLM visibility vs power (camera {fps:g} fps, {CYCLES} lock-in cycles)"
                 + (f" - best {pick['power_mw']:g} mW" if pick else " - every power saturated"))
    fig.tight_layout()
    fig.savefig(d / "laser_power_sweep.pdf")
    plt.close(fig)

    print()
    print("=" * 78)
    print(f"  recommended: {pick['power_mw']:g} mW" if pick else "  no unsaturated power")
    print(f"  saved: {d / 'laser_power_sweep.pdf'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())

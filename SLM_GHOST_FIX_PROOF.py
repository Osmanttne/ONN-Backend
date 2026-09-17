"""Proof that the SLM is actually driven by the A100-facing driver.

Run with the bench server STOPPED (only one process may own the SDK window):

    py -3.10 SLM_GHOST_FIX_PROOF.py

What it tests
-------------
The failure this fixes is time-dependent, which is why it hid for so long:
Create_SDK() opens a Win32/SFML window on the SLM monitor, and on an HDMI SLM
that window's pixels ARE the drive signal. If the owning thread stops pumping
its message queue, Windows declares the window hung after ~5 s and DWM covers it
with a frozen "Ghost". Writes in the first few seconds land; every write after
that is silently discarded while the SDK still reports success.

So this script writes a pattern immediately, then waits well past the hang
threshold and writes a different one — and after each write it reads the SLM
monitor back off the desktop and compares it to the bytes that were sent. That
readback is the only end-to-end proof available: this DLL build returns 0 from
Write_image() whether it worked or not.

No laser and no camera are involved, so it is safe to run on a dark bench.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from hardware.base import load_profile
from hardware.slm import SlmMeadowlark

HOLD_S = 20.0          # comfortably past the ~5 s Windows hang threshold
PROFILE = "config/onn_nico.yaml"


def banner(text: str) -> None:
    print()
    print("=" * 72)
    print(text)
    print("=" * 72)


def patterns(h: int, w: int) -> dict[str, np.ndarray]:
    x = np.arange(w)
    y = np.arange(h)
    stripes = np.tile(np.where((x // 8) % 2 == 0, 0, 128).astype(np.uint8), (h, 1))
    checks = (((y[:, None] // 96) + (x[None, :] // 96)) % 2 * 200).astype(np.uint8)
    ramp = np.tile((x * 255 // max(1, w - 1)).astype(np.uint8), (h, 1))
    return {"stripes_0_128": stripes, "checker_0_200": checks, "h_ramp_0_255": ramp}


def report(label: str, slm: SlmMeadowlark) -> bool:
    v = slm.verify_last_write()
    if not v.get("checked"):
        print(f"  [{label}] VERIFY UNAVAILABLE: {v.get('reason')}")
        return False
    ok = v["on_panel"]
    print(f"  [{label}] on_panel={ok}  match={v['match_fraction']:.6f}  "
          f"max_diff={v['max_abs_diff']}  panel_mean={v['readback_mean']:.2f} "
          f"vs written_mean={v['written_mean']:.2f}")
    if not ok:
        print(f"           {v.get('hint', '')}")
    return bool(ok)


def main() -> int:
    profile = load_profile(PROFILE)
    slm = SlmMeadowlark(
        lut_file=profile["slm"]["lut_file"],
        wfc_file=profile["slm"]["wfc_file"],
        resolution=profile["slm"]["resolution"],
        coverglass_threshold_v=profile["slm"]["coverglass"]["threshold_v"],
    )

    banner("CONNECT")
    slm.connect()
    cr = slm._connect_report
    for k in ("dll_path", "dpi_awareness", "width", "height", "depth",
              "slm_found", "com_found", "hwnd", "window_rect",
              "sdk_thread_id", "pinned_topmost", "load_lut_status"):
        if k in cr:
            print(f"  {k:16} = {cr[k]}")

    H, W = slm.resolution[1], slm.resolution[0]
    pats = patterns(H, W)
    results: list[tuple[str, bool]] = []

    banner("WRITE 1 — immediately after connect (this always worked before)")
    name, img = "stripes_0_128", pats["stripes_0_128"]
    print(f"  writing {name}")
    print(f"  native status = {slm.write(img, apply_wfc=False, settle=True)['native_status']}")
    time.sleep(0.4)
    results.append((f"write1 {name}", report("write1", slm)))

    banner(f"HOLD {HOLD_S:.0f}s — past the Windows hang threshold")
    print("  This is where the old driver lost the SLM: the window went")
    print("  unresponsive and DWM froze the monitor behind a Ghost.")
    t0 = time.time()
    while time.time() - t0 < HOLD_S:
        time.sleep(1.0)
        health = slm.window_health()
        print(f"  t={time.time()-t0:5.1f}s  is_hung={health.get('is_hung')}  "
              f"pumps={health.get('pump_count')}", end="\r")
    print()
    health = slm.window_health()
    print(f"  final: is_hung={health.get('is_hung')}  pump_count={health.get('pump_count')}  "
          f"dispatched={health.get('dispatch_count')}")
    if health.get("is_hung"):
        print("  *** WINDOW IS HUNG — the message pump is not working ***")

    banner("WRITE 2 — after the hold (this is the one that used to vanish)")
    name, img = "checker_0_200", pats["checker_0_200"]
    print(f"  writing {name}")
    print(f"  native status = {slm.write(img, apply_wfc=False, settle=True)['native_status']}")
    time.sleep(0.4)
    results.append((f"write2 {name}", report("write2", slm)))

    banner("WRITE 3 — a third, different pattern to rule out a lucky match")
    name, img = "h_ramp_0_255", pats["h_ramp_0_255"]
    print(f"  writing {name}")
    print(f"  native status = {slm.write(img, apply_wfc=False, settle=True)['native_status']}")
    time.sleep(0.4)
    results.append((f"write3 {name}", report("write3", slm)))

    banner("BLANK + DISCONNECT")
    slm.blank()
    time.sleep(0.3)
    results.append(("blank", report("blank", slm)))
    slm.disconnect()
    print("  SDK disconnected.")

    banner("RESULT")
    for label, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    passed = all(ok for _, ok in results)
    print()
    print("  ALL PASS — the SLM follows every write, including after the hold."
          if passed else
          "  FAILURES ABOVE — patterns are not reaching the panel.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

"""Is the SLM being fed a channel it actually reads?

The Blink SDK writes the pattern into the RED channel only and leaves green and
blue at zero. Meadowlark's own header says the SLM uses red "but it is
recommended to replicate the grayscale data across all three channels". Nothing
on this bench replicates, and that is invisible from software: the panel looks
correct, the controller reports healthy, and the liquid crystal may still be
seeing pure black.

Two ways that bites:
  1. If the controller's channel is not really red, red-only = black forever,
     and there is no Get_channel() to catch it.
  2. Red-only is the worst case for any chroma processing in the display chain;
     a true greyscale (R=G=B) frame rides in luma and survives.

This writes the SAME grating both ways and reads the panel back per channel, so
the difference is visible without a camera. Then it alternates the two on a slow
cycle so the optical difference - if any - can be watched on the camera.

Run with the Blink GUI CLOSED (one process owns the SLM display at a time):

    py -3.10 SLM_CHANNEL_TEST.py            # framebuffer check only
    py -3.10 SLM_CHANNEL_TEST.py --watch    # + slow A/B for camera watching

No laser, DMD or camera is touched.
"""
from __future__ import annotations

import ctypes
import sys
import time

import numpy as np

from hardware.base import load_profile
from hardware.slm import SlmMeadowlark

PERIOD_PX = 8
HOLD_S = 6.0
CYCLES = 3


def panel_rgb(slm):
    """Read the SLM monitor back as an (H, W, 3) array, straight off the desktop."""
    from PIL import ImageGrab
    rect = slm._thread.submit(lambda: slm._thread.window_rect(slm._hwnd))
    u32 = ctypes.windll.user32
    vx, vy = int(u32.GetSystemMetrics(76)), int(u32.GetSystemMetrics(77))
    bbox = (rect[0] - vx, rect[1] - vy, rect[2] - vx, rect[3] - vy)
    return np.asarray(ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB"), dtype=np.uint8)


def describe(tag, arr):
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    print(f"  {tag:22} R {r.min():3}-{r.max():3} (levels {len(np.unique(r)):3})   "
          f"G {g.min():3}-{g.max():3} (levels {len(np.unique(g)):3})   "
          f"B {b.min():3}-{b.max():3} (levels {len(np.unique(b)):3})")
    return len(np.unique(g)) > 1 and len(np.unique(b)) > 1


def main() -> int:
    watch = "--watch" in sys.argv
    profile = load_profile("config/onn_nico.yaml")
    slm = SlmMeadowlark(lut_file=profile["slm"]["lut_file"],
                        wfc_file=profile["slm"]["wfc_file"],
                        resolution=profile["slm"]["resolution"],
                        coverglass_threshold_v=profile["slm"]["coverglass"]["threshold_v"])
    slm.connect()
    H, W = slm.resolution[1], slm.resolution[0]
    x = np.arange(W)
    grating = np.tile(np.where((x // (PERIOD_PX // 2)) % 2 == 1, 128, 0).astype(np.uint8), (H, 1))
    flat = np.zeros((H, W), dtype=np.uint8)

    try:
        print("=" * 72)
        print("FRAMEBUFFER CHECK - what actually lands on the panel, per channel")
        print("=" * 72)

        slm.write(grating, apply_wfc=False, settle=True)
        time.sleep(0.4)
        rep_gray = describe("red-only (write)", panel_rgb(slm))

        slm.write_rgb_replicated(grating, apply_wfc=False, settle=True)
        time.sleep(0.4)
        rep_rgb = describe("replicated (RGBA)", panel_rgb(slm))

        print()
        if rep_rgb and not rep_gray:
            print("  RESULT: replication works - the grating now exists in G and B too.")
            print("          If the SLM responds to this but not to red-only, the")
            print("          controller is NOT reading the red channel.")
        elif rep_rgb and rep_gray:
            print("  RESULT: both paths already populate all three channels.")
        else:
            print("  RESULT: the replicated path did NOT reach G/B. The SDK is collapsing")
            print("          it back to red, so channel choice cannot be tested this way.")

        if watch:
            print()
            print("=" * 72)
            print("SLOW A/B - WATCH THE CAMERA (SpinView)")
            print("=" * 72)
            print(f"  {HOLD_S:.0f}s per state, {CYCLES} cycles. Note when the image changes.")
            for c in range(CYCLES):
                for tag, fn, img in (("flat", slm.write, flat),
                                     ("GRATING red-only", slm.write, grating),
                                     ("flat", slm.write, flat),
                                     ("GRATING replicated", slm.write_rgb_replicated, grating)):
                    fn(img, apply_wfc=False, settle=True)
                    print(f"  [cycle {c+1}/{CYCLES}] {tag:20} -> holding {HOLD_S:.0f}s", flush=True)
                    time.sleep(HOLD_S)
            print()
            print("  If the camera moved ONLY during 'replicated', the channel is wrong.")
            print("  If it never moved, the SLM is not acting on this beam at all.")

    finally:
        try:
            slm.blank()
        finally:
            slm.disconnect()
            print("\nSDK disconnected; panel blanked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

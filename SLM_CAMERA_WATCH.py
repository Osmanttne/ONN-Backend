"""Drive the SLM and measure the camera by reading SpinView's live view.

The camera is owned by SpinView, so this does not touch it through the SDK -
it screen-captures SpinView's live image region instead. That is enough to
answer "does the light change when the SLM changes", which is the only question
left, and it leaves the laser/DMD/camera GUIs exactly as they are.

Structure is the same as the audit that matters:
  NULL     flat vs flat      -> the noise floor of this whole capture path
  RED      flat vs grating   -> pattern in the red channel only (how the SDK writes)
  RGB      flat vs grating   -> same grating replicated into R, G and B

Comparing RED against RGB tests whether the controller is reading the channel
we are actually writing. Comparing both against NULL tests whether the SLM does
anything at all.

Run with the Blink GUI CLOSED. SpinView must be streaming and visible.

    py -3.10 SLM_CAMERA_WATCH.py
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
from PIL import ImageGrab

from hardware.base import load_profile
from hardware.slm import SlmMeadowlark

# SpinView live-image region in SCREEN coordinates (inside the image, clear of chrome)
ROI = (1253, 220, 1813, 620)

CYCLES = 14          # A/B repeats per test
SETTLE_S = 0.8       # after an SLM write, before capturing
FRAMES = 3           # screen grabs averaged per state
PERIOD_PX = 8


def grab_roi() -> np.ndarray:
    img = ImageGrab.grab(bbox=ROI, all_screens=True).convert("L")
    return np.asarray(img, dtype=np.float64)


def capture_state() -> np.ndarray:
    frames = []
    for _ in range(FRAMES):
        frames.append(grab_roi())
        time.sleep(0.12)
    return np.mean(frames, axis=0)


def ab_test(label, slm, img_a, img_b, write_a, write_b):
    diffs = []
    for _ in range(CYCLES):
        write_a(img_a, apply_wfc=False, settle=True)
        time.sleep(SETTLE_S)
        a = capture_state()
        write_b(img_b, apply_wfc=False, settle=True)
        time.sleep(SETTLE_S)
        b = capture_state()
        diffs.append(b - a)
    D = np.asarray(diffs)
    n = len(D)
    mean_img = D.mean(axis=0)
    sem_img = D.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full_like(mean_img, np.inf)
    t_img = np.divide(mean_img, sem_img, out=np.zeros_like(mean_img), where=sem_img > 0)

    # A grating MOVES light: it leaves one place and arrives at another, so the
    # whole-image mean cancels and is blind to diffraction. Spatial structure in
    # the difference image is the signal, so measure RMS and per-pixel t instead.
    rms = float(np.sqrt((mean_img ** 2).mean()))
    scal = D.reshape(n, -1).mean(axis=1)
    print(f"  {label:26} RMS {rms:8.4f}  max|t|px {np.abs(t_img).max():7.2f}  "
          f"sig {100*(np.abs(t_img) > 5).mean():5.1f}%  peak {np.abs(mean_img).max():7.3f}  "
          f"mean {scal.mean():+7.3f}", flush=True)
    return dict(label=label, rms=rms, t=float(np.abs(t_img).max()),
                frac=float((np.abs(t_img) > 5).mean()),
                peak=float(np.abs(mean_img).max()), mean=float(scal.mean()))


def main() -> int:
    base = grab_roi()
    print(f"SpinView ROI {ROI}  ->  {base.shape[1]}x{base.shape[0]} px, "
          f"mean {base.mean():.2f} DN, std {base.std():.2f}")
    if base.std() < 0.5:
        print("  WARNING: the ROI looks flat/blank. Is SpinView streaming and unobscured?")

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

    results = []
    try:
        print(f"\n{CYCLES} A/B cycles each, {SETTLE_S}s settle, {FRAMES} frames averaged per state\n")
        results.append(ab_test("NULL  flat vs flat", slm, flat, flat, slm.write, slm.write))
        results.append(ab_test("RED   flat vs grating", slm, flat, grating, slm.write, slm.write))
        results.append(ab_test("RGB   flat vs grating", slm, flat, grating,
                               slm.write, slm.write_rgb_replicated))

        null, red, rgb = results
        print()
        print("=" * 72)
        best = max((red, rgb), key=lambda r: r["rms"])
        ratio = best["rms"] / null["rms"] if null["rms"] > 0 else float("inf")
        print(f"  grating RMS is {ratio:.1f}x the flat-vs-flat noise floor"
              f"   ({best['rms']:.3f} vs {null['rms']:.3f} DN)")
        if ratio > 3 and best["t"] > 5:
            print()
            print("  THE SLM IS CHANGING THE LIGHT AT THIS CAMERA.")
            print(f"  Strongest: {best['label']}  max|t| {best['t']:.1f} on "
                  f"{100*best['frac']:.1f}% of pixels.")
        else:
            print()
            print("  No spatial change beyond the noise floor.")
        print("=" * 72)
    finally:
        try:
            slm.blank()
        finally:
            slm.disconnect()
            print("panel blanked, SDK released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

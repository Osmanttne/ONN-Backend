"""Where does the SLM put the light? Measures beam steering on the camera.

Blazed ramps of opposite sign should push the beam in OPPOSITE directions. That
sign flip is the signature that cannot be faked by drift, warm-up or noise, so
it is the real proof the SLM is steering rather than the image wandering.
"""
import math, time
import numpy as np
from PIL import ImageGrab
from hardware.base import load_profile
from hardware.slm import SlmMeadowlark

ROI = (1253, 220, 1813, 620)
CYCLES, SETTLE_S, FRAMES, PERIOD = 10, 0.9, 3, 4


def grab():
    return np.asarray(ImageGrab.grab(bbox=ROI, all_screens=True).convert("L"), dtype=np.float64)


def state():
    f = [grab() for _ in range(FRAMES) if not time.sleep(0.12)]
    return np.mean([grab() for _ in range(FRAMES)], axis=0)


def centroid(img):
    w = np.clip(img - np.percentile(img, 60), 0, None)
    tot = w.sum()
    if tot <= 0:
        return float("nan"), float("nan")
    ys, xs = np.mgrid[0:w.shape[0], 0:w.shape[1]]
    return float((xs * w).sum() / tot), float((ys * w).sum() / tot)


profile = load_profile("config/onn_nico.yaml")
slm = SlmMeadowlark(lut_file=profile["slm"]["lut_file"], wfc_file=profile["slm"]["wfc_file"],
                    resolution=profile["slm"]["resolution"],
                    coverglass_threshold_v=profile["slm"]["coverglass"]["threshold_v"])
slm.connect()
H, W = slm.resolution[1], slm.resolution[0]
x = np.arange(W)
flat = np.zeros((H, W), np.uint8)
blz_p = np.tile((((x % PERIOD) / PERIOD) * 255).astype(np.uint8), (H, 1))
blz_m = np.tile(((((-x) % PERIOD) / PERIOD) * 255).astype(np.uint8), (H, 1))

try:
    res = {}
    for name, img in (("flat", flat), ("blazed +", blz_p), ("blazed -", blz_m)):
        dx, dy, frames = [], [], []
        for _ in range(CYCLES):
            slm.write(flat, apply_wfc=False, settle=True); time.sleep(SETTLE_S)
            a = state()
            slm.write(img, apply_wfc=False, settle=True); time.sleep(SETTLE_S)
            b = state()
            cx0, cy0 = centroid(a); cx1, cy1 = centroid(b)
            dx.append(cx1 - cx0); dy.append(cy1 - cy0); frames.append(b - a)
        dx, dy = np.array(dx), np.array(dy)
        D = np.array(frames).mean(axis=0)
        sx = dx.std(ddof=1) / math.sqrt(len(dx))
        res[name] = (dx.mean(), sx, dy.mean(), float(np.abs(D).max()))
        print(f"  {name:10} centroid dx {dx.mean():+7.3f} +/- {sx:.3f} px   "
              f"dy {dy.mean():+7.3f} px   peak |change| {np.abs(D).max():7.2f} DN", flush=True)

    print()
    p, m = res["blazed +"][0], res["blazed -"][0]
    ep, em = res["blazed +"][1], res["blazed -"][1]
    print("=" * 70)
    if np.sign(p) != np.sign(m) and abs(p) > 2 * ep and abs(m) > 2 * em:
        print(f"  BEAM STEERS, AND THE SIGN FLIPS:  + -> {p:+.2f} px, - -> {m:+.2f} px")
        print("  That is real diffraction. The SLM is steering the beam.")
    elif abs(p) > 2 * ep or abs(m) > 2 * em:
        print(f"  Movement seen ({p:+.2f} / {m:+.2f} px) but the sign does not cleanly flip.")
    else:
        print("  No significant centroid movement in either direction.")
    print("=" * 70)
finally:
    try: slm.blank()
    finally:
        slm.disconnect(); print("panel blanked, SDK released.")

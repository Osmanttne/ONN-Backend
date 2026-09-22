"""Slowly toggle the SLM between flat and a strong grating, for watching by eye.

For use at the bench with a card in the beam. Alternates every few seconds and
prints what it is showing, so you can correlate what you see with what is on the
panel. Touches nothing but the SLM - the laser stays under your control.

    py -3.10 SLM_BENCH_TOGGLE.py            # ~15 min, 5 s per state
    py -3.10 SLM_BENCH_TOGGLE.py 8 40       # 8 s per state, 40 states

A 4-pixel blazed ramp deflects 660 nm by about 18 mrad, which is ~1.8 cm of beam
movement per metre of travel - obvious on a card. The binary state splits the
beam into two orders instead of moving it.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from hardware.base import load_profile
from hardware.slm import SlmMeadowlark

HOLD_S = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
N_STATES = int(sys.argv[2]) if len(sys.argv) > 2 else 180
PERIOD_PX = 4


def main() -> int:
    profile = load_profile("config/onn_nico.yaml")
    slm = SlmMeadowlark(lut_file=profile["slm"]["lut_file"],
                        wfc_file=profile["slm"]["wfc_file"],
                        resolution=profile["slm"]["resolution"],
                        coverglass_threshold_v=profile["slm"]["coverglass"]["threshold_v"])
    slm.connect()
    H, W = slm.resolution[1], slm.resolution[0]
    x = np.arange(W)

    flat = np.zeros((H, W), dtype=np.uint8)
    # Blazed sawtooth over the full 0..255 range: steers the beam into one order.
    blazed = np.tile((((x % PERIOD_PX) / PERIOD_PX) * 255).astype(np.uint8), (H, 1))
    # Binary 0/pi: splits the beam into +/-1 orders instead of steering it.
    binary = np.tile(np.where((x // (PERIOD_PX // 2)) % 2 == 1, 128, 0).astype(np.uint8), (H, 1))

    states = (("FLAT      (reference - beam undeflected)", flat),
              ("BLAZED    (beam should SHIFT to one side)", blazed),
              ("FLAT      (reference - beam undeflected)", flat),
              ("BINARY    (beam should SPLIT into two spots)", binary))

    print("=" * 70)
    print("SLM BENCH TOGGLE - watch the beam on a card")
    print(f"{HOLD_S:.0f}s per state. Ctrl+C to stop. Panel blanks on exit.")
    print("=" * 70, flush=True)
    try:
        for i in range(N_STATES):
            label, img = states[i % len(states)]
            slm.write(img, apply_wfc=False, settle=True)
            print(f"  [{time.strftime('%H:%M:%S')}]  {label}", flush=True)
            time.sleep(HOLD_S)
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        try:
            slm.blank()
        finally:
            slm.disconnect()
            print("panel blanked, SDK released.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

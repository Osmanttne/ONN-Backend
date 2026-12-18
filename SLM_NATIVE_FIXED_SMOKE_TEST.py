"""Local smoke test for the repaired native Meadowlark driver.

Run from the ONN-Backend folder with Blink and onn_server.py CLOSED.
The script never touches the DMD, camera, or laser.
"""
from pathlib import Path
import json
import time

import numpy as np
import yaml

from hardware.slm import SlmMeadowlark

PROFILE = Path("config/onn_nico.yaml")
CHECKER_CELL = 64

cfg = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
scfg = cfg["slm"]
W, H = map(int, scfg["resolution"])

yy, xx = np.indices((H, W))
checker = ((((xx // CHECKER_CELL) + (yy // CHECKER_CELL)) & 1) * 255).astype(np.uint8)
inverse = np.ascontiguousarray(255 - checker)
flat0 = np.zeros((H, W), dtype=np.uint8)
flat255 = np.full((H, W), 255, dtype=np.uint8)

slm = SlmMeadowlark(
    lut_file=scfg["lut_file"],
    wfc_file=scfg["wfc_file"],
    resolution=scfg["resolution"],
    bit_depth=int(scfg.get("bit_depth", 8)),
    coverglass_threshold_v=float(scfg.get("coverglass", {}).get("threshold_v", 6.171)),
    temp_warn_c=float(scfg.get("temp_warn_c", 40.0)),
    channel=0,
)

print("=" * 110)
print("NATIVE MEADOWLARK HDMI DRIVER SMOKE TEST")
print("=" * 110)
print("Close Blink and stop onn_server.py before continuing.")
print("This test checks BOTH the documented 8-bit grayscale path and the replicated RGB path.")
input("Press Enter when Blink/server are CLOSED: ")

try:
    slm.connect()
    print("\nCONNECT STATUS")
    print(json.dumps(slm.status(), indent=2, default=str))

    sequence = [
        ("GRAY8 flat 0", lambda: slm.write(flat0, settle=True)),
        ("GRAY8 flat 255", lambda: slm.write(flat255, settle=True)),
        ("GRAY8 checker 0/255", lambda: slm.write(checker, settle=True)),
        ("GRAY8 inverse checker", lambda: slm.write(inverse, settle=True)),
        ("RGB replicated checker 0/255", lambda: slm.write_rgb_replicated(checker, settle=True)),
        ("RGB replicated inverse", lambda: slm.write_rgb_replicated(inverse, settle=True)),
    ]

    for i, (label, writer) in enumerate(sequence, 1):
        print("\n" + "-" * 110)
        print(f"STEP {i}/{len(sequence)}: {label}")
        report = writer()
        print(json.dumps(report, indent=2))
        print("PHYSICAL CHECK: the SLM should now visibly be in this state and REMAIN there.")
        input("Inspect the SLM/camera, then press Enter for the next state: ")

    print("\nFINAL STATUS")
    print(json.dumps(slm.status(), indent=2, default=str))

finally:
    try:
        slm.blank()
        time.sleep(0.2)
    except Exception as exc:
        print("Blank warning:", repr(exc))
    try:
        slm.disconnect()
    except Exception as exc:
        print("Disconnect warning:", repr(exc))

print("\nTest finished. The SLM was blanked and SDK deleted.")
print("Interpretation:")
print("  * native_status=1 + visible gray/checker changes -> Python SLM control is fixed.")
print("  * native_status=0 -> the SDK itself rejected the write; report the exact step/status.")
print("  * native_status=1 but NO visible change in BOTH gray and RGB routes -> Windows HDMI/display ownership/target is still wrong.")
print("  * RGB works while gray8 fails visually -> use replicated RGB writes or investigate the SDK's 8-bit display path.")

from __future__ import annotations

from pathlib import Path
import hashlib
import time

import numpy as np
from PIL import Image

from hardware.base import load_profile
from hardware.slm import SlmMeadowlark


# =============================================================================
# CONFIGURATION
# =============================================================================
PROFILE_PATH = Path("config/onn_nico.yaml")

SLM_WIDTH = 1920
SLM_HEIGHT = 1152

CHECKER_CELL_PX = 64
VALUE_ONE = 0
VALUE_TWO = 255

BMP_PATH = Path(
    f"slm_reference_checker_{SLM_WIDTH}x{SLM_HEIGHT}"
    f"_cell{CHECKER_CELL_PX}_{VALUE_ONE}_{VALUE_TWO}.bmp"
)

EXPECTED_LUT_FILENAME = (
    "slm5602_estimated_660nm_from_slm5838_635nm_HDMI.LUT"
)


# =============================================================================
# BUILD THE EXACT NATIVE 8-BIT CHECKERBOARD
# =============================================================================
yy, xx = np.indices((SLM_HEIGHT, SLM_WIDTH))

checker = np.where(
    ((xx // CHECKER_CELL_PX) + (yy // CHECKER_CELL_PX)) % 2 == 0,
    VALUE_ONE,
    VALUE_TWO,
).astype(np.uint8)

checker = np.ascontiguousarray(checker)

assert checker.shape == (SLM_HEIGHT, SLM_WIDTH)
assert checker.dtype == np.uint8
assert checker.flags["C_CONTIGUOUS"]
assert set(np.unique(checker).tolist()) == {VALUE_ONE, VALUE_TWO}

Image.fromarray(checker, mode="L").save(BMP_PATH)

saved = np.asarray(Image.open(BMP_PATH).convert("L"), dtype=np.uint8)

assert saved.shape == checker.shape
assert np.array_equal(saved, checker)

sha256 = hashlib.sha256(BMP_PATH.read_bytes()).hexdigest()

print("=" * 100)
print("EXACT SLM CHECKERBOARD CREATED")
print("=" * 100)
print("BMP:", BMP_PATH.resolve())
print("shape:", checker.shape)
print("dtype:", checker.dtype)
print("unique values:", np.unique(checker))
print("C-contiguous:", checker.flags["C_CONTIGUOUS"])
print("SHA-256:", sha256)


# =============================================================================
# FIRST VERIFY THIS EXACT FILE THROUGH BLINK
# =============================================================================
print("\n" + "=" * 100)
print("STEP 1 — TEST THIS EXACT BMP IN BLINK")
print("=" * 100)
print(
    """
1. Leave the Coherent laser GUI at the safe operating power.
2. Leave the DMD GUI displaying full white.
3. Open Meadowlark Blink.
4. Keep the existing LUT and WFC unchanged.
5. Load the exact BMP printed above.
6. Display/start that image.
7. Verify that the camera shows the strong checkerboard response.
8. Record a screenshot.
9. Completely close Blink.
10. Stop onn_server.py with Ctrl+C.
11. Return here and press Enter.

Do not merely press Stop inside Blink. Close the application completely.
The SLM must have only one controlling process during the Python test.
"""
)

input("Press Enter only after the BMP worked in Blink and Blink/server are closed: ")


# =============================================================================
# LOAD THE SAME LUT/WFC THROUGH YOUR EXISTING PYTHON DRIVER
# =============================================================================
profile = load_profile(PROFILE_PATH)

slm_cfg = profile["slm"]

configured_resolution = tuple(int(v) for v in slm_cfg["resolution"])
expected_resolution = (SLM_WIDTH, SLM_HEIGHT)

print("\n" + "=" * 100)
print("PYTHON DRIVER CONFIGURATION")
print("=" * 100)
print("configured resolution:", configured_resolution)
print("expected resolution:", expected_resolution)
print("configured LUT:", slm_cfg["lut_file"])
print("configured WFC:", slm_cfg["wfc_file"])

if configured_resolution != expected_resolution:
    raise RuntimeError(
        f"YAML resolution is {configured_resolution}, expected {expected_resolution}."
    )

configured_lut_name = Path(slm_cfg["lut_file"]).name

if configured_lut_name.lower() != EXPECTED_LUT_FILENAME.lower():
    raise RuntimeError(
        "The YAML LUT does not match the LUT used in Blink.\n"
        f"YAML:     {configured_lut_name}\n"
        f"Expected: {EXPECTED_LUT_FILENAME}\n"
        "Correct config/onn_nico.yaml before continuing."
    )


slm = SlmMeadowlark(
    lut_file=slm_cfg["lut_file"],
    wfc_file=slm_cfg["wfc_file"],
    resolution=slm_cfg["resolution"],
    coverglass_threshold_v=slm_cfg["coverglass"]["threshold_v"],
)

flat = np.zeros((SLM_HEIGHT, SLM_WIDTH), dtype=np.uint8)
inverse = np.ascontiguousarray(255 - checker, dtype=np.uint8)


try:
    print("\nConnecting directly to the SLM driver...")
    slm.connect()

    try:
        print("SLM status:", slm.status())
    except Exception as error:
        print("SLM status unavailable:", repr(error))

    print("\nWriting native flat uint8 frame...")
    flat_return = slm.write(flat)
    print("slm.write(flat) returned:", repr(flat_return))

    input(
        "\nInspect the physical SLM/camera with FLAT displayed. "
        "Press Enter to write the checkerboard: "
    )

    print("\nWriting native 0/255 checkerboard...")
    checker_return = slm.write(checker)
    print("slm.write(checker) returned:", repr(checker_return))
    print("checker shape:", checker.shape)
    print("checker dtype:", checker.dtype)
    print("checker contiguous:", checker.flags["C_CONTIGUOUS"])
    print("checker min/max:", int(checker.min()), int(checker.max()))

    input(
        "\nCHECKERBOARD SHOULD NOW REMAIN DISPLAYED. "
        "Inspect the SLM and camera carefully. "
        "Take a screenshot, then press Enter to invert it: "
    )

    print("\nWriting inverse checkerboard...")
    inverse_return = slm.write(inverse)
    print("slm.write(inverse) returned:", repr(inverse_return))

    input(
        "\nInspect whether the inverse checker changes the panel/camera. "
        "Press Enter when finished: "
    )

finally:
    print("\nBlanking and disconnecting the SLM...")
    try:
        slm.blank()
    except Exception as error:
        print("Blank warning:", repr(error))

    try:
        slm.disconnect()
    except Exception as error:
        print("Disconnect warning:", repr(error))

print("\nLocal SLM smoke test finished.")
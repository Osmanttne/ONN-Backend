import time
import numpy as np

from hardware.slm import SlmMeadowlark

ESTIMATED = r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI\LUT Files\slm5602_estimated_660nm_from_slm5838_635nm_HDMI.LUT"
LINEAR = r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI\LUT Files\1920x1152_linearVoltage.lut"
WFC = r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI\WFC Files\black.bmp"

print("=" * 72)
print("FINAL hardware/slm.py PROOF")
print("=" * 72)

slm = SlmMeadowlark(
    lut_file=ESTIMATED,
    wfc_file=WFC,
    resolution=(1920, 1152),
    coverglass_threshold_v=6.171,
)

try:
    print("\nCONNECT")
    slm.connect()

    print("\nSTATUS")
    print(slm.status())

    H, W = 1152, 1920

    x = np.arange(W)
    row = np.where(((x // 8) % 2) == 0, 0, 128).astype(np.uint8)
    grating = np.ascontiguousarray(np.tile(row, (H, 1)))

    print("\nA: ESTIMATED LUT")
    a = slm.write(grating, apply_wfc=False, settle=True)
    print(a)
    print("WATCH SPINVIEW")
    time.sleep(5)

    print("\nB: LINEAR LUT")
    print(slm.load_lut(LINEAR))
    b = slm.write(grating, apply_wfc=False, settle=True)
    print(b)
    print("WATCH SPINVIEW")
    time.sleep(5)

    print("\nA AGAIN: ESTIMATED LUT")
    print(slm.load_lut(ESTIMATED))
    c = slm.write(grating, apply_wfc=False, settle=True)
    print(c)
    print("WATCH SPINVIEW")
    time.sleep(5)

    print("\nFINAL STATUS")
    print(slm.status())

    print("\nSUCCESS: wrapper completed A -> B -> A without exception.")

finally:
    try:
        slm.load_lut(ESTIMATED)
    except Exception as e:
        print("LUT restore warning:", repr(e))

    try:
        slm.blank()
    except Exception as e:
        print("Blank warning:", repr(e))

    slm.disconnect()
    print("SDK disconnected.")

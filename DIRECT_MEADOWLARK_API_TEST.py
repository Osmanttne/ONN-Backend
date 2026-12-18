import os
import ctypes as ct
import time
from pathlib import Path

import numpy as np

BLINK = Path(r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI")
SDK   = BLINK / "settings" / "SDK"
DLL   = SDK / "Blink_C_wrapper.dll"
LUTDIR = BLINK / "LUT Files"

print("=" * 72)
print("DIRECT MEADOWLARK DLL TEST")
print("=" * 72)
print("DLL:", DLL)
print("DLL exists:", DLL.exists())

# Match the environment expected by old Windows display SDKs.
os.chdir(str(BLINK))

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(SDK))
    os.add_dll_directory(str(BLINK))

# DPI awareness matters for this SDK because it creates a Windows display
# surface on the SLM monitor.
try:
    print("SetProcessDpiAwareness:", ct.windll.shcore.SetProcessDpiAwareness(2))
except Exception as e:
    print("SetProcessDpiAwareness:", repr(e))

try:
    print("SetProcessDPIAware:", ct.windll.user32.SetProcessDPIAware())
except Exception as e:
    print("SetProcessDPIAware:", repr(e))

lib = ct.CDLL(str(DLL))

# We intentionally DO NOT set Create_SDK.argtypes.
#
# Your installed header says Create_SDK().
# Newer Meadowlark HDMI documentation says Create_SDK(bool bCppOrPython),
# with TRUE for Python/C++.
#
# On 64-bit Windows an extra register argument is ignored by a zero-argument
# implementation, while a one-argument implementation receives the Python flag.
lib.Create_SDK.restype = None

lib.Write_image.argtypes = [
    ct.POINTER(ct.c_ubyte),
    ct.c_int,
]
lib.Write_image.restype = ct.c_int

lib.Load_lut.argtypes = [ct.c_char_p]
lib.Load_lut.restype = ct.c_int

lib.Set_channel.argtypes = [ct.c_int]
lib.Set_channel.restype = ct.c_int

for name in [
    "Get_Width",
    "Get_Height",
    "Get_Depth",
    "Get_SLMFound",
    "Get_COMFound",
]:
    fn = getattr(lib, name)
    fn.argtypes = []
    fn.restype = ct.c_int

print()
print("Calling Create_SDK(PYTHON=True)...")

# THIS is the important experiment.
lib.Create_SDK(ct.c_uint(1))

print("Waiting 3 seconds for SDK display window...")
time.sleep(3)

print()
print("--- SDK STATE ---")
print("Get_SLMFound =", lib.Get_SLMFound())
print("Get_COMFound =", lib.Get_COMFound())
print("Get_Width    =", lib.Get_Width())
print("Get_Height   =", lib.Get_Height())
print("Get_Depth    =", lib.Get_Depth())

print()
print("--- LUTS FOUND ---")
linear = sorted(
    [
        p for p in LUTDIR.iterdir()
        if p.is_file()
        and "linear" in p.name.lower()
        and p.suffix.lower() in (".lut", ".blt", ".txt")
    ]
)

for p in linear:
    print(" ", p)

if not linear:
    raise RuntimeError("No linear LUT found in " + str(LUTDIR))

# Prefer the 1920x1152 linear-voltage LUT that your Blink GUI is visibly using.
preferred = [
    p for p in linear
    if "1920" in p.name and "1152" in p.name
]

lut = preferred[0] if preferred else linear[0]

print()
print("Using LUT:", lut)

print("Set_channel(0) =", lib.Set_channel(0))
print("Load_lut       =", lib.Load_lut(str(lut).encode("mbcs")))

W = 1920
H = 1152

# Match the kind of binary grating visibly working in Blink right now.
x = np.arange(W)
row = np.where(((x // 8) % 2) == 0, 0, 96).astype(np.uint8)
gray = np.ascontiguousarray(np.tile(row, (H, 1)))

print()
print("GRAY pattern:")
print(" shape =", gray.shape)
print(" dtype =", gray.dtype)
print(" min/max =", gray.min(), gray.max())
print(" contiguous =", gray.flags.c_contiguous)

ptr = gray.ctypes.data_as(ct.POINTER(ct.c_ubyte))

print()
print("=" * 72)
print("TEST 1: 8-BIT GRAYSCALE")
print("WATCH SPINVIEW NOW")
print("=" * 72)

s1 = lib.Write_image(ptr, 1)
print("Write_image(gray, is_8_bit=1) =", s1)

time.sleep(6)

# The installed header explicitly says RGB data may also be supplied, with
# grayscale copied into R/G/B.
rgb = np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2))
rgbptr = rgb.ctypes.data_as(ct.POINTER(ct.c_ubyte))

print()
print("=" * 72)
print("TEST 2: REPLICATED RGB")
print("WATCH SPINVIEW NOW")
print("=" * 72)

s2 = lib.Write_image(rgbptr, 0)
print("Write_image(rgb, is_8_bit=0) =", s2)

time.sleep(6)

# Inverse pattern so there is an unmistakable second transition.
inverse = np.ascontiguousarray(255 - gray)
invptr = inverse.ctypes.data_as(ct.POINTER(ct.c_ubyte))

print()
print("=" * 72)
print("TEST 3: INVERSE GRAYSCALE")
print("WATCH SPINVIEW NOW")
print("=" * 72)

s3 = lib.Write_image(invptr, 1)
print("Write_image(inverse, is_8_bit=1) =", s3)

time.sleep(6)

print()
print("=" * 72)
print("RESULTS")
print("=" * 72)
print("SLMFound :", lib.Get_SLMFound())
print("COMFound :", lib.Get_COMFound())
print("gray     :", s1)
print("RGB      :", s2)
print("inverse  :", s3)
print()
print("1 = SDK reports success")
print("0 = SDK reports failure")
print()
print("Leaving the process alive for 10 seconds...")
time.sleep(10)

# Deliberately do not call Set_SLMVCom anywhere.
print("Done.")

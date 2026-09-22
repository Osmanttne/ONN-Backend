"""Can we open the Andor Zyla headlessly and grab a frame?"""
import os
import sys

MM = r"C:\Program Files\Micro-Manager-2.0"
ANDOR = r"C:\Program Files\Andor Driver Pack 3"

# The AndorSDK3 adapter links against atcore/atutility/atcl_bitflow from the
# Andor Driver Pack. MM's own launcher puts those on PATH; a bare Python process
# does not, so the adapter fails to load with a misleading "module not found".
for d in (ANDOR, os.path.join(ANDOR, "win32"), MM):
    if os.path.isdir(d):
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        try:
            os.add_dll_directory(d)
        except Exception:
            pass

import numpy as np
import pymmcore
CFG = r"C:\Users\ONN_PC\Desktop\ONN-Backend\zyla_camera_only.cfg"

core = pymmcore.CMMCore()
core.setDeviceAdapterSearchPaths([MM])
print("MMCore version:", core.getVersionInfo())
print("API version   :", core.getAPIVersionInfo())
try:
    core.loadSystemConfiguration(CFG)
except Exception as e:
    print("loadSystemConfiguration FAILED:", e)
    sys.exit(2)

cam = core.getCameraDevice()
print("camera device :", cam)
print("size          : %dx%d, %d-bit, %d bytes/px"
      % (core.getImageWidth(), core.getImageHeight(),
         core.getImageBitDepth(), core.getBytesPerPixel()))
try:
    print("exposure ms   :", core.getExposure())
except Exception as e:
    print("exposure read failed:", e)

core.snapImage()
img = core.getImage()
a = np.asarray(img)
print("frame shape   :", a.shape, a.dtype)
print("stats         : min %d  max %d  mean %.2f  std %.2f"
      % (a.min(), a.max(), a.mean(), a.std()))
core.unloadAllDevices()
print("OK - the Zyla is reachable from Python.")

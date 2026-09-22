"""Ask the Andor SDK3 how many cameras it can actually see."""
import ctypes as C
import os

ANDOR = r"C:\Program Files\Andor Driver Pack 3"
for d in (ANDOR, os.path.join(ANDOR, "win32")):
    if os.path.isdir(d):
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        try:
            os.add_dll_directory(d)
        except Exception:
            pass

at = C.CDLL(os.path.join(ANDOR, "atcore.dll"))
at.AT_InitialiseLibrary.restype = C.c_int
at.AT_GetInt.argtypes = [C.c_int, C.c_wchar_p, C.POINTER(C.c_longlong)]
at.AT_GetInt.restype = C.c_int
at.AT_Open.argtypes = [C.c_int, C.POINTER(C.c_int)]
at.AT_Open.restype = C.c_int
at.AT_GetString.argtypes = [C.c_int, C.c_wchar_p, C.c_wchar_p, C.c_int]
at.AT_GetString.restype = C.c_int

ERR = {0: "SUCCESS", 1: "NOTINITIALISED", 2: "NOTIMPLEMENTED", 3: "READONLY",
       4: "NOTREADABLE", 5: "NOTWRITABLE", 6: "OUTOFRANGE", 7: "INDEXNOTAVAILABLE",
       8: "INDEXNOTIMPLEMENTED", 17: "DEVICEINUSE", 18: "DEVICENOTFOUND",
       38: "DEVICEINUSE", 100: "HARDWARE_OVERFLOW"}

rc = at.AT_InitialiseLibrary()
print("AT_InitialiseLibrary ->", rc, ERR.get(rc, "?"))
if rc != 0:
    raise SystemExit(1)

n = C.c_longlong(-1)
rc = at.AT_GetInt(1, "DeviceCount", C.byref(n))   # 1 = AT_HANDLE_SYSTEM
print("DeviceCount          ->", rc, ERR.get(rc, "?"), "| cameras visible =", n.value)

if n.value > 0:
    h = C.c_int(-1)
    rc = at.AT_Open(0, C.byref(h))
    print("AT_Open(0)           ->", rc, ERR.get(rc, "?"), "| handle", h.value)
    if rc == 0:
        buf = C.create_unicode_buffer(256)
        for feat in ("CameraModel", "SerialNumber", "CameraName", "InterfaceType"):
            r2 = at.AT_GetString(h, feat, buf, 256)
            print(f"  {feat:14}: {buf.value if r2 == 0 else '(rc %d)' % r2}")
else:
    print()
    print("  No Andor camera is visible to the SDK.")
    print("  That means powered off, CameraLink cable out, or the frame grabber")
    print("  is not bound to it - not a software problem on this PC.")

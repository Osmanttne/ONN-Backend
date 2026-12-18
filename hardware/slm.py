"""Native Meadowlark Blink HDMI SLM driver for the ONN bench.

Target hardware / SDK (verified from the installed Blink_C_wrapper.h supplied
from the bench PC):
    - Meadowlark 1920 x 1152 HDMI SLM
    - 8-bit input image
    - Create_SDK(void)
    - Write_image(unsigned char* image_data, int is_8_bit) -> int
    - Load_lut(char* file_path) -> int
    - Set_channel(int channel) -> int
    - Get_Width/Get_Height/Get_Depth/Get_SLMFound/Get_COMFound -> int
    - Get_SLMTemp/Get_SLMVCom -> float
    - Set_SLMVCom(float) -> int

WHY THIS DRIVER OWNS A THREAD
-----------------------------
This is an *HDMI* SLM. Create_SDK() opens a real Win32/SFML window on the SLM's
monitor (class "SFML_Window", title "hdmidisplay"), and the pixels composited
onto that monitor ARE the drive signal. Two consequences follow, and both were
silently breaking remote control of the SLM:

1. A Win32 window whose owning thread stops draining its message queue is
   declared unresponsive by Windows after ~5 s. DWM then parks a "Ghost" window
   (class "Ghost", title "<name> (Not Responding)") over it at the same rect.
   From that moment the monitor — and therefore the SLM — shows a frozen
   snapshot, no matter how many times Write_image() succeeds underneath.
   A headless HTTP server calls Create_SDK() and then blocks in serve_forever(),
   so it never pumps: the SLM froze on the blank written during connect() and
   ignored every write after it, while the API cheerfully reported success.

2. The window's OpenGL context is activated on the thread that created it, so
   Write_image() must be called from that same thread. A ThreadingHTTPServer
   hands every request to a fresh worker thread, which is the wrong one.

Both are fixed the same way: one dedicated thread owns the SDK for its whole
lifetime, every native call is marshalled onto it, and between calls it drains
the window's message queue so Windows never marks it hung.

Note on return codes: this installed DLL build returns 0 from Write_image() and
sometimes from Load_lut() even on success, so they are kept as telemetry only.
Because the return code cannot be trusted, use verify_last_write() — it reads
the SLM monitor back off the desktop and compares it to the frame that was sent,
which is the only end-to-end proof that a pattern physically reached the SLM.

Public interface used by the ONN backend is unchanged:
    SlmMeadowlark(...).connect()
    .write(frame)
    .blank()
    .status()
    .disconnect()

The WFC bitmap is added modulo 256 in software before the hardware LUT, matching
Meadowlark's documented order of operations.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import pathlib
import queue
import threading
import time
from typing import Any, Callable

import numpy as np

from .base import Device, DeviceState, SafetyLockError

log = logging.getLogger("onn.slm")

_IS_WINDOWS = os.name == "nt"

# Win32 message-pump constants
_PM_REMOVE = 0x0001
_WM_DESTROY = 0x0002
_WM_CLOSE = 0x0010
_WM_QUIT = 0x0012

# SetWindowPos
_HWND_TOPMOST = -1
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_NOACTIVATE = 0x0010

_SFML_WINDOW_CLASS = "SFML_Window"


if _IS_WINDOWS:
    from ctypes import wintypes

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt_x", wintypes.LONG),
            ("pt_y", wintypes.LONG),
        ]

    _ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def _user32():
    lib = ctypes.WinDLL("user32", use_last_error=True)
    lib.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND,
                                 wintypes.UINT, wintypes.UINT, wintypes.UINT]
    lib.PeekMessageW.restype = wintypes.BOOL
    lib.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
    lib.TranslateMessage.restype = wintypes.BOOL
    lib.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
    lib.DispatchMessageW.restype = ctypes.c_ssize_t
    lib.EnumThreadWindows.argtypes = [wintypes.DWORD, _ENUM_WINDOWS_PROC, wintypes.LPARAM]
    lib.EnumThreadWindows.restype = wintypes.BOOL
    lib.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    lib.GetClassNameW.restype = ctypes.c_int
    lib.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    lib.GetWindowRect.restype = wintypes.BOOL
    lib.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
    lib.SetWindowPos.restype = wintypes.BOOL
    lib.IsHungAppWindow.argtypes = [wintypes.HWND]
    lib.IsHungAppWindow.restype = wintypes.BOOL
    return lib


def _set_process_dpi_aware() -> str:
    """Per-monitor DPI awareness, exactly as Meadowlark's own example does.

    Without it Windows silently rescales the SDK window when any display is not
    at 100% scaling, and the SLM gets a stretched, resampled phase map. It is a
    process-wide, one-shot setting: failing because it is already set is fine.
    """
    if not _IS_WINDOWS:
        return "not windows"
    try:
        hr = ctypes.windll.shcore.SetProcessDpiAwareness(2)
        if hr == 0:
            return "per-monitor (shcore)"
        # E_ACCESSDENIED = already set for this process
        if hr == -2147024891:
            return "already set"
        return f"shcore hr={hr}"
    except Exception:
        try:
            ok = ctypes.windll.user32.SetProcessDPIAware()
            return "system (user32)" if ok else "failed"
        except Exception as exc:
            return f"unavailable: {exc!r}"


class _SdkThread(threading.Thread):
    """Owns the Blink SDK and its SFML window for the driver's whole lifetime.

    Every native call is submitted here and executed in order. Whenever the
    thread is not running a call it drains the window's message queue, which is
    what keeps Windows from declaring the window hung and ghosting the SLM.
    """

    def __init__(self, pump_interval_s: float = 0.01):
        super().__init__(name="blink-sdk", daemon=True)
        self._q: queue.Queue = queue.Queue()
        # NB: not `_stop` — threading.Thread uses that name internally and
        # shadowing it breaks join().
        self._stopping = threading.Event()
        self._pump_interval = float(pump_interval_s)
        self._user32 = None
        self.thread_id: int | None = None
        self.pump_count = 0
        self.dispatch_count = 0

    # -- public, called from any thread ------------------------------
    def submit(self, fn: Callable[[], Any], timeout: float = 30.0) -> Any:
        """Run fn() on the SDK thread and return its result (or re-raise)."""
        if not self.is_alive():
            raise RuntimeError("SLM SDK thread is not running")
        if threading.get_ident() == self.ident:
            return fn()                      # already on the SDK thread
        box: dict[str, Any] = {"done": threading.Event(), "value": None, "error": None}
        self._q.put((fn, box))
        if not box["done"].wait(timeout):
            raise TimeoutError(f"SLM SDK call did not complete within {timeout}s")
        if box["error"] is not None:
            raise box["error"]
        return box["value"]

    def shutdown(self, timeout: float = 10.0) -> None:
        self._stopping.set()
        if self.is_alive():
            self.join(timeout)

    # -- thread body -------------------------------------------------
    def run(self) -> None:
        if _IS_WINDOWS:
            self._user32 = _user32()
            self.thread_id = int(ctypes.windll.kernel32.GetCurrentThreadId())
        while not self._stopping.is_set():
            self._pump()
            try:
                fn, box = self._q.get(timeout=self._pump_interval)
            except queue.Empty:
                continue
            try:
                box["value"] = fn()
            except BaseException as exc:      # noqa: BLE001 - relayed to caller
                box["error"] = exc
            finally:
                box["done"].set()
        # Fail anything still queued rather than letting callers hang.
        while True:
            try:
                fn, box = self._q.get_nowait()
            except queue.Empty:
                break
            box["error"] = RuntimeError("SLM SDK thread shut down")
            box["done"].set()

    def _pump(self) -> None:
        """Drain this thread's message queue.

        Calling PeekMessage is what marks the thread responsive, so this is the
        single line of defence against the DWM ghost window. WM_CLOSE / WM_QUIT /
        WM_DESTROY are swallowed: nothing outside this driver is allowed to tear
        down the window the SLM is being driven from.
        """
        if self._user32 is None:
            return
        msg = _MSG()
        for _ in range(512):
            if not self._user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, _PM_REMOVE):
                break
            if msg.message in (_WM_QUIT, _WM_CLOSE, _WM_DESTROY):
                log.warning("SLM window received message 0x%04X — ignored", msg.message)
                continue
            self._user32.TranslateMessage(ctypes.byref(msg))
            self._user32.DispatchMessageW(ctypes.byref(msg))
            self.dispatch_count += 1
        self.pump_count += 1

    # -- window helpers (must run on this thread) ---------------------
    def find_window(self) -> int | None:
        """HWND of the SFML window this thread created, if any."""
        if self._user32 is None or self.thread_id is None:
            return None
        found: list[int] = []

        def _cb(hwnd, _lparam):
            buf = ctypes.create_unicode_buffer(256)
            self._user32.GetClassNameW(hwnd, buf, 256)
            if buf.value == _SFML_WINDOW_CLASS:
                found.append(int(hwnd))
                return False
            return True

        self._user32.EnumThreadWindows(self.thread_id, _ENUM_WINDOWS_PROC(_cb), 0)
        return found[0] if found else None

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int] | None:
        if self._user32 is None or not hwnd:
            return None
        r = wintypes.RECT()
        if not self._user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        return int(r.left), int(r.top), int(r.right), int(r.bottom)

    def is_hung(self, hwnd: int) -> bool | None:
        if self._user32 is None or not hwnd:
            return None
        return bool(self._user32.IsHungAppWindow(hwnd))

    def pin_topmost(self, hwnd: int) -> bool:
        if self._user32 is None or not hwnd:
            return False
        return bool(self._user32.SetWindowPos(
            hwnd, _HWND_TOPMOST, 0, 0, 0, 0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE))


class SlmMeadowlark(Device):
    name = "slm"

    DEFAULT_BLINK_ROOT = pathlib.Path(r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI")
    # The DLL ships in SDK\; older installs also had a settings\SDK\ copy.
    DEFAULT_DLL_CANDIDATES = (
        DEFAULT_BLINK_ROOT / "SDK" / "Blink_C_wrapper.dll",
        DEFAULT_BLINK_ROOT / "settings" / "SDK" / "Blink_C_wrapper.dll",
    )

    def __init__(
        self,
        lut_file: str,
        wfc_file: str,
        resolution=(1920, 1152),
        bit_depth: int = 8,
        coverglass_threshold_v: float = 6.171,
        temp_warn_c: float = 40.0,
        sdk_path: str | None = None,
        channel: int = 0,
        sdk_settle_s: float = 0.75,
        write_settle_s: float = 0.05,
        pump_interval_s: float = 0.01,
        force_topmost: bool = True,
    ):
        super().__init__()
        self.lut_file = pathlib.Path(lut_file)
        self.wfc_file = pathlib.Path(wfc_file)
        self.resolution = tuple(int(v) for v in resolution)  # (W, H)
        self.bit_depth = int(bit_depth)
        self.coverglass_threshold_v = float(coverglass_threshold_v)
        self.coverglass_locked = False
        self.temp_warn_c = float(temp_warn_c)
        self.channel = int(channel)
        self.sdk_settle_s = float(sdk_settle_s)
        self.write_settle_s = float(write_settle_s)
        self.pump_interval_s = float(pump_interval_s)
        self.force_topmost = bool(force_topmost)

        # sdk_path may be either the SDK directory or the DLL itself.
        self._sdk_path = pathlib.Path(sdk_path) if sdk_path else None
        self._dll_path: pathlib.Path | None = None
        self._dll_dir_handle = None
        self._lib = None
        self._thread: _SdkThread | None = None
        self._hwnd: int | None = None
        self._wfc: np.ndarray | None = None
        self._last_frame: np.ndarray | None = None
        self._last_write_report: dict[str, Any] | None = None
        self._connect_report: dict[str, Any] = {}
        # The SDK thread serializes the native calls, but "write then record
        # what was written" must be atomic as a unit or a concurrent write can
        # leave verify_last_write() comparing against the wrong frame.
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------
    # SDK loading and exact ctypes signatures from the installed header
    # ------------------------------------------------------------------
    def _resolve_dll_path(self) -> pathlib.Path:
        if self._sdk_path is not None:
            p = self._sdk_path
            if p.is_file():
                return p.resolve()
            direct = p / "Blink_C_wrapper.dll"
            if direct.exists():
                return direct.resolve()
            matches = sorted(p.rglob("Blink_C_wrapper.dll"),
                             key=lambda x: x.stat().st_mtime, reverse=True)
            if matches:
                return matches[0].resolve()
            raise FileNotFoundError(f"Blink_C_wrapper.dll not found under sdk_path={p}")

        for cand in self.DEFAULT_DLL_CANDIDATES:
            if cand.exists():
                return cand.resolve()

        root = pathlib.Path(r"C:\Program Files\Meadowlark Optics")
        matches = sorted(root.rglob("Blink_C_wrapper.dll"),
                         key=lambda x: x.stat().st_mtime, reverse=True)
        if not matches:
            raise FileNotFoundError(
                "Blink_C_wrapper.dll not found. Expected it under "
                r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI\SDK"
            )
        return matches[0].resolve()

    def _configure_ctypes(self) -> None:
        lib = self._lib
        if lib is None:
            raise RuntimeError("Blink DLL is not loaded")

        # Exact declarations from the bench's installed Blink_C_wrapper.h.
        lib.Create_SDK.argtypes = []
        lib.Create_SDK.restype = None

        lib.Delete_SDK.argtypes = []
        lib.Delete_SDK.restype = None

        lib.Write_image.argtypes = [ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int]
        lib.Write_image.restype = ctypes.c_int

        lib.Load_lut.argtypes = [ctypes.c_char_p]
        lib.Load_lut.restype = ctypes.c_int

        lib.Set_channel.argtypes = [ctypes.c_int]
        lib.Set_channel.restype = ctypes.c_int

        lib.SetPostRampSlope.argtypes = [ctypes.c_uint]
        lib.SetPostRampSlope.restype = ctypes.c_int
        lib.SetPreRampSlope.argtypes = [ctypes.c_uint]
        lib.SetPreRampSlope.restype = ctypes.c_int

        lib.Get_SLMTemp.argtypes = []
        lib.Get_SLMTemp.restype = ctypes.c_float
        lib.Get_SLMVCom.argtypes = []
        lib.Get_SLMVCom.restype = ctypes.c_float
        lib.Set_SLMVCom.argtypes = [ctypes.c_float]
        lib.Set_SLMVCom.restype = ctypes.c_int

        for name in ("Get_Height", "Get_Width", "Get_Depth", "Get_SLMFound", "Get_COMFound"):
            fn = getattr(lib, name)
            fn.argtypes = []
            fn.restype = ctypes.c_int

    @staticmethod
    def _ok(status: int, operation: str) -> int:
        status = int(status)
        if status != 1:
            raise RuntimeError(f"Meadowlark {operation} failed: native status={status}")
        return status

    def _call(self, fn: Callable[[], Any], timeout: float = 30.0) -> Any:
        if self._thread is None:
            raise RuntimeError("slm: SDK thread not started (call connect() first)")
        return self._thread.submit(fn, timeout=timeout)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def connect(self):
        if self._lib is not None:
            return self
        if not self.lut_file.exists():
            raise FileNotFoundError(
                f"LUT file missing: {self.lut_file}. A valid LUT must be present before SLM writes."
            )
        if self.bit_depth != 8:
            raise ValueError(
                f"This installed HDMI SDK path is configured for 8-bit input; got bit_depth={self.bit_depth}"
            )
        if self.channel not in (0, 1, 2):
            raise ValueError("channel must be 0=red, 1=green, or 2=blue")

        self._dll_path = self._resolve_dll_path()
        dll_dir = str(self._dll_path.parent)

        # Keep the DLL directory handle alive for the lifetime of the driver so
        # dependent DLLs (HdmiDisplay, ImageGen, the SFML trio) stay resolvable.
        if _IS_WINDOWS and hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(dll_dir)

        self._thread = _SdkThread(pump_interval_s=self.pump_interval_s)
        self._thread.start()

        try:
            self._connect_report = self._call(self._connect_on_sdk_thread, timeout=120.0)
            self._load_wfc()
            self.state = DeviceState.READY

            # A native write during connect is intentional: if the display window
            # exists but writes are not reaching the panel, connect should fail
            # immediately instead of letting the HTTP server claim the SLM is ready.
            first = self.blank()
            self._connect_report["initial_blank_write"] = first
            self._connect_report["initial_blank_verify"] = self.verify_last_write()

            log.info(
                "SLM connected through native Blink SDK: %s, %dx%d, depth=%d, "
                "SLMFound=%d, COMFound=%d, LUT=%s, hwnd=%s",
                self._dll_path,
                self._connect_report["width"],
                self._connect_report["height"],
                self._connect_report["depth"],
                self._connect_report["slm_found"],
                self._connect_report["com_found"],
                self.lut_file.name,
                self._connect_report.get("hwnd"),
            )
            return self

        except Exception:
            # Make connect transactional. A half-created SDK must not stay
            # resident and block the next attempt.
            try:
                if self._lib is not None:
                    self._call(self._lib.Delete_SDK, timeout=15.0)
            except Exception:
                pass
            self._teardown_thread()
            self._lib = None
            self._hwnd = None
            if self._dll_dir_handle is not None:
                try:
                    self._dll_dir_handle.close()
                except Exception:
                    pass
                self._dll_dir_handle = None
            self.state = DeviceState.DISCONNECTED
            raise

    def _connect_on_sdk_thread(self) -> dict:
        """Everything here runs on the SDK thread and stays there."""
        dpi = _set_process_dpi_aware()

        self._lib = ctypes.CDLL(str(self._dll_path))
        self._configure_ctypes()

        # This exact SDK's Create_SDK has NO arguments and no return value.
        # It opens the SFML window on the SLM monitor.
        self._lib.Create_SDK()
        deadline = time.time() + max(0.0, self.sdk_settle_s)
        while time.time() < deadline:
            self._thread._pump()
            time.sleep(0.01)

        width = int(self._lib.Get_Width())
        height = int(self._lib.Get_Height())
        depth = int(self._lib.Get_Depth())
        slm_found = int(self._lib.Get_SLMFound())
        com_found = int(self._lib.Get_COMFound())

        self._hwnd = self._thread.find_window()
        rect = self._thread.window_rect(self._hwnd) if self._hwnd else None

        report = {
            "dll_path": str(self._dll_path),
            "dpi_awareness": dpi,
            "width": width,
            "height": height,
            "depth": depth,
            "slm_found": slm_found,
            "com_found": com_found,
            "channel_requested": self.channel,
            "hwnd": self._hwnd,
            "window_rect": list(rect) if rect else None,
            "sdk_thread_id": self._thread.thread_id,
        }

        expected_w, expected_h = self.resolution
        if (width, height) != (expected_w, expected_h):
            raise RuntimeError(
                f"Blink SDK reports {width}x{height}, expected {expected_w}x{expected_h}. "
                "Do not write until the Windows display/SLM association is corrected."
            )
        if depth != self.bit_depth:
            raise RuntimeError(f"Blink SDK reports depth={depth}, expected {self.bit_depth}")
        if slm_found != 1:
            raise RuntimeError(
                "Blink SDK did not report the SLM as found (Get_SLMFound != 1). "
                "Check HDMI connection, extended-display configuration, and close "
                "Blink before Python control."
            )
        if self._hwnd is None:
            raise RuntimeError(
                "Create_SDK() did not produce an SFML window on this thread. "
                "The SLM is driven by that window's pixels, so writes cannot reach it."
            )
        if rect is not None and (rect[2] - rect[0], rect[3] - rect[1]) != (expected_w, expected_h):
            log.warning("SLM window is %dx%d, expected %dx%d",
                        rect[2] - rect[0], rect[3] - rect[1], expected_w, expected_h)

        # Keep the SLM window above anything that might wander onto that
        # monitor. On an HDMI SLM an obscuring window is a corrupted phase map.
        if self.force_topmost:
            report["pinned_topmost"] = self._thread.pin_topmost(self._hwnd)

        # Force the same channel every time. The installed header documents
        # 0=red, 1=green, 2=blue. Red is the safe default for this bench.
        channel_status = int(self._lib.Set_channel(self.channel))
        if channel_status < 0:
            raise RuntimeError(f"Set_channel({self.channel}) returned {channel_status}")

        # Load the explicitly configured LUT. The SDK accepts .blt, .LUT, .txt.
        lut_bytes = os.fsencode(str(self.lut_file.resolve()))
        lut_status = int(self._lib.Load_lut(lut_bytes))
        # IMPORTANT: on this installed Blink SDK, Load_lut may return 0
        # even when the LUT physically changes the SLM response. File existence
        # is validated before this call; the return is telemetry only.

        report.update({
            "set_channel_status": channel_status,
            "load_lut_status": lut_status,
            "lut_path": str(self.lut_file.resolve()),
        })
        return report

    def _teardown_thread(self) -> None:
        if self._thread is not None:
            self._thread.shutdown()
            self._thread = None

    def disconnect(self):
        if self._lib is not None and self._thread is not None and self._thread.is_alive():
            try:
                if self.state is not DeviceState.DISCONNECTED:
                    try:
                        self.blank()
                    except Exception as exc:
                        log.warning("SLM blank during disconnect failed: %r", exc)
            finally:
                try:
                    self._call(self._lib.Delete_SDK, timeout=20.0)
                except Exception as exc:
                    log.warning("Delete_SDK failed: %r", exc)
        self._teardown_thread()
        self._lib = None
        self._hwnd = None
        if self._dll_dir_handle is not None:
            try:
                self._dll_dir_handle.close()
            except Exception:
                pass
            self._dll_dir_handle = None
        self.state = DeviceState.DISCONNECTED

    # ------------------------------------------------------------------
    # LUT / WFC / channel control
    # ------------------------------------------------------------------
    def _load_wfc(self):
        """Load 8-bit WFC. It is added modulo 256 before the hardware LUT."""
        if self.wfc_file.exists():
            from PIL import Image

            arr = np.asarray(Image.open(self.wfc_file).convert("L"), dtype=np.uint8)
            expected = (self.resolution[1], self.resolution[0])
            if arr.shape != expected:
                raise ValueError(f"WFC shape {arr.shape} != SLM {expected}")
            self._wfc = np.ascontiguousarray(arr)
        else:
            log.warning("WFC file missing (%s); patterns will be written without WFC", self.wfc_file)
            self._wfc = None

    def load_lut(self, lut_file: str | os.PathLike[str] | None = None) -> dict:
        self._require_ready()
        path = pathlib.Path(lut_file) if lut_file is not None else self.lut_file
        if not path.exists():
            raise FileNotFoundError(path)
        blob = os.fsencode(str(path.resolve()))
        status = int(self._call(lambda: self._lib.Load_lut(blob)))
        # Bench-verified SDK behavior:
        #   estimated LUT may return 1
        #   linearVoltage LUT may return 0 while loading successfully.
        # Therefore the return value is telemetry, not a Boolean success flag.
        self.lut_file = path
        return {"status": status, "lut_path": str(path.resolve()), "lut": path.name}

    def set_channel(self, channel: int) -> dict:
        self._require_ready()
        channel = int(channel)
        if channel not in (0, 1, 2):
            raise ValueError("channel must be 0=red, 1=green, or 2=blue")
        status = self._ok(self._call(lambda: self._lib.Set_channel(channel)),
                          f"Set_channel({channel})")
        self.channel = channel
        return {"status": status, "channel": channel}

    # ------------------------------------------------------------------
    # Pattern output
    # ------------------------------------------------------------------
    def _prepare_gray_frame(self, image: np.ndarray, apply_wfc: bool = True) -> np.ndarray:
        arr = np.asarray(image)
        expected = (self.resolution[1], self.resolution[0])
        if arr.shape != expected:
            raise ValueError(f"image {arr.shape} != SLM {expected}")

        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                raise ValueError("SLM image contains NaN or Inf")
            if float(arr.min()) < 0.0 or float(arr.max()) > 255.0:
                raise ValueError(f"SLM float image must be in [0,255], got [{arr.min()}, {arr.max()}]")
            arr = np.rint(arr).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.integer):
            if int(arr.min()) < 0 or int(arr.max()) > 255:
                raise ValueError(f"SLM integer image must be in [0,255], got [{arr.min()}, {arr.max()}]")
            arr = arr.astype(np.uint8, copy=False)
        else:
            raise TypeError(f"Unsupported SLM image dtype: {arr.dtype}")

        if apply_wfc and self._wfc is not None:
            arr = ((arr.astype(np.uint16) + self._wfc.astype(np.uint16)) & 0xFF).astype(np.uint8)

        return np.ascontiguousarray(arr)

    def write(self, phase: np.ndarray, *, apply_wfc: bool = True, settle: bool = False,
              repeats: int = 1) -> dict:
        """Write a native 8-bit (1152,1920) grayscale image on the SDK thread.

        repeats>1 sends the same frame that many times back to back. Liquid
        crystal resettles far more reliably when a new pattern is sent several
        times in quick succession, so the writes happen inside one SDK-thread
        call with no Python work between them. Calling write() in a loop does
        not do this: every call re-prepares the frame and builds a report
        (np.unique alone is ~57 ms), which spaces the writes out.
        """
        self._require_ready()
        frame = self._prepare_gray_frame(phase, apply_wfc=apply_wfc)
        n = max(1, int(repeats))

        def _do():
            ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
            t0 = time.perf_counter()
            st = 0
            for _ in range(n):
                st = int(self._lib.Write_image(ptr, 1))
                if st < 0:
                    break
            return st, time.perf_counter() - t0

        with self._write_lock:
            status, write_s = self._call(_do)
            # Bench-verified: this DLL build returns 0 from Write_image while the
            # panel updates correctly. Do not treat 0 as failure — use
            # verify_last_write() for real confirmation.
            if status < 0:
                raise RuntimeError(f"Write_image(gray8) returned {status}")
            if settle:
                time.sleep(max(0.0, self.write_settle_s))
            self._last_frame = frame

        report = {
            "native_status": status,
            "repeats": n,
            "write_seconds": write_s,
            "mode": "gray8",
            "shape": [int(v) for v in frame.shape],
            "dtype": str(frame.dtype),
            "min": int(frame.min()),
            "max": int(frame.max()),
            "unique_count": int(np.unique(frame).size),
            "apply_wfc": bool(apply_wfc),
            "sha256": hashlib.sha256(frame.tobytes(order="C")).hexdigest(),
        }
        self._last_write_report = report
        return report

    def write_sequence(self, frames, *, interval_s: float = 0.0, apply_wfc: bool = True) -> dict:
        """Send several frames in one SDK-thread call; the last one stays on the panel.

        For resettling experiments: the same frame paced one per refresh, or a
        target alternated with the previous pattern so the panel is switched
        several times before landing. interval_s sleeps on the SDK thread
        between writes (a few hundred ms at most, far below the hang threshold).
        """
        self._require_ready()
        prepared = [self._prepare_gray_frame(f, apply_wfc=apply_wfc) for f in frames]
        if not prepared:
            raise ValueError("write_sequence needs at least one frame")

        def _do():
            t0 = time.perf_counter()
            st = 0
            for i, fr in enumerate(prepared):
                if i and interval_s > 0:
                    time.sleep(interval_s)
                ptr = fr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
                st = int(self._lib.Write_image(ptr, 1))
                if st < 0:
                    break
            return st, time.perf_counter() - t0

        with self._write_lock:
            status, write_s = self._call(_do)
            if status < 0:
                raise RuntimeError(f"Write_image(sequence) returned {status}")
            self._last_frame = prepared[-1]
        return {"native_status": status, "frames": len(prepared),
                "interval_s": float(interval_s), "write_seconds": write_s}

    def write_rgb_replicated(self, phase: np.ndarray, *, apply_wfc: bool = True,
                             settle: bool = False) -> dict:
        """Diagnostic RGBA path, matching Meadowlark's own example.

        Their BlinkSdkExample allocates width*height*4 bytes ("RGBA") and passes
        is_8_bit=0, despite the header saying three bytes per pixel. Four is
        correct for this DLL: a 3-byte buffer makes it read one full frame past
        the end of the allocation. Normal ONN operation uses write(); this exists
        to isolate HDMI/display-format problems.
        """
        self._require_ready()
        gray = self._prepare_gray_frame(phase, apply_wfc=apply_wfc)
        rgba = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
        rgba[..., 0] = gray
        rgba[..., 1] = gray
        rgba[..., 2] = gray
        rgba[..., 3] = 255
        rgba = np.ascontiguousarray(rgba)

        def _do():
            ptr = rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
            return int(self._lib.Write_image(ptr, 0))

        with self._write_lock:
            status = self._call(_do)
            if status < 0:
                raise RuntimeError(f"Write_image(RGBA replicated) returned {status}")
            if settle:
                time.sleep(max(0.0, self.write_settle_s))
            self._last_frame = gray

        report = {
            "native_status": status,
            "mode": "rgba_replicated",
            "shape": [int(v) for v in rgba.shape],
            "dtype": str(rgba.dtype),
            "min": int(gray.min()),
            "max": int(gray.max()),
            "unique_count": int(np.unique(gray).size),
            "apply_wfc": bool(apply_wfc),
            "sha256": hashlib.sha256(gray.tobytes(order="C")).hexdigest(),
        }
        self._last_write_report = report
        return report

    def blank(self, repeats: int = 1):
        return self.write(
            np.zeros((self.resolution[1], self.resolution[0]), dtype=np.uint8),
            apply_wfc=True,
            settle=False,
            repeats=repeats,
        )

    # ------------------------------------------------------------------
    # End-to-end verification: read the SLM monitor back off the desktop
    # ------------------------------------------------------------------
    def readback(self) -> np.ndarray | None:
        """Grab the SLM monitor's current pixels (red channel, uint8 HxW).

        On an HDMI SLM the composited desktop content of that monitor is the
        drive signal, so this is what the panel is actually being shown — not
        what the SDK believes it wrote.
        """
        if not _IS_WINDOWS or self._thread is None or not self._hwnd:
            return None
        rect = self._thread.submit(lambda: self._thread.window_rect(self._hwnd))
        if rect is None:
            return None
        try:
            from PIL import ImageGrab

            # ImageGrab crops the virtual-screen image, so the bbox is only in
            # screen coordinates while the virtual screen starts at (0, 0). A
            # monitor placed left of / above primary makes that origin negative,
            # and an uncompensated crop would silently read the wrong region.
            u32 = ctypes.windll.user32
            vx = int(u32.GetSystemMetrics(76))   # SM_XVIRTUALSCREEN
            vy = int(u32.GetSystemMetrics(77))   # SM_YVIRTUALSCREEN
            bbox = (rect[0] - vx, rect[1] - vy, rect[2] - vx, rect[3] - vy)
            img = ImageGrab.grab(bbox=bbox, all_screens=True)
        except Exception as exc:
            log.warning("SLM readback failed: %r", exc)
            return None
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr[..., self.channel])

    def verify_last_write(self, timeout_s: float = 1.5, poll_s: float = 0.05,
                          border: int = 16) -> dict:
        """Compare the SLM monitor against the frame last handed to Write_image.

        This is the check that the return codes cannot give you. A mismatch
        means the pattern is NOT on the panel — most often because something is
        covering the SLM window, or because the window went unresponsive and DWM
        replaced it with a frozen Ghost.

        It polls rather than sampling once. A write reaches the monitor a frame
        or two later (DWM composites at the display's refresh rate), so a single
        immediate grab intermittently returns the PREVIOUS frame and reports a
        failure that is not real. Polling returns as soon as the panel agrees,
        so a healthy write costs one poll interval, while a genuinely stuck
        panel never matches and still fails — after timeout_s.

        The verdict is taken on the panel minus an outer `border` of pixels,
        which is reported separately. A maximized window on the neighbouring
        monitor overhangs 8 px onto this one, and its composited edge can be
        drawn over the SLM window's first few columns even though the SLM
        window is topmost. That strip is outside the illuminated aperture, so
        it must not fail the check - but a stuck window, a Ghost frame or a
        covered region still fails the interior.
        """
        out: dict[str, Any] = {"checked": False}
        target = self._last_frame
        if target is None:
            out["reason"] = "nothing written yet"
            return out

        deadline = time.time() + max(0.0, timeout_s)
        attempts = 0
        shown = None
        while True:
            attempts += 1
            shown = self.readback()
            if shown is None:
                out["reason"] = "readback unavailable"
                return out
            if shown.shape != target.shape:
                out.update({"reason": "shape mismatch",
                            "readback_shape": list(shown.shape),
                            "written_shape": list(target.shape)})
                return out
            full = np.abs(shown.astype(np.int16) - target.astype(np.int16))
            b = max(0, min(int(border), min(full.shape) // 4))
            diff = full[b:full.shape[0] - b, b:full.shape[1] - b] if b else full
            match = float((diff == 0).mean())
            max_diff = int(diff.max())
            # Exact equality is the norm here; allow a hair for capture timing.
            on_panel = bool(match > 0.999 and max_diff <= 1)
            if on_panel or time.time() >= deadline:
                break
            time.sleep(max(0.0, poll_s))

        out.update({
            "checked": True,
            "match_fraction": match,
            "max_abs_diff": max_diff,
            "border_px": b,
            "border_mismatch_px": int((full != 0).sum() - (diff != 0).sum()),
            "full_frame_match_fraction": float((full == 0).mean()),
            "full_frame_max_abs_diff": int(full.max()),
            "mean_abs_diff": float(diff.mean()),
            "readback_mean": float(shown.mean()),
            "written_mean": float(target.mean()),
            "attempts": attempts,
            "on_panel": on_panel,
        })
        if not on_panel:
            out["hint"] = ("The SLM monitor does not show the frame that was written. "
                           "Check for a window covering the SLM display (including a "
                           "DWM 'Ghost' window) and that the SDK thread is pumping.")
        return out

    def window_health(self) -> dict:
        """Is the SLM window still alive, correctly placed and responsive?"""
        if self._thread is None or not self._thread.is_alive():
            return {"sdk_thread_alive": False}
        hwnd = self._hwnd

        def _probe():
            return {
                "sdk_thread_alive": True,
                "sdk_thread_id": self._thread.thread_id,
                "hwnd": hwnd,
                "window_rect": list(self._thread.window_rect(hwnd) or []) or None,
                "is_hung": self._thread.is_hung(hwnd),
                "pump_count": self._thread.pump_count,
                "dispatch_count": self._thread.dispatch_count,
            }

        try:
            return self._thread.submit(_probe, timeout=5.0)
        except Exception as exc:
            return {"sdk_thread_alive": True, "probe_error": repr(exc)}

    # ------------------------------------------------------------------
    # Telemetry and safety
    # ------------------------------------------------------------------
    def get_temperature_c(self) -> float:
        self._require_ready()
        t = float(self._call(self._lib.Get_SLMTemp))
        if t > self.temp_warn_c:
            log.warning("SLM temperature %.2f C exceeds warn limit %.1f C", t, self.temp_warn_c)
        return t

    def get_coverglass_v(self) -> float:
        self._require_ready()
        return float(self._call(self._lib.Get_SLMVCom))

    def set_coverglass_v(self, volts: float):
        """Coverglass is managed by the Blink controller; Python writes are disabled."""
        raise SafetyLockError(
            "Coverglass voltage is managed by the Blink controller "
            "(auto-adjust + hold). Python changes are disabled."
        )

    def poll_coverglass(self) -> dict:
        v = self.get_coverglass_v()
        if not self.coverglass_locked and v >= self.coverglass_threshold_v:
            self.coverglass_locked = True
            log.info("coverglass reached %.3f V — LOCKED (threshold %.3f V)",
                     v, self.coverglass_threshold_v)
        return {"voltage_v": v, "locked": self.coverglass_locked}

    def _check_coverglass_lock(self):
        if self.coverglass_locked:
            raise SafetyLockError(
                "coverglass voltage is locked at threshold; changing it can damage "
                "the SLM and is not permitted"
            )

    def status(self) -> dict:
        s = {
            "state": self.state.value,
            "lut": self.lut_file.name,
            "wfc": self.wfc_file.name,
            "channel": self.channel,
            "driver": "native Blink_C_wrapper ctypes (dedicated SDK thread + message pump)",
            "dll": str(self._dll_path) if self._dll_path else None,
            "coverglass": "managed by Blink controller unless explicitly queried/set",
            "connect_report": self._connect_report,
            "last_write": self._last_write_report,
        }
        if self._lib is not None and self.state is not DeviceState.DISCONNECTED:
            try:
                def _probe():
                    # Coverglass bias and temperature are read-only here, but they
                    # belong in status: an under-biased panel still accepts every
                    # write and still reports healthy, it just barely modulates.
                    return {
                        "slm_found": int(self._lib.Get_SLMFound()),
                        "com_found": int(self._lib.Get_COMFound()),
                        "shape": [int(self._lib.Get_Height()), int(self._lib.Get_Width())],
                        "depth": int(self._lib.Get_Depth()),
                        "coverglass_v": float(self._lib.Get_SLMVCom()),
                        "temperature_c": float(self._lib.Get_SLMTemp()),
                    }
                s.update(self._call(_probe, timeout=5.0))
            except Exception as exc:
                s["probe_error"] = repr(exc)
            s["window"] = self.window_health()
        return s

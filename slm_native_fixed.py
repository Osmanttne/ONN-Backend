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

This implementation intentionally bypasses slmsuite for the final hardware write.
That removes the ambiguity that was hiding the native Write_image() return code.

It preserves the public interface used by the current ONN backend:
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
import time
from typing import Any

import numpy as np

from .base import Device, DeviceState, SafetyLockError

log = logging.getLogger("onn.slm")


class SlmMeadowlark(Device):
    name = "slm"

    DEFAULT_BLINK_ROOT = pathlib.Path(r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI")
    DEFAULT_DLL = DEFAULT_BLINK_ROOT / "settings" / "SDK" / "Blink_C_wrapper.dll"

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

        # sdk_path may be either the SDK directory or the DLL itself.
        self._sdk_path = pathlib.Path(sdk_path) if sdk_path else None
        self._dll_path: pathlib.Path | None = None
        self._dll_dir_handle = None
        self._lib = None
        self._wfc: np.ndarray | None = None
        self._last_write_report: dict[str, Any] | None = None
        self._connect_report: dict[str, Any] = {}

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
            matches = sorted(p.rglob("Blink_C_wrapper.dll"), key=lambda x: x.stat().st_mtime, reverse=True)
            if matches:
                return matches[0].resolve()
            raise FileNotFoundError(f"Blink_C_wrapper.dll not found under sdk_path={p}")

        if self.DEFAULT_DLL.exists():
            return self.DEFAULT_DLL.resolve()

        root = pathlib.Path(r"C:\Program Files\Meadowlark Optics")
        matches = sorted(root.rglob("Blink_C_wrapper.dll"), key=lambda x: x.stat().st_mtime, reverse=True)
        if not matches:
            raise FileNotFoundError(
                "Blink_C_wrapper.dll not found. Expected it under "
                r"C:\Program Files\Meadowlark Optics\Blink 1920 HDMI\settings\SDK"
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
            raise ValueError(f"This installed HDMI SDK path is configured for 8-bit input; got bit_depth={self.bit_depth}")
        if self.channel not in (0, 1, 2):
            raise ValueError("channel must be 0=red, 1=green, or 2=blue")

        self._dll_path = self._resolve_dll_path()
        dll_dir = str(self._dll_path.parent)

        # Keep the DLL directory handle alive for the lifetime of the driver so
        # dependent DLLs remain resolvable on current Python/Windows builds.
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(dll_dir)

        try:
            self._lib = ctypes.CDLL(str(self._dll_path))
            self._configure_ctypes()

            # This exact SDK's Create_SDK has NO arguments and no return value.
            self._lib.Create_SDK()
            time.sleep(max(0.0, self.sdk_settle_s))

            width = int(self._lib.Get_Width())
            height = int(self._lib.Get_Height())
            depth = int(self._lib.Get_Depth())
            slm_found = int(self._lib.Get_SLMFound())
            com_found = int(self._lib.Get_COMFound())

            self._connect_report = {
                "dll_path": str(self._dll_path),
                "width": width,
                "height": height,
                "depth": depth,
                "slm_found": slm_found,
                "com_found": com_found,
                "channel_requested": self.channel,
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
                    "Check HDMI connection, extended-display configuration, and close Blink before Python control."
                )

            # Force the same channel every time. The installed header documents
            # 0=red, 1=green, 2=blue. Red is the safe default for this bench.
            channel_status = self._ok(self._lib.Set_channel(self.channel), f"Set_channel({self.channel})")

            # Load the explicitly configured LUT. The SDK accepts .blt, .LUT, .txt.
            lut_bytes = os.fsencode(str(self.lut_file.resolve()))
            lut_status = self._ok(self._lib.Load_lut(lut_bytes), f"Load_lut({self.lut_file.name})")

            self._connect_report.update({
                "set_channel_status": channel_status,
                "load_lut_status": lut_status,
                "lut_path": str(self.lut_file.resolve()),
            })

            self._load_wfc()
            self.state = DeviceState.READY

            # A native write during connect is intentional: if the display window
            # exists but Write_image is failing, connect should fail immediately
            # instead of letting the HTTP server claim the SLM is ready.
            first = self.blank()
            self._connect_report["initial_blank_write"] = first

            log.info(
                "SLM connected through native Blink SDK: %s, %dx%d, depth=%d, SLMFound=%d, COMFound=%d, LUT=%s",
                self._dll_path,
                width,
                height,
                depth,
                slm_found,
                com_found,
                self.lut_file.name,
            )
            return self

        except Exception:
            # Make connect transactional. A half-created SDK should not remain
            # resident after an error and block the next attempt.
            try:
                if self._lib is not None:
                    self._lib.Delete_SDK()
            except Exception:
                pass
            self._lib = None
            if self._dll_dir_handle is not None:
                try:
                    self._dll_dir_handle.close()
                except Exception:
                    pass
                self._dll_dir_handle = None
            self.state = DeviceState.DISCONNECTED
            raise

    def disconnect(self):
        if self._lib is not None:
            try:
                if self.state is not DeviceState.DISCONNECTED:
                    try:
                        self.blank()
                    except Exception as exc:
                        log.warning("SLM blank during disconnect failed: %r", exc)
            finally:
                try:
                    self._lib.Delete_SDK()
                finally:
                    self._lib = None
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
        if lut_file is not None:
            path = pathlib.Path(lut_file)
        else:
            path = self.lut_file
        if not path.exists():
            raise FileNotFoundError(path)
        status = self._ok(self._lib.Load_lut(os.fsencode(str(path.resolve()))), f"Load_lut({path.name})")
        self.lut_file = path
        return {"status": status, "lut_path": str(path.resolve()), "lut": path.name}

    def set_channel(self, channel: int) -> dict:
        self._require_ready()
        channel = int(channel)
        if channel not in (0, 1, 2):
            raise ValueError("channel must be 0=red, 1=green, or 2=blue")
        status = self._ok(self._lib.Set_channel(channel), f"Set_channel({channel})")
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

    def write(self, phase: np.ndarray, *, apply_wfc: bool = True, settle: bool = False) -> dict:
        """Write a native 8-bit (1152,1920) grayscale image and CHECK Write_image status."""
        self._require_ready()
        frame = self._prepare_gray_frame(phase, apply_wfc=apply_wfc)
        ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        status = int(self._lib.Write_image(ptr, 1))
        self._ok(status, "Write_image(gray8)")
        if settle:
            time.sleep(max(0.0, self.write_settle_s))

        report = {
            "native_status": status,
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

    def write_rgb_replicated(self, phase: np.ndarray, *, apply_wfc: bool = True, settle: bool = False) -> dict:
        """Diagnostic RGB path recommended by the installed Meadowlark header.

        The header states that RGB input should replicate grayscale into R/G/B and
        pass is_8_bit=0. Normal ONN operation should use write() after the gray path
        is proven; this method exists to isolate HDMI/display-format problems.
        """
        self._require_ready()
        gray = self._prepare_gray_frame(phase, apply_wfc=apply_wfc)
        rgb = np.ascontiguousarray(np.repeat(gray[:, :, None], 3, axis=2), dtype=np.uint8)
        ptr = rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        status = int(self._lib.Write_image(ptr, 0))
        self._ok(status, "Write_image(RGB replicated)")
        if settle:
            time.sleep(max(0.0, self.write_settle_s))

        report = {
            "native_status": status,
            "mode": "rgb_replicated",
            "shape": [int(v) for v in rgb.shape],
            "dtype": str(rgb.dtype),
            "min": int(gray.min()),
            "max": int(gray.max()),
            "unique_count": int(np.unique(gray).size),
            "apply_wfc": bool(apply_wfc),
            "sha256": hashlib.sha256(rgb.tobytes(order="C")).hexdigest(),
        }
        self._last_write_report = report
        return report

    def blank(self):
        return self.write(
            np.zeros((self.resolution[1], self.resolution[0]), dtype=np.uint8),
            apply_wfc=True,
            settle=False,
        )

    # ------------------------------------------------------------------
    # Telemetry and safety
    # ------------------------------------------------------------------
    def get_temperature_c(self) -> float:
        self._require_ready()
        t = float(self._lib.Get_SLMTemp())
        if t > self.temp_warn_c:
            log.warning("SLM temperature %.2f C exceeds warn limit %.1f C", t, self.temp_warn_c)
        return t

    def get_coverglass_v(self) -> float:
        self._require_ready()
        return float(self._lib.Get_SLMVCom())

    def set_coverglass_v(self, volts: float):
        """Retain the existing hard lockout behavior."""
        self._check_coverglass_lock()
        volts = float(volts)
        if volts >= self.coverglass_threshold_v:
            raise SafetyLockError(
                f"refusing to set coverglass to {volts} V >= threshold {self.coverglass_threshold_v} V"
            )
        self._require_ready()
        status = self._ok(self._lib.Set_SLMVCom(ctypes.c_float(volts)), f"Set_SLMVCom({volts})")
        return {"status": status, "voltage_v": volts}

    def poll_coverglass(self) -> dict:
        v = self.get_coverglass_v()
        if not self.coverglass_locked and v >= self.coverglass_threshold_v:
            self.coverglass_locked = True
            log.info(
                "coverglass reached %.3f V — LOCKED (threshold %.3f V)",
                v,
                self.coverglass_threshold_v,
            )
        return {"voltage_v": v, "locked": self.coverglass_locked}

    def _check_coverglass_lock(self):
        if self.coverglass_locked:
            raise SafetyLockError(
                "coverglass voltage is locked at threshold; changing it can damage the SLM and is not permitted"
            )

    def status(self) -> dict:
        s = {
            "state": self.state.value,
            "lut": self.lut_file.name,
            "wfc": self.wfc_file.name,
            "channel": self.channel,
            "driver": "native Blink_C_wrapper ctypes",
            "dll": str(self._dll_path) if self._dll_path else None,
            "coverglass": "managed by Blink controller unless explicitly queried/set",
            "connect_report": self._connect_report,
            "last_write": self._last_write_report,
        }
        if self._lib is not None and self.state is not DeviceState.DISCONNECTED:
            try:
                s.update({
                    "slm_found": int(self._lib.Get_SLMFound()),
                    "com_found": int(self._lib.Get_COMFound()),
                    "shape": [int(self._lib.Get_Height()), int(self._lib.Get_Width())],
                    "depth": int(self._lib.Get_Depth()),
                })
            except Exception as exc:
                s["probe_error"] = repr(exc)
        return s

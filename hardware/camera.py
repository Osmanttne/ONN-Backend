"""FLIR Grasshopper3 GS3-U3-89S6M driver via the Spinnaker SDK (PySpin).

Low-latency revision:
- defaults the Spinnaker stream to NewestOnly
- defaults the host stream buffer count to 3
- exposes the active stream mode/count in status()

These settings are applied after camera Init() and before BeginAcquisition().
They can be overridden in config/onn_nico.yaml under camera:

    stream_buffer_handling_mode: NewestOnly
    stream_buffer_count: 3

"""
from __future__ import annotations

import logging

import numpy as np

from .base import Device, DeviceState

log = logging.getLogger("onn.camera")

try:
    import PySpin
    _HAS_PYSPIN = True
except ImportError:  # pragma: no cover
    _HAS_PYSPIN = False


class CameraFLIR(Device):
    name = "camera"

    def __init__(self, preset: dict | None = None, serial: str | None = None):
        super().__init__()
        if not _HAS_PYSPIN:
            raise ImportError("PySpin (Spinnaker SDK) not installed")
        self.preset = preset or {}
        self.serial = serial
        self._system = None
        self._cam = None
        self._acquiring = False
        self._stream_config = {}

    # -- lifecycle -----------------------------------------------------
    def connect(self):
        self._system = PySpin.System.GetInstance()
        cams = self._system.GetCameras()
        if cams.GetSize() == 0:
            cams.Clear()
            raise RuntimeError("no FLIR cameras found")
        self._cam = (cams.GetBySerial(self.serial) if self.serial else cams.GetByIndex(0))
        cams.Clear()
        self._cam.Init()
        model = self._cam.TLDevice.DeviceModelName.GetValue()
        log.info("connected to %s", model)

        if self.preset:
            self.apply_preset(self.preset)

        # Configure transport-layer buffers before acquisition starts.
        self._stream_config = self.configure_low_latency_stream(
            handling_mode=str(
                self.preset.get("stream_buffer_handling_mode", "NewestOnly")
            ),
            buffer_count=int(self.preset.get("stream_buffer_count", 3)),
        )
        print(
            "        camera stream — "
            f"mode={self._stream_config.get('handling_mode')}, "
            f"buffers={self._stream_config.get('buffer_count_result')}"
        )

        self.state = DeviceState.READY
        return self

    def disconnect(self):
        if self._cam:
            try:
                self.stop()
            finally:
                self._cam.DeInit()
                del self._cam
                self._cam = None
        if self._system:
            self._system.ReleaseInstance()
            self._system = None
        self.state = DeviceState.DISCONNECTED

    # -- stream configuration -----------------------------------------
    def configure_low_latency_stream(
        self,
        *,
        handling_mode: str = "NewestOnly",
        buffer_count: int = 3,
    ) -> dict:
        """Configure Spinnaker's host-side stream for low-latency reads.

        Must be called while acquisition is stopped. If acquisition is already
        active, it is stopped, the nodes are changed, and acquisition is resumed.
        """
        if self._cam is None:
            raise RuntimeError("camera is not connected")

        was_acquiring = self._acquiring
        if was_acquiring:
            self.stop()

        report = {
            "requested_handling_mode": str(handling_mode),
            "requested_buffer_count": int(buffer_count),
            "handling_mode": None,
            "buffer_count_mode": None,
            "buffer_count_manual": None,
            "buffer_count_result": None,
            "applied": [],
            "skipped": [],
        }

        try:
            stream_map = self._cam.GetTLStreamNodeMap()

            # 1) Latest completed frame only: avoids walking an old-frame queue.
            try:
                node = PySpin.CEnumerationPtr(
                    stream_map.GetNode("StreamBufferHandlingMode")
                )
                if not PySpin.IsReadable(node) or not PySpin.IsWritable(node):
                    raise RuntimeError("StreamBufferHandlingMode is not writable")
                entry = node.GetEntryByName(str(handling_mode))
                if not PySpin.IsReadable(entry):
                    raise RuntimeError(
                        f"stream mode {handling_mode!r} is unavailable"
                    )
                node.SetIntValue(entry.GetValue())
                current = node.GetCurrentEntry()
                report["handling_mode"] = (
                    str(current.GetSymbolic()) if PySpin.IsReadable(current) else str(handling_mode)
                )
                report["applied"].append("StreamBufferHandlingMode")
            except Exception as exc:
                report["skipped"].append(
                    f"StreamBufferHandlingMode ({type(exc).__name__}: {exc})"
                )

            # 2) Manual buffer count. Three is a conservative low-latency value
            # for NewestOnly on USB3 while retaining enough buffers for streaming.
            try:
                mode_node = PySpin.CEnumerationPtr(
                    stream_map.GetNode("StreamBufferCountMode")
                )
                if PySpin.IsReadable(mode_node) and PySpin.IsWritable(mode_node):
                    manual = mode_node.GetEntryByName("Manual")
                    if PySpin.IsReadable(manual):
                        mode_node.SetIntValue(manual.GetValue())
                        current = mode_node.GetCurrentEntry()
                        report["buffer_count_mode"] = (
                            str(current.GetSymbolic())
                            if PySpin.IsReadable(current)
                            else "Manual"
                        )
                        report["applied"].append("StreamBufferCountMode")

                count_node = PySpin.CIntegerPtr(
                    stream_map.GetNode("StreamBufferCountManual")
                )
                if not PySpin.IsReadable(count_node) or not PySpin.IsWritable(count_node):
                    raise RuntimeError("StreamBufferCountManual is not writable")
                requested = int(buffer_count)
                value = max(int(count_node.GetMin()), min(requested, int(count_node.GetMax())))
                count_node.SetValue(value)
                report["buffer_count_manual"] = int(count_node.GetValue())
                report["applied"].append("StreamBufferCountManual")
            except Exception as exc:
                report["skipped"].append(
                    f"StreamBufferCountManual ({type(exc).__name__}: {exc})"
                )

            try:
                result_node = PySpin.CIntegerPtr(
                    stream_map.GetNode("StreamBufferCountResult")
                )
                if PySpin.IsReadable(result_node):
                    report["buffer_count_result"] = int(result_node.GetValue())
            except Exception:
                pass

            # Some cameras calculate StreamBufferCountResult only when acquisition
            # starts, so fall back to the manual value for the startup print/status.
            if report["buffer_count_result"] is None:
                report["buffer_count_result"] = report["buffer_count_manual"]

        finally:
            if was_acquiring:
                self.start()

        return report

    # -- the efficiency feature ---------------------------------------
    def apply_preset(self, preset: dict):
        """Push the full parameter set from the profile in one shot.

        Every node is set best-effort: GenICam trees differ between camera
        models/firmware, so an absent or read-only node is skipped and
        reported rather than aborting the whole preset.
        """
        c = self._cam
        applied, skipped = [], []

        def attempt(label, fn):
            try:
                fn()
                applied.append(label)
            except Exception as e:
                skipped.append(f"{label} ({type(e).__name__})")

        def enum_set(node, value):
            getattr(c, node).SetValue(getattr(PySpin, f"{node}_{value}"))

        attempt("AcquisitionMode", lambda: enum_set(
            "AcquisitionMode", preset.get("acquisition_mode", "Continuous")))
        attempt("ExposureAuto", lambda: enum_set(
            "ExposureAuto", preset.get("exposure_auto", "Off")))
        if preset.get("exposure_auto", "Off") == "Off" and "exposure_time_us" in preset:
            attempt("ExposureTime", lambda: c.ExposureTime.SetValue(
                float(preset["exposure_time_us"])))
        attempt("GainAuto", lambda: enum_set(
            "GainAuto", preset.get("gain_auto", "Off")))
        if preset.get("gain_auto", "Off") == "Off" and "gain_db" in preset:
            attempt("Gain", lambda: c.Gain.SetValue(float(preset["gain_db"])))
        if "gamma" in preset:
            attempt("GammaEnable", lambda: c.GammaEnable.SetValue(True))
            attempt("Gamma", lambda: c.Gamma.SetValue(float(preset["gamma"])))
        if "black_level_pct" in preset:
            attempt("BlackLevel", lambda: c.BlackLevel.SetValue(
                float(preset["black_level_pct"])))
        if "acquisition_frame_rate_hz" in preset:
            attempt("AcqFrameRateEnable",
                    lambda: c.AcquisitionFrameRateEnable.SetValue(True))
            attempt("AcquisitionFrameRate", lambda: c.AcquisitionFrameRate.SetValue(
                float(preset["acquisition_frame_rate_hz"])))
        if "device_link_throughput_limit" in preset:
            attempt("DeviceLinkThroughputLimit",
                    lambda: c.DeviceLinkThroughputLimit.SetValue(
                        int(preset["device_link_throughput_limit"])))

        log.info("camera preset: %d applied, %d skipped%s",
                 len(applied), len(skipped),
                 f" [{', '.join(skipped)}]" if skipped else "")
        if skipped:
            print(f"        camera preset note — skipped: {', '.join(skipped)}")

    # -- acquisition ---------------------------------------------------
    def start(self):
        if not self._acquiring:
            self._cam.BeginAcquisition()
            self._acquiring = True
            self.state = DeviceState.RUNNING

    def stop(self):
        if self._acquiring:
            self._cam.EndAcquisition()
            self._acquiring = False
            self.state = DeviceState.READY

    def grab(self, timeout_ms: int = 2000) -> np.ndarray:
        """Return the latest available frame as a numpy array.

        With StreamBufferHandlingMode=NewestOnly, GetNextImage() returns the
        newest completed host buffer instead of walking the oldest-frame queue.
        """
        self._require_ready()
        self.start()
        img = self._cam.GetNextImage(timeout_ms)
        try:
            if img.IsIncomplete():
                raise RuntimeError(f"incomplete image: {img.GetImageStatus()}")
            arr = img.GetNDArray().copy()
        finally:
            img.Release()
        return arr

    def grab_mean(self, n: int = 1, timeout_ms: int = 2000) -> np.ndarray:
        """Average n frames — the noise-reduction knob for the forward pass."""
        frames = [self.grab(timeout_ms).astype(np.float64) for _ in range(max(1, n))]
        return np.mean(frames, axis=0)

    def status(self) -> dict:
        """Best-effort status including active stream-buffer configuration."""
        s = {
            "state": self.state.value,
            "acquiring": self._acquiring,
            "stream": dict(self._stream_config),
        }
        if self._cam:
            for key, read in (
                ("model", lambda: self._cam.TLDevice.DeviceModelName.GetValue()),
                ("fps", lambda: float(self._cam.AcquisitionFrameRate.GetValue())),
                ("exposure_us", lambda: float(self._cam.ExposureTime.GetValue())),
            ):
                try:
                    s[key] = read()
                except Exception:
                    pass
        return s

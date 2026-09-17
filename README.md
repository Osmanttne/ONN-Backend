# ONN Bench Backend

Notebook-first backend for the unified ONN control project (Pégard Lab).
Core contract: temporal input matrix X (T, h, w) -> DMD -> optics -> camera -> prediction matrix Y (T, gh, gw).

## Layout
- `onn_backend.ipynb` — run this; drives everything, ships pre-executed in sim mode
- `hardware/` — device classes: `laser.py` (OBIS/SCPI), `dmd.py` (ViALUX/ALP4lib), `slm.py` (Meadowlark/slmsuite, coverglass lockout), `camera.py` (FLIR/PySpin), `simulators.py` (no-hardware twins)
- `onn/` — `patterns.py` (named DMD/SLM patterns), `forward.py` (ONNForward: X -> Y, save_result)
- `config/onn_nico.yaml` — bench profile; TODO markers = fill from onn-nico-parameters
- `data/` — saved runs (.npz: X, Y, timestamps, frames, metadata)

## Quick start (any machine, no hardware)
pip install numpy matplotlib pyyaml pillow jupyter
jupyter notebook onn_backend.ipynb   # SIM = True at the top

## Bench PC
Install pyserial + ALP4lib + slmsuite + PySpin (vendor SDKs required),
fill in config TODOs, set SIM = False, run top to bottom.
# ONN-Backend

## The SLM is an HDMI SLM — its monitor IS the panel

The Meadowlark 1920x1152 is driven over HDMI. `Create_SDK()` opens a Win32/SFML
window ("hdmidisplay") on the SLM's display, and whatever Windows composites
onto that display is the phase pattern the liquid crystal sees. Nothing else
about the bench works this way — laser, DMD and camera are serial/USB and do not
care about the desktop.

Consequences worth knowing before debugging the SLM:

- **The owning thread must keep pumping its message queue.** A window whose
  thread stops pumping is declared unresponsive by Windows after ~5 s, and DWM
  covers it with a "Ghost" window — freezing the panel while the SDK still
  reports success. `hardware/slm.py` runs the SDK on a dedicated thread that
  pumps continuously; that is why it owns a thread.
- **Nothing may cover the SLM display.** The driver pins its window topmost
  (`force_topmost=True`). Do not run the Meadowlark Blink GUI at the same time
  as `onn_server.py` — both want to own the panel.
- **Keep the Windows session unlocked and physically attached.** Locking the
  session, or a remote-desktop tool that reconfigures the displays, can take the
  SLM monitor away underneath a running server. Long unattended runs from the
  cluster should keep the console session alive.
- **Do not trust the SDK return codes.** This DLL build returns 0 from
  `Write_image()` and sometimes from `Load_lut()` even on success. Use
  `slm.verify_last_write()`, or `POST /slm {"verify": true}`, which reads the
  panel back off the display and compares it to the bytes that were sent.

Quick end-to-end check, with the bench server stopped:

    py -3.10 SLM_GHOST_FIX_PROOF.py

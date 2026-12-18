# ONN-Backend: progress and context (start here)

Owner: Oz (Osman Taka), Pégard Lab, UNC. Supervisor: Ray Carpenter.
Style: concise and direct. No em dashes in anything you write.
Last updated: Dec 18 2026 (end of the Track A session).

This file is committed and public. Machine-specific details (addresses,
usernames, server paths, firewall rule names) are in the local, git-excluded
`CLAUDE.md` next to it, which imports this file so Claude Code loads both.
Update this file at the end of every session.

## What this repo is
Python backend for an optical neural network (ONN) bench. One process on this
bench PC owns every instrument and serves a forward pass over HTTP:
temporal input X (T, h, w) -> DMD -> optics -> camera -> pooled prediction Y (T, gh, gw).
Training (Physics-Aware Training) runs on the A100 box and calls this PC over a
direct Ethernet cable. Goal of the science: predict primate cursor position
from neural spike data, optically.

## How Oz works (follow this)
- Oz commits and pushes himself. Claude edits the working tree, gives the exact
  git commands, and checks the result (e.g. that no secret is staged). Never
  commit or push unless Oz explicitly asks Claude to.
- Oz often pastes commands from a phone: smart quotes and joined lines break
  them. Give commands without quotes where possible, one command per block,
  and keep lines short. For files, serve or upload them rather than heredocs.
- Show a full list of changes after any implementation work.

## Machine and environment
- Windows 11, repo at `C:\Users\ONN_PC\Desktop\ONN-Backend\`. Shell: PowerShell.
  No admin in Claude's shell: admin changes go through a script launched with
  `Start-Process powershell -Verb RunAs` (Oz approves the UAC prompt).
- Always run Python as `py -3.10`. Do not upgrade Python.
- numpy must stay < 2 (1.26.4 installed `--user`) because PySpin needs it.
  opencv-python 5.x wants numpy >= 2; if opencv breaks, the fix is
  `py -3.10 -m pip install --user "opencv-python==4.9.0.80"`. Never upgrade numpy.
- Vendor SDKs: ALP-4.3 (`C:\Program Files\ALP-4.3\ALP-4.3 API\x64\alp4395.dll`),
  Meadowlark Blink SDK via slmsuite, Spinnaker/PySpin, pyserial. `requests` installed.
- GPU: NVIDIA RTX 4070 Ti (use it, not the Intel UHD 770, for SLM/Epson HDMI).
- Port 8080 is taken by an unrelated Windows app (`ApplicationWebServer.exe`);
  `monitor_server.py` defaults to 8080, so pick another port if it clashes.

## Network (done Dec 18 2026)
- Direct Ethernet cable, bench PC <-> A100 box. Bench URL from the A100:
  `http://10.0.0.1:8765` (fixed). Measured ~3 ms round trip, ~100 MB/s, bit-exact.
- Bench PC: USB-C hub Ethernet adapter, static 10.0.0.1/24, no gateway
  (internet stays on Wi-Fi). The PC's built-in Ethernet port is used for
  something else; leave it alone.
- A100 host: cable port has a NetworkManager connection, 10.0.0.2/24,
  autoconnect. Change it only through `nmcli`; NetworkManager wipes hand-added
  `ip addr`. Do not touch the A100's campus port. No SSH server on the A100.
- A100 coding happens in a Jupyter server (Docker container). The container
  reaches 10.0.0.1 fine.
- Windows Firewall only lets 10.0.0.2 reach port 8765 (and ping). If Windows
  pops a firewall prompt for python, the answer is Cancel. No rule yet for the
  webcam monitor port. Exact rule names and host details: local `CLAUDE.md`.
- Cloudflare is dead here: campus blocks outbound port 7844 (TCP+UDP), which
  cloudflared needs. Removed from all code paths. Port 443 is open.

## Hardware (current, Dec 2026)
| Device | Model | Interface | Driver |
|---|---|---|---|
| Laser | Coherent OBIS 660-75FP (being replaced by a blue laser, model TBD) | SCPI over serial, Windows shows it on COM3 | `hardware/laser.py` LaserOBIS |
| DMD | ViALUX V-Module, V4395 controller, 1920x1080 | ALP-4.3 DLL | `hardware/dmd.py` DmdViALUX |
| SLM (legacy) | Meadowlark Blink HDMI 1920x1152 | HDMI second display + Blink SDK | `hardware/slm.py` SlmMeadowlark |
| SLM (new) | 3 LCD panels from an Epson Home Cinema 3020 | HDMI + RS-232 to the Epson main board | not written yet (Track B) |
| Camera | FLIR Grasshopper3 GS3-U3-89S6M, 4096x2160 mono | PySpin | `hardware/camera.py` CameraFLIR |

State on Dec 18 2026: Windows saw ONLY the laser (COM3). No DMD, no FLIR camera,
no SLM display (single monitor). So the real-hardware start was not attempted.
`config/onn_nico.yaml` says `laser.port: COM7` but the laser is on COM3: ask Oz
before changing it (pending).

## Code map
- `hardware/base.py`: `Device` base (connect/disconnect/status), `load_profile`, `SafetyLockError`.
- `hardware/*.py`: one class per instrument. Missing SDK -> clean ImportError, not a crash.
- `hardware/simulators.py`: sim twin of every device (`make_sim_bench`). SimSlm now
  matches SlmMeadowlark: `write(..., repeats)` returns a report, `blank(repeats)`,
  `write_sequence`, `load_lut`, `verify_last_write`, `window_health`.
- `onn/forward.py`: `ONNForward` (DMD -> settle -> camera -> pool to grid), `pool_to_grid`.
- `onn/tensor_bitmap.py`: torch/numpy -> DMD binary bitmaps and SLM 8-bit phase (`to_slm_phase`, `tile`).
- `onn/wire.py`: v2 wire format (JSON + base64 .npy; zlib `__ndz__` above 64 kB).
- `onn/remote_api.py`: `HardwareLock`, `Bench` (method allowlist), `Bench.run`.
- `config/onn_nico.yaml`: every tunable number. `/calibrate` rewrites exposure and ROI in it.
- `onn_server.py`: v1 server (frozen, untouched; fallback). Optional auth via ONN_TOKEN env.
- `bench_server.py`: v2 server (Track A), replaces onn_server.py, same port 8765.
- `remote_onn.py`: Ray's v1 client (`RemoteONN`), runs on the A100. Needs numpy + requests.
- `remote_bench.py`: v2 client (`RemoteBench`), runs on the A100. Single file.
- `tests/`: `test_v1_parity.py` (static), `test_remote_bench.py`, `test_remote_onn_compat.py`
  (both SIM ONLY; they refuse to run if /health says not sim).
- `check_bench.py`: per-device bring-up check, e.g. `py -3.10 check_bench.py camera`.
- Local measurement scripts (call the server on 127.0.0.1:8765, send the token):
  `SLM_AUDIT_LOCAL.py`, `SLM_MONITOR.py`, `SLM_RESETTLE_COMPARE.py`,
  `SLM_VISUAL_CHECK.py`, `LASER_POWER_SWEEP.py`. They use `/timing_burst`.
- `monitor_server.py` + `start_monitor.bat`: separate webcam live view (no tunnel now).
- `onn_backend.ipynb`: validation notebook; `SIM = True/False` at the top.

## Track A: DONE (sim-tested, not yet on real hardware)
`bench_server.py` keeps every v1 endpoint with identical formats, implemented
with onn_server.py's own helpers: /status /frame /forward (lists or packed
`X_b64`+zlib, `binary_frames` -> `frames_packed`) /slm (`repeats` default
SLM_WRITE_REPEATS=7, `tile`, `verify`) /slm_lut /exposure (`us`/`slm_frames`/`fps`)
/laser (audited) /timing_burst /metrics /calibrate /upload (needs ONN_UPLOAD_KEY).
`V1_GET`/`V1_POST` constants list them; `tests/test_v1_parity.py` fails if
onn_server.py gains a route bench_server lacks. Run it after any v1 change.
Plus v2: GET /health (open), GET /devices, POST /call (allowlisted methods;
`onn` facade adds set_slm/exposure/timing_burst), POST /run (ships a function
to run next to the hardware). One hardware lock; busy -> HTTP 423 naming the
holder. Token mandatory: ONN_TOKEN env, else `config/.onn_token` (auto-created,
gitignored, never printed). Audit log `data/bench_audit.log` (real peer IP).
Shutdown (laser off, DMD free, SLM blank) on Ctrl+C, Ctrl+Break, console close.
A hard kill (taskkill /F, Task Manager) skips it and can leave the laser on.
Run modes: `py -3.10 bench_server.py [--sim] [--no-laser] [--no-run] [--port N] [--host H]`.

Test recipe (sim, localhost, no hardware):
    py -3.10 tests/test_v1_parity.py
    py -3.10 bench_server.py --sim --host 127.0.0.1 --port 8799     (background)
    py -3.10 tests/test_remote_bench.py
    py -3.10 tests/test_remote_onn_compat.py
Results Dec 18: parity OK, 23/23, 22/22.

A100 side (done): `remote_onn.py` and `remote_bench.py` uploaded to the Jupyter
notebook folder; token in `onn_token.txt` there (created via New Text File;
getpass boxes do not show in that Jupyter). Verified from Jupyter against the
sim server on 10.0.0.1:8765: status, forward, metrics all OK.
Client usage:
    token = open("onn_token.txt").read().strip()
    onn = RemoteONN("http://10.0.0.1:8765", token=token)

## Git state
- Branch `fix/slm-hdmi-ghost-window`, pushed to GitHub (Osmanttne/ONN-Backend,
  public). `main` untouched and behind (GitHub main also has a README commit
  not merged locally). Merge to main is Oz's call.
- Commits this session: `4e4a8ab` freeze v1 + .gitignore, `9213c67` Track A +
  drop Cloudflare. `.gitignore` covers secrets (`config/.onn_token`,
  `.upload_key`), `data/`, pycache, checkpoints, logs, and the Meadowlark
  copyrighted header + two debug zips.
- `data/run_sim.npz` was pushed to GitHub main before this session; it stays in
  history (sim output, judged harmless).

## Next steps (in order)
1. Ask Oz: is the bench disassembled for the Epson rebuild, or should the DMD,
   camera and Meadowlark be plugged in? Is the Epson board replacing the
   Meadowlark or will both be connected?
2. Fix `laser.port` COM7 -> COM3 in the yaml if Oz agrees.
3. First real-hardware start (needs Oz's go-ahead, rule 2): close Coherent
   Connection, SpinView, Blink GUI, any kernel holding devices; run
   `py -3.10 bench_server.py --no-laser`; Oz checks `onn.status()` from Jupyter;
   laser emission only when Oz confirms. Expect SNR near the Jul reference (~69).
4. Tell Ray: `bench_url = http://10.0.0.1:8765` + token file. Nothing else changes for him.
5. Optional: firewall rule for the webcam monitor port from 10.0.0.2 (UAC).
6. Track B (needs no board): `hardware/epson_board.py` (ESC/VP21 over RS-232:
   SLM-safe profile turning off all processing, verify) and
   `hardware/slm_epson.py` (borderless window on the Epson HDMI display,
   `write_layers(L1, L2, L3)` packed into R/G/B, per-layer LUT/flip/settle),
   both with sim twins, REMOTE_METHODS, settings from the yaml, and wired into
   bench_server + tests.
7. Hardware to get for Track B/D: USB to RS-232 (DB9) adapter, FTDI-based;
   HDMI from the 4070 Ti to the board. Then NVIDIA Control Panel for that
   display: Output color format RGB, Output dynamic range Full, 8 bpc,
   1920x1080@60; Windows scaling 100%, HDR off, night light off, no ICC profile.

## Hard rules
1. One owner. Only one process may hold the instruments. Before starting a
   server or touching `hardware/`, make sure no other server, notebook kernel,
   or vendor GUI (Coherent Connection, EasyProj, Blink, SpinView) is running.
   Coherent Connection autostarts and locks the laser COM port.
2. Ask Oz before running anything that turns on laser emission, moves the DMD,
   writes the SLM, or power-cycles hardware. Prefer `--sim` and `SIM = True` first.
3. Never raise or bypass `max_power_mw`, never override the laser's hardware
   interlock or key, never disable the SLM coverglass lockout.
4. The tests under `tests/` that start devices are sim-only (they fire the
   laser); they refuse to run against real hardware. Keep it that way.
5. Never print, log or commit `config/.onn_token`. Never commit anything under `data/`.
6. Epson board: control it only through HDMI and its RS-232 port. Never flash
   firmware through its service USB port.
7. Do not reformat or restructure working files. Make the smallest change that
   does the job; keep device logic in `.py` modules, not notebook cells.
   Leave `onn_server.py` untouched unless Oz asks.
8. Do not push to GitHub unless Oz asks. The repo is public: no tokens,
   host/network details, or vendor-copyrighted files in commits (those go in
   the local `CLAUDE.md`).

## Known bench quirks
- DMD controller can wedge; only a power cycle fixes it. A second ViALUX
  controller (V4390) is in the lab with no matching DLL installed.
- Camera returns stale frames after a change; always use `settled_grab`
  (deep flush) rather than a bare `grab()`.
- First ~6 ON/OFF pairs after a cold start are a warm-up transient; discard them.
- SLM liquid crystal needs repeated writes: 7 back-to-back writes per pattern
  (`SLM_WRITE_REPEATS`); exposures should span whole SLM frames (~31 Hz).
- Some camera nodes are skipped on apply (GammaEnable, AcqFrameRateEnable,
  AcquisitionFrameRate raise SpinnakerException); that is expected.
- Kept frames from forward are float64 (grab_mean), not uint8.
- Reference metric (Jul 2026, Meadowlark setup): ON/OFF contrast 0.314 +/- 0.005, SNR ~69x.

## Where we are going: Epson 3LCD SLM (v2 plan)
### Hardware facts
- Epson main board `H501MA_R2` (H501 = Home Cinema 3020, V11H501020). Panel
  connectors silkscreened RED, GREEN, BLUE. Edge connectors are fans and
  sensors; a coworker is finding the minimum harness that keeps the board on.
- Panels: 0.61" poly-Si TFT, 1920x1080 each, ~7.0 um pitch, with microlens arrays.
  Transmissive twisted-nematic: amplitude and phase are coupled.
- One HDMI frame writes all three panels: R channel -> RED connector panel, etc.
  Oz treats the board as a plain HDMI display until the driver exists.
- Control: RS-232 DB9 with Epson ESC/VP21 (9600 8N1, each command answered with ":").
  A bare board has no buttons/remote, so RS-232 is likely the only way to turn
  processing and on-screen messages off.
- Optical layout: the three panels sit side by side in a 3D-printed mount and are
  used IN SERIES: panel 1 -> mirror -> panel 2 -> mirror -> panel 3. That is a
  3-layer diffractive network. Each mirror bounce flips the beam, and the beam
  crosses each panel at an angle.
- Laser is moving to blue (model TBD). Blue panel's coating matches; the other two reflect more.

### Things that silently corrupt panel data
- GPU HDMI output must be RGB 4:4:4 full range (YCbCr 4:2:2 mixes neighbor
  pixels; limited range squashes 0-255 to 16-235).
- Turn off all Epson processing: keystone (incl. auto), overscan, gamma/color
  adjustments, sharpness/detail, noise reduction, frame interpolation, auto iris, 3D detect.
- The board's own OSD / "no signal" screens would land in the light path.
- Windows display for the board: no scaling, HDR, night light or ICC profile.

### Tracks
| Track | Work | Needs board | Status |
|---|---|---|---|
| A | Remote layer: /call, /run, lock, mandatory token, audit | No | Done, sim-tested; real hardware pending |
| B | `hardware/epson_board.py` + `hardware/slm_epson.py` + sim twins | No | Next |
| C | 3-layer folded digital twin in PyTorch (scalar first, Jones-matrix ready) | No | Planned |
| D | Board bring-up, pixel identity test, per-panel polarization/LUT at operating angle, latency/flicker | Yes | Waiting on board |
| E | Layer-to-layer registration + PAT on the cascade; new ON/OFF baseline | Yes | Later |

New drivers must: subclass `Device`, declare `REMOTE_METHODS`, keep safety
checks inside the driver, have a sim twin with the same interface, read all
settings from the yaml, and be added to bench_server + the tests.

### Open questions (do not guess; ask Oz)
- Is the Epson board replacing the Meadowlark, or will both be connected?
- Is the bench currently disassembled (DMD/camera/SLM not detected on Dec 18)?
- Blue laser model and wavelength; does it replace the OBIS or run alongside it?
- Is the DMD still the input encoder?
- Polarizers between passes, or model each panel as a Jones matrix?
- Are the panel flex cables original length or extended?
- Which board channel (R/G/B) is layer 1, 2, 3 in the beam path?

## People
- Ray Carpenter: supervisor. His notebook `BCI_ONN_Bench_Master_Lab.ipynb` wraps
  `remote_onn.py` (RemoteBench/SimBench adapters) and calls `status()`,
  `metrics()`, full-frame `forward()` (packed X_b64), `set_slm()`, `laser()`,
  `calibrate()`. His `bench_url` should be `http://10.0.0.1:8765` with the token.
  Any endpoint change must stay compatible with `remote_onn.py`
  (`tests/test_remote_onn_compat.py` covers it).
- Coworker on the Epson board harness (name not recorded).

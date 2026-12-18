Help me verify whether we have total optical control of the phase SLM on our optical-neural-network bench, as seen by the camera. Work on this PC in C:\Users\ONN_PC\Desktop\ONN-Backend.

SETUP (don't re-derive)
- Hardware server: `py -3.10 onn_server.py` (port 8765) owns the OBIS 660 nm laser (COM7), the ALP DMD, the Meadowlark Blink HDMI SLM (DISPLAY5 at x=1920, 1920x1152, 31 Hz) and the FLIR Grasshopper3 camera. If it isn't running, start it detached. SpinView, Coherent Connection and the Blink GUI each lock a device: if one is open, tell me and ask before closing it.
- Optics: DMD -> lens -> free space -> lens -> beam-splitter cube -> reflective SLM -> cube -> camera. There is no lens after the SLM.
- Before any measurement, pin the camera: POST http://127.0.0.1:8765/exposure {"us": 103.71208190917969, "fps": 12}. The server switches the laser on at 10 mW at startup; turn emission off until a test needs it. Test power is 12 mW, never above 15 mW. The bench is enclosed and I authorise laser use up to 15 mW.

WHAT WE KNOW
- Software delivery is proven. /slm with "verify": true reads the SLM display back and it matches pixel-exact (interior; a 16-px border is ignored). Every write is sent 7x rapidly.
- The optical effect is the problem. The DMD changes the camera image hugely (max|t| > 1000), but SLM gratings barely register. A full-depth blazed grating moved the image only ~1 DN RMS, so roughly 95% of the camera's light isn't SLM-modulated. Suspects: stray light (cube face, SLM cover glass, DMD) or the wrong polarization at the SLM. I may have changed the optics since then.

DO THIS, IN ORDER, AND REPORT THE NUMBERS AFTER EACH STEP
1. Health: GET /status. All four devices ready, no laser faults, SLM window not hung. Pin 12 fps. Laser off.
2. Delivery: write flat, a grey-128 grating and a grey-254 grating via /slm with verify. Pass: match_fraction 1.0 and max_abs_diff 0.
3. Visibility: run `py -3.10 SLM_VISUAL_CHECK.py` and show me the saved PNG. Pass: the blazed grating changes the image by >= 5 DN RMS, with a clearly structured difference map. When broken it was ~1 DN.
4. Specificity: run `py -3.10 SLM_AUDIT_LOCAL.py`. Pass: the RESULT line says the SLM is modulating the light (best grating >= 3x the control floor, max|t| > 2x the controls, grey 128 beats grey 254).
5. Stability: run `py -3.10 SLM_MONITOR.py 20` (about 17 min), or the audit 3 times about 10 min apart. Pass: the effect stays on throughout. Single monitor rounds are noisy (4 pairs), so judge the trend.
6. Verdict: TOTAL CONTROL only if steps 2-5 all pass. Otherwise, say which step failed and which physical check comes next: the card test (block the beam between the cube and the SLM: does the image survive?) or a polarizer / half-wave plate before the cube, aligned to the SLM's LC axis.

RULES
- Don't change the optics, Windows settings, or the notebook's pass criteria. Don't type my Jupyter password. Don't commit or push to git.
- When finished, blank the SLM, turn the laser off, and confirm both.
- Only if everything passes: tell me, and I'll log into the A100 JupyterLab so you can run BCI_ONN_V1_FAST.ipynb (Settings with my new Cloudflare URL -> Loader -> Stages 1-3 -> V1 split -> Test 1 -> Test 2). Ask me before starting the PATs.

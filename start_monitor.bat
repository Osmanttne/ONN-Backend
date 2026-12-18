@echo off
REM ============================================================
REM  ONN Bench Monitor - one-click launcher
REM  Starts the webcam stream. No tunnel: from the A100 open
REM  http://10.0.0.1:%PORT% over the direct Ethernet link.
REM ============================================================
setlocal

REM --- edit these two lines if needed ---
set CAMERA=0
set PORT=8080
REM --------------------------------------

echo Starting ONN bench monitor on camera %CAMERA%, port %PORT% ...
start "ONN Monitor Server" py monitor_server.py --camera %CAMERA% --port %PORT%

echo.
echo Local view:   http://localhost:%PORT%
echo From the A100: http://10.0.0.1:%PORT%  (needs the Windows Firewall rule for port %PORT%)
echo Close the "ONN Monitor Server" window to stop the monitor.
echo (If the feed is the wrong camera, edit CAMERA=0 in this file to 1, 2, ...)
timeout /t 6 /nobreak >nul

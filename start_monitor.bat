@echo off
REM ============================================================
REM  ONN Bench Monitor - one-click launcher
REM  Starts the camera stream AND its own cloudflare tunnel,
REM  then prints the public URL to share.
REM ============================================================
setlocal

REM --- edit these two lines if needed ---
set CAMERA=0
set PORT=8080
REM --------------------------------------

echo Starting ONN bench monitor on camera %CAMERA%, port %PORT% ...
start "ONN Monitor Server" py monitor_server.py --camera %CAMERA% --port %PORT%

echo Waiting for the camera to warm up...
timeout /t 3 /nobreak >nul

echo.
echo Opening the public tunnel. The shareable https URL will appear
echo in the new window titled "ONN Monitor Tunnel" - copy it to Ray.
echo Keep BOTH windows open. Close them to stop the monitor.
echo.
start "ONN Monitor Tunnel" cloudflared tunnel --url http://127.0.0.1:%PORT%

echo Done. Two windows opened: the camera server and the tunnel.
echo (If the feed is the wrong camera, edit CAMERA=0 in this file to 1, 2, ...)
timeout /t 6 /nobreak >nul

@echo off
setlocal
cd /d "%~dp0"
title DH_M6 push to control room

set "MASTER_IP="
set "MASTER_PORT=8554"
set "MASTER_USER=dashcam"
set "MASTER_PASS="
if exist "master_ip.txt" set /p MASTER_IP=<master_ip.txt

if not "%MASTER_IP%"=="" if not "%MASTER_IP%"=="100.x.y.z" goto have_ip

echo.
echo Enter the master PC Tailscale IP address.
set /p MASTER_IP=Master Tailscale IP: 
if "%MASTER_IP%"=="" (
  echo No IP entered. Exiting.
  pause
  exit /b 1
)

>master_ip.txt echo %MASTER_IP%

:have_ip
if exist "master_pass.txt" set /p MASTER_PASS=<master_pass.txt
if not "%MASTER_PASS%"=="" goto have_pass

echo.
echo Enter the publisher password for user %MASTER_USER%.
set /p MASTER_PASS=Publisher password: 
if "%MASTER_PASS%"=="" (
  echo No password entered. Exiting.
  pause
  exit /b 1
)

>master_pass.txt echo %MASTER_PASS%

:have_pass
set "PUSHING="
for /f %%a in ('powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0check_push.ps1"') do set "PUSHING=%%a"
if "%PUSHING%"=="1" (
  echo A push to the control room is already running. Exiting.
  timeout /t 3 /nobreak >nul
  exit /b 0
)

set "RELAY_URL="
for /l %%i in (1,1,30) do (
  if exist "relay_url.txt" (
    set /p RELAY_URL=<relay_url.txt
    goto have_relay
  )
  timeout /t 1 /nobreak >nul
)
echo The dashboard relay is not ready. Start the dashboard first.
pause
exit /b 1

:have_relay
where ffmpeg >nul 2>&1
if errorlevel 1 (
  set "FF=%LOCALAPPDATA%\Microsoft\WinGet\Packages\yt-dlp.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-N-121583-g4348bde2d2-win64-gpl\bin\ffmpeg.exe"
) else (
  set "FF=ffmpeg"
)

echo Pushing dashcam to rtsp://%MASTER_IP%:%MASTER_PORT%/dashcam
echo Relay source: %RELAY_URL%
echo Keep this window open. Press Ctrl+C to stop.

:loop
"%FF%" -hide_banner -loglevel warning -timeout 5000000 -rtsp_transport tcp -i "%RELAY_URL%" -map 0 -c copy -f rtsp -rtsp_transport tcp "rtsp://%MASTER_USER%:%MASTER_PASS%@%MASTER_IP%:%MASTER_PORT%/dashcam"
echo Push lost. Reconnecting in 3 seconds...
timeout /t 3 /nobreak >nul
goto loop

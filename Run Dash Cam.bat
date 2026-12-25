@echo off
setlocal
cd /d "%~dp0"
title Run Dash Cam

if exist paused.flag del paused.flag >nul 2>&1

powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0keepalive.ps1"

for /l %%i in (1,1,20) do (
  powershell -NoProfile -Command "try { $c=New-Object Net.Sockets.TcpClient; $ok=$c.ConnectAsync('127.0.0.1',8095).Wait(300); $c.Close(); if($ok){exit 0}else{exit 1} } catch { exit 1 }"
  if not errorlevel 1 goto open
  timeout /t 1 /nobreak >nul
)

echo.
echo Dashboard did not start. Check dashboard.log for details.
pause
exit /b 1

:open
start "" "http://127.0.0.1:8095/"
exit /b 0

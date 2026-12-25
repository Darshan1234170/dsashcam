@echo off
setlocal
cd /d "%~dp0"
title DH_M6 Live

if exist paused.flag del paused.flag >nul 2>&1

powershell -NoProfile -WindowStyle Hidden -Command "try { $c=New-Object Net.Sockets.TcpClient; $ok=$c.ConnectAsync('127.0.0.1',8095).Wait(500); $c.Close(); if($ok){ exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
  start "DH_M6 Dashcam Dashboard" "%~dp0start.bat"
  timeout /t 8 /nobreak >nul
)

start "DH_M6 Push to Control Room" "%~dp0push_to_master.bat"
exit /b 0

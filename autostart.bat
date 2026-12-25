@echo off
cd /d "%~dp0"
if exist paused.flag del paused.flag >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0keepalive.ps1"

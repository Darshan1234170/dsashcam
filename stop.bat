@echo off
cd /d "%~dp0"
echo paused>paused.flag

if exist server.pid (
  for /f "usebackq" %%p in ("server.pid") do taskkill /PID %%p /T /F >nul 2>&1
  del server.pid >nul 2>&1
)

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'ffmpeg.exe' -and ($_.CommandLine -match '127\.0\.0\.1:185\d\d' -or $_.CommandLine -like '*/dashcam*')) -or ($_.Name -eq 'mediamtx.exe' -and $_.ExecutablePath -eq '%~dp0mediamtx\mediamtx.exe') -or ($_.Name -eq 'pythonw.exe' -and $_.CommandLine -like '*app.py*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1

echo Dashboard, relay and push stopped.
pause

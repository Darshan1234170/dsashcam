Set sh = CreateObject("WScript.Shell")
sh.Run "cmd /c del ""C:\Users\ACER\dashcam-dashboard\paused.flag""", 0, True
sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""C:\Users\ACER\dashcam-dashboard\keepalive.ps1""", 0, False

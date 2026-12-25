$ErrorActionPreference = "SilentlyContinue"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $dir

if (Test-Path (Join-Path $dir "paused.flag")) { exit 0 }

function Test-Port([int]$Port) {
    try {
        $client = New-Object Net.Sockets.TcpClient
        $ok = $client.ConnectAsync("127.0.0.1", $Port).Wait(500)
        $client.Close()
        return $ok
    } catch { return $false }
}

if (-not (Test-Port 8095)) {
    $pythonw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue).Source
    if (-not $pythonw) {
        $pythonw = "C:\Users\ACER\AppData\Local\Programs\Python\Python313\pythonw.exe"
    }
    Start-Process -FilePath $pythonw -ArgumentList "app.py" -WorkingDirectory $dir -WindowStyle Hidden
    Start-Sleep -Seconds 8
}

$masterIp = ""
$ipFile = Join-Path $dir "master_ip.txt"
if (Test-Path $ipFile) {
    $masterIp = (Get-Content $ipFile -TotalCount 1).Trim()
}
if ($masterIp -and $masterIp -ne "100.x.y.z") {
    $push = Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -eq "ffmpeg.exe" -and $_.CommandLine -and $_.CommandLine.Contains("rtsp://") -and $_.CommandLine.Contains("/dashcam")) -or
        ($_.Name -eq "cmd.exe" -and $_.CommandLine -and $_.CommandLine.Contains("push_to_master.bat"))
    }
    if (-not $push) {
        Start-Process -FilePath "cmd.exe" `
            -ArgumentList '/c "push_to_master.bat >> push.log 2>&1"' `
            -WorkingDirectory $dir -WindowStyle Hidden
    }
}

$ancestors = @()
$currentId = $PID
for ($i = 0; $i -lt 8; $i++) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$currentId"
    if (-not $proc) { break }
    $ancestors += $proc.ProcessId
    if (-not $proc.ParentProcessId -or $proc.ParentProcessId -eq 0) { break }
    $currentId = $proc.ParentProcessId
}

$pushFfmpeg = Get-CimInstance Win32_Process -Filter "Name='ffmpeg.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains("rtsp://") -and $_.CommandLine.Contains("/dashcam")
}
$pushCmd = Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object {
    $ancestors -notcontains $_.ProcessId -and $_.CommandLine -and $_.CommandLine.Contains("push_to_master.bat")
}
if ($pushFfmpeg -or $pushCmd) { "1" } else { "0" }

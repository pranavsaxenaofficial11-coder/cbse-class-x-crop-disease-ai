# Run as Administrator on Machine B (Intel i5-1225U Windows Laptop)
$AppDir = "C:\agri-vision-ai"
$VenvPython = "$AppDir\venv\Scripts\python.exe"
$TaskName = "AgriVisionAIServer"

if (-not (Test-Path $VenvPython)) {
    python -m venv "$AppDir\venv"
    & "$AppDir\venv\Scripts\pip.exe" install --no-cache-dir -r "$AppDir\requirements_cpu.txt"
}

$Action = New-ScheduledTaskAction -Execute $VenvPython `
    -Argument "-m uvicorn app.server:app --host 0.0.0.0 --port 8000 --workers 1" `
    -WorkingDirectory $AppDir

$Trigger = New-ScheduledTaskTrigger -AtStartup
$Principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Principal $Principal -Settings $Settings -Force
Start-ScheduledTask -TaskName $TaskName
Write-Host "Agri-Vision AI Server installed and started on http://0.0.0.0:8000"

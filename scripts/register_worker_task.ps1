# Register the Nitro worker as a Windows scheduled task (run once, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File D:\kmc_rag\scripts\register_worker_task.ps1
# Default: daily at 08:00 (after the server's 07:00 scrape) and 10 minutes after you log on.
# StartWhenAvailable = if the laptop was off at 08:00, it runs as soon as it's back on.
param(
    [string]$Time = "08:00",
    [string]$TaskName = "KMC-RAG worker"
)
$script = Join-Path $PSScriptRoot "worker.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`"" `
    -WorkingDirectory (Split-Path $PSScriptRoot -Parent)
$daily = New-ScheduledTaskTrigger -Daily -At $Time
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$logon.Delay = "PT10M"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -RunOnlyIfNetworkAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($daily, $logon) `
    -Settings $settings -Description "OCR + embed new KMC notices into the server's pgvector DB" -Force | Out-Null
Write-Host "Registered '$TaskName': daily at $Time and 10 min after logon. Run now with:"
Write-Host "  Start-ScheduledTask -TaskName '$TaskName'"

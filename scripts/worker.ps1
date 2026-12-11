# Nitro worker run: OCR + embed everything the server has queued, then exit.
# Registered as a daily task by scripts/register_worker_task.ps1. Logs: data\logs\worker-YYYY-MM-DD.log
$ErrorActionPreference = "Stop"
Set-Location -Path (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path "data\logs" | Out-Null
$log = "data\logs\worker-$(Get-Date -Format yyyy-MM-dd).log"

function Log($msg) { "$(Get-Date -Format s) $msg" | Add-Content -Path $log -Encoding utf8 }

# Surya runs its model in Docker (vLLM): make sure Docker Desktop is up.
$engine = (Select-String -Path ".env" -Pattern '^OCR_ENGINE=(.*)$' -ErrorAction SilentlyContinue).Matches.Groups[1].Value
if ($engine -eq "surya") {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        Log "starting Docker Desktop"
        Start-Process "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
        for ($i = 0; $i -lt 36; $i++) {          # wait up to 6 minutes
            Start-Sleep -Seconds 10
            docker info *> $null
            if ($LASTEXITCODE -eq 0) { break }
        }
        if ($LASTEXITCODE -ne 0) { Log "Docker did not start; giving up"; exit 1 }
    }
}

Log "worker start"
# --once: drain the queue and exit. If the server is unreachable (laptop away
# from home), it exits too; the next run catches up.
& ".\.venv\Scripts\python.exe" -m kmc_rag.cli worker --once *>> $log
Log "worker exit code $LASTEXITCODE"
exit $LASTEXITCODE

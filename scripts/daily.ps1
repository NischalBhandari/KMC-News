# Daily KMC update: scrape new notices, OCR them, embed them.
# Schedule with Task Scheduler (see README). Logs go to data\logs\.
$ErrorActionPreference = "Stop"
Set-Location -Path (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path "data\logs" | Out-Null
$log = "data\logs\run-$(Get-Date -Format yyyy-MM-dd).log"
& ".\.venv\Scripts\python.exe" -m kmc_rag.cli run *>> $log

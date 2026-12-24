# Runs every step in order. A step that already finished is skipped, so it is safe to stop it and start it again.
param(
    [string]$Run = 'main',
    [string]$BareLlm = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Run .\setup.ps1 first' }

function Step([string]$module, [string[]]$options = @(), [string]$done = '') {
    if ($done -and (Test-Path $done)) { return Write-Host "== $module, already done" -ForegroundColor DarkGray }
    Write-Host "== $module" -ForegroundColor Cyan
    & $python -m "aula.$module" @options
    if ($LASTEXITCODE) { throw "aula.$module stopped. Fix it and run this script again: it continues from here." }
}

Step hardware -done artifacts/hardware.json
Step wiki
Step evalset
Step evaluate
Step synthetic
Step dataset -done artifacts/dataset.json
Step train @('--name', $Run)
Step evaluate @('--run', $Run)
Step judge @('--run', $Run)
Step export @('--run', $Run) "artifacts/merged/$Run/exported"
Step served @('--run', $Run) "artifacts/eval/served-$Run.json"
if ($BareLlm) { Step bare @('--run', $Run, '--binary', $BareLlm) }
Step report @('--run', $Run)
$human = "artifacts/eval/human-$Run.jsonl"
if ((Test-Path $human) -and (Get-Content $human).Count -ge 100) { return }
Write-Host "Missing: your labels. Run: .venv\Scripts\python -m aula.label --run $Run   and then this script again." -ForegroundColor Yellow

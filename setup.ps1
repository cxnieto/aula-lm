# Installs everything inside this folder: .venv, tools and the two Ollama models.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$llama = 'b12939'

function Invoke-Step([string]$name, [scriptblock]$command) {
    Write-Host "== $name" -ForegroundColor Cyan
    & $command
    if ($LASTEXITCODE) { throw "$name failed" }
}

foreach ($tool in 'git', 'ollama', 'nvidia-smi', 'py') {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool is not installed or not in PATH" }
}
if (-not (Test-Path .venv)) { Invoke-Step 'Python environment' { py -3.12 -m venv .venv } }
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
Invoke-Step 'pip' { & $python -m pip install -q --upgrade pip }

$works = 'import torch; x = torch.ones(8, device=''cuda'') @ torch.ones(8, device=''cuda''); assert x.item() == 8; print(torch.__version__)'
foreach ($cuda in 'cu130', 'cu128') {
    & $python -c $works 2>$null
    if (-not $LASTEXITCODE) { break }
    Write-Host "== PyTorch for $cuda" -ForegroundColor Cyan
    & $python -m pip install --force-reinstall torch --index-url "https://download.pytorch.org/whl/$cuda"
}
Invoke-Step 'GPU test' { & $python -c $works }
Invoke-Step 'Libraries' { & $python -m pip install -r requirements.txt }
Invoke-Step 'GPU test after the libraries' { & $python -c $works }
Invoke-Step 'Exact versions' { & $python -m pip freeze > requirements.lock.txt }

New-Item -ItemType Directory -Force tools | Out-Null
if (-not (Test-Path tools/llama.cpp)) {
    Invoke-Step 'llama.cpp converter' {
        git clone -q --depth 1 --branch $llama https://github.com/ggml-org/llama.cpp tools/llama.cpp
    }
}
if (-not (Test-Path tools/bin)) {
    $zip = 'tools/llama.zip'
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/$llama/llama-$llama-bin-win-cpu-x64.zip" -OutFile $zip
    Expand-Archive $zip tools/bin
    Remove-Item $zip
}
foreach ($model in (& $python -c 'from aula.common import CONFIG; print(CONFIG[''teacher'']); print(CONFIG[''judge''])')) {
    Invoke-Step "Ollama model $model" { ollama pull $model }
}
Write-Host 'Ready. Next: .\run.ps1' -ForegroundColor Green

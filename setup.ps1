# PowderCast setup for Windows (PowerShell).
# Creates .venv, installs everything, and picks the GPU build of PyTorch if an NVIDIA GPU is present.
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
# Needs Python 3.11+ (3.12 recommended). Install it with:  winget install Python.Python.3.12

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# ---- find a real Python (the Microsoft Store "python" stub doesn't count) ----
$python = $null
$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)
foreach ($c in $candidates) { if (Test-Path $c) { $python = $c; break } }
if (-not $python) {
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) { $python = "py"; $pyArgs = @("-3") }
}
if (-not $python) {
    Write-Host "Python 3.11+ not found. Install it with:  winget install Python.Python.3.12" -ForegroundColor Red
    exit 1
}
if (-not $pyArgs) { $pyArgs = @() }
Write-Host "Using Python: $python"

# ---- virtual environment ----
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating .venv ..."
    & $python @pyArgs -m venv .venv
}
$venvPy = ".venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt

# ---- GPU PyTorch if an NVIDIA card is present ----
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "NVIDIA GPU found - installing CUDA build of PyTorch ..."
    & $venvPy -m pip install --force-reinstall --no-deps torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
} else {
    Write-Host "No NVIDIA GPU found - using the CPU build of PyTorch (training will just be slower)."
}

& $venvPy -c "import torch, sklearn, pandas; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('scikit-learn', sklearn.__version__, '| pandas', pandas.__version__)"
Write-Host ""
Write-Host "Done. Activate the environment with:  .venv\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host "Then see SETUP.md for how to run the pipeline."

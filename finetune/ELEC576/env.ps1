# ELEC576 session setup: activate the precisionview conda env and go to ELEC576_project\finetune,
# the folder all run commands assume.
#
# Usage (the leading dot and space make it apply to THIS window):
#   . C:\Users\fayl\PV_V2_calib\PV_v2\ELEC576_project\finetune\ELEC576\env.ps1
# Or, after the one-time profile line, just type:  pv

$ProjectDir = Split-Path -Parent $PSScriptRoot          # ...\ELEC576_project\finetune

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    $CondaExe = Join-Path $env:USERPROFILE "miniconda3\Scripts\conda.exe"
    (& $CondaExe "shell.powershell" "hook") | Out-String | Invoke-Expression
}
conda activate precisionview
Set-Location $ProjectDir

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
Write-Host "env: $env:CONDA_DEFAULT_ENV" -ForegroundColor Green
Write-Host "folder: $ProjectDir"
Write-Host "python: $py"
if ($env:CONDA_DEFAULT_ENV -ne "precisionview") {
    Write-Host "WARNING: precisionview is not active" -ForegroundColor Yellow
}
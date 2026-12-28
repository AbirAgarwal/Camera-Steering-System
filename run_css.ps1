# Launch the Camera Steering System from its canonical location.
# Usage:  .\run_css.ps1               (live camera)
#         .\run_css.ps1 --simulated   (no camera)
#         .\run_css.ps1 --check       (dependencies and model load)
param([Parameter(ValueFromRemainingArguments = $true)] [string[]] $AppArgs)
$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path (Split-Path -Parent $project) "Steering.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Virtual environment not found: $python" }
Set-Location $project
& $python main.py @AppArgs

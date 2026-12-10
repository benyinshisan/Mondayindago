param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Upstream,
    [Parameter(Mandatory=$true)][string]$Weights,
    [Parameter(Mandatory=$true)][string]$BackendDeps,
    [string]$CoreDeps='',
    [Parameter(Mandatory=$true)][string]$Out,
    [int]$Workers=4
)
$ErrorActionPreference='Stop'
$ProjectRoot=Split-Path $PSScriptRoot -Parent
$Entries=@($BackendDeps,$CoreDeps,$Upstream,(Join-Path $ProjectRoot 'src')) | Where-Object { $_ }
$OldPythonPath=$env:PYTHONPATH
try {
    $env:PYTHONPATH=($Entries -join ';')
    & $Python -X utf8 (Join-Path $PSScriptRoot 'run_pong_feedback.py') --config (Join-Path $ProjectRoot 'experiments/configs/pong_feedback.json') --upstream $Upstream --weights $Weights --out $Out --workers $Workers
    if ($LASTEXITCODE) { throw 'Experiment stopped; inspect logs and partial records before restarting.' }
} finally { $env:PYTHONPATH=$OldPythonPath }

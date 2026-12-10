param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Upstream,
    [Parameter(Mandatory=$true)][string]$Weights,
    [Parameter(Mandatory=$true)][string]$BackendDeps,
    [string]$CoreDeps='',
    [Parameter(Mandatory=$true)][string]$Out,
    [int]$Workers=2,
    [string]$Config=''
)
$ErrorActionPreference='Stop'
$Python=(Get-Command -Name $Python -CommandType Application -ErrorAction Stop).Source
$ProjectRoot=Split-Path $PSScriptRoot -Parent
if (-not $Config) { $Config=Join-Path $ProjectRoot 'experiments/configs/pong_feedback_reproduction.json' }
$Config=(Resolve-Path -LiteralPath $Config).Path
$Upstream=(Resolve-Path -LiteralPath $Upstream).Path
$Weights=(Resolve-Path -LiteralPath $Weights).Path
$BackendDeps=(Resolve-Path -LiteralPath $BackendDeps).Path
if ($CoreDeps) { $CoreDeps=(Resolve-Path -LiteralPath $CoreDeps).Path }
$Out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$Entries=@($BackendDeps,$CoreDeps,$Upstream,(Join-Path $ProjectRoot 'src')) | Where-Object { $_ }
$OldPythonPath=$env:PYTHONPATH
Push-Location -LiteralPath $ProjectRoot
try {
    $env:PYTHONPATH=($Entries -join ';')
    & $Python -X utf8 (Join-Path $PSScriptRoot 'run_pong_feedback.py') --config $Config --upstream $Upstream --weights $Weights --out $Out --workers $Workers
    if ($LASTEXITCODE) { throw 'Experiment stopped; inspect logs and partial records before restarting.' }
} finally { $env:PYTHONPATH=$OldPythonPath; Pop-Location }

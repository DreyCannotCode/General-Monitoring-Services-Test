param(
    [int]$Port = 5000
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

$dashboardUrl = "http://127.0.0.1:$Port/"
Write-Host "Starting dashboard server on port $Port"
Write-Host "Opening: $dashboardUrl"
Write-Host ""

$venvPython = Join-Path $scriptDir ".venv\Scripts\python.exe"

$pythonCmd = if (Test-Path $venvPython) {
    $venvPython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    'python'
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    'py'
} else {
    Write-Error 'Python is not available in PATH. Please install Python or add it to PATH.'
    exit 1
}

$env:PORT = "$Port"
Start-Process $pythonCmd -ArgumentList "app.py" -WorkingDirectory $scriptDir
Start-Process $dashboardUrl
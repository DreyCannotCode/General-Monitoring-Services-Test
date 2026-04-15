param(
    [string]$DataPath = "data/IoT_Failure_Prediction_Mapped.csv",
    [string]$Target = "will_fail_24h",
    [ValidateSet("classification", "regression")]
    [string]$Task = "classification",
    [ValidateSet("random", "time")]
    [string]$SplitMethod = "time",
    [string]$TimeColumn = "",
    [double]$ValSize = 0.1,
    [int]$Epochs = 8,
    [int]$BatchSize = 16,
    [int]$Patience = 2,
    [string]$OutputDir = "models"
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Virtual environment not found at .venv\\Scripts\\python.exe"
    exit 1
}

Set-Location $projectRoot
$argsList = @(
    "-m", "src.train",
    "--data", $DataPath,
    "--target", $Target,
    "--task", $Task,
    "--split-method", $SplitMethod,
    "--val-size", $ValSize,
    "--epochs", $Epochs,
    "--batch-size", $BatchSize,
    "--patience", $Patience,
    "--output-dir", $OutputDir
)

if ($TimeColumn -and $TimeColumn.Trim().Length -gt 0) {
    $argsList += @("--time-column", $TimeColumn)
}

& $pythonExe @argsList
exit $LASTEXITCODE

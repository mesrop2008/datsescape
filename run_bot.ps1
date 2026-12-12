$ErrorActionPreference = "Stop"
$py = "C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Push-Location $PSScriptRoot
try {
    & $py main.py @args
} finally {
    Pop-Location
}

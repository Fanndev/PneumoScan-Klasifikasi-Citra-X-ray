$ErrorActionPreference = 'Stop'
$BackendDirectory = $PSScriptRoot
$PythonExecutable = Join-Path $BackendDirectory '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $PythonExecutable)) {
    Write-Host 'Virtual environment belum ada. Jalankan python -m venv .venv dan install requirements.txt terlebih dahulu.'
    exit 1
}
Push-Location -LiteralPath $BackendDirectory
try { & $PythonExecutable -m uvicorn main:app --host 127.0.0.1 --port 8000 }
finally { Pop-Location }

# Starts the demo: FastAPI backend on :8000 and the Vite frontend on :5173, then runs the smoke test.
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File "December Submission\scripts\demo_up.ps1"
$ErrorActionPreference = "Stop"
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$sub  = Resolve-Path (Join-Path $PSScriptRoot "..")
$logs = Join-Path $sub "work\demo_logs"
New-Item -ItemType Directory -Force $logs | Out-Null

function Test-Port($p) { try { (New-Object Net.Sockets.TcpClient("127.0.0.1", $p)).Close(); $true } catch { $false } }

if (-not (Test-Port 8000)) {
    Write-Host "Starting backend on :8000 ..."
    $b = Start-Process python -ArgumentList "-m","uvicorn","main:app","--host","127.0.0.1","--port","8000" `
         -WorkingDirectory (Join-Path $repo "backend") -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput (Join-Path $logs "backend.out.log") -RedirectStandardError (Join-Path $logs "backend.err.log")
    $b.Id | Out-File -Encoding ascii (Join-Path $logs "backend.pid")
} else { Write-Host "Backend already listening on :8000" }

if (-not (Test-Port 5173)) {
    Write-Host "Starting frontend on :5173 ..."
    $f = Start-Process cmd.exe -ArgumentList "/c","npm run dev -- --host 127.0.0.1 --port 5173 --strictPort" `
         -WorkingDirectory (Join-Path $repo "frontend") -WindowStyle Hidden -PassThru `
         -RedirectStandardOutput (Join-Path $logs "frontend.out.log") -RedirectStandardError (Join-Path $logs "frontend.err.log")
    $f.Id | Out-File -Encoding ascii (Join-Path $logs "frontend.pid")
} else { Write-Host "Frontend already listening on :5173" }

$deadline = (Get-Date).AddSeconds(90)
while (-not ((Test-Port 8000) -and (Test-Port 5173))) {
    if ((Get-Date) -gt $deadline) { throw "Servers did not come up within 90 s - see $logs" }
    Start-Sleep -Milliseconds 500
}
Write-Host "Both servers up. Running smoke test ..."
python (Join-Path $PSScriptRoot "demo_check.py")
if ($LASTEXITCODE -ne 0) { throw "Smoke test FAILED" }
Write-Host "Open http://127.0.0.1:5173  (API docs: http://127.0.0.1:8000/docs)"

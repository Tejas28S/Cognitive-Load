# Stops the demo servers started by demo_up.ps1 (by PID file, then by port as a fallback).
$sub  = Resolve-Path (Join-Path $PSScriptRoot "..")
$logs = Join-Path $sub "work\demo_logs"
foreach ($n in "backend","frontend") {
    $pf = Join-Path $logs "$n.pid"
    if (Test-Path $pf) {
        $procId = [int](Get-Content $pf)
        & taskkill /PID $procId /T /F 2>$null | Out-Null
        Remove-Item $pf -Confirm:$false
        Write-Host "Stopped $n (PID $procId)"
    }
}
foreach ($port in 8000, 5173) {
    $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($x in $c) { & taskkill /PID $x.OwningProcess /T /F 2>$null | Out-Null; Write-Host "Freed port $port" }
}

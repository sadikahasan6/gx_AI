param(
    [string]$ExePath = "zig-out\bin\gx_ai.exe"
)

$ErrorActionPreference = "Stop"

$tmp = Join-Path $env:TEMP "gx_ai_win_test"
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
New-Item -ItemType Directory -Path $tmp | Out-Null

$log = Join-Path $tmp "serve.log"
$history = Join-Path $tmp "history\chat.json"
$port = 18941

$proc = Start-Process -FilePath $ExePath -ArgumentList @(
    "serve", "--host", "127.0.0.1", "--port", $port, "--log", $log, "--history", $history
) -PassThru -WindowStyle Hidden

$ready = $false
for ($i = 0; $i -lt 100; $i++) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 1
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Milliseconds 100
}
if (-not $ready) {
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    throw "server did not become ready"
}

# /metrics check
$m = Invoke-WebRequest -Uri "http://127.0.0.1:$port/metrics" -UseBasicParsing
if ($m.StatusCode -ne 200) { throw "metrics not 200" }
if ($m.Content -notmatch "gx_ai_requests_total") { throw "metrics missing total" }
if ($m.Content -notmatch "gx_ai_requests_by_path") { throw "metrics missing path counts" }
if ($m.Content -notmatch "gx_ai_requests_by_status") { throw "metrics missing status counts" }
if ($m.Headers["Content-Type"] -notmatch "text/plain") { throw "metrics content-type wrong" }

# chat request
$body = '{"model":"gx_ai-local","messages":[{"role":"user","content":"What is gravity?"}]}'
$c = Invoke-WebRequest -Uri "http://127.0.0.1:$port/v1/chat/completions" -Method POST -Body $body -ContentType "application/json" -UseBasicParsing
if ($c.StatusCode -ne 200) { throw "chat not 200" }

# Ctrl+C-style shutdown: taskkill without /F sends a close event to the console.
taskkill /PID $proc.Id | Out-Null
$exited = $proc.WaitForExit(10000)
if (-not $exited) {
    Stop-Process -Id $proc.Id -Force
    throw "server did not shut down"
}

$logData = Get-Content -Raw $log
if ($logData -notmatch "Shutting down server\.") { throw "log missing shutdown line" }
if ($logData -notmatch "Server stopped\.") { throw "log missing stopped line" }
if ($logData -notmatch "GET /health 200") { throw "log missing health request line" }

Write-Host "Windows smoke test passed."
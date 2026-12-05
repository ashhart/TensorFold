$ErrorActionPreference = 'Stop'
$serverLog = Join-Path $PSScriptRoot 'server.log'
$warmLog = Join-Path $PSScriptRoot 'omp-warmup.log'
$omp = Join-Path $env:LOCALAPPDATA 'omp\omp.exe'
$workspace = $PSScriptRoot
$prime = $null

try {
    $readyBy = (Get-Date).AddSeconds(90)
    do {
        try {
            $health = Invoke-RestMethod 'http://127.0.0.1:8080/health' -TimeoutSec 2
            if ($health.model -eq 'inkling-2-mini-prime') { break }
        } catch {}
        if ((Get-Date) -ge $readyBy) { throw 'Inkling did not become ready' }
        Start-Sleep -Milliseconds 500
    } while ($true)

    $logLength = (Get-Item -LiteralPath $serverLog).Length
    $ompArguments = @(
        '--cwd', ('"' + $workspace + '"'),
        '--model=vulkan-tf/inkling-2-mini-prime',
        '--no-session', '--no-title', '--motion=none',
        '"Reply with only OK. Do not use tools."'
    )
    # A console is required for OMP to load the same system prefix as its interactive sessions.
    $prime = Start-Process -FilePath $omp -ArgumentList $ompArguments -WorkingDirectory $workspace -WindowStyle Hidden -PassThru
    $completeBy = (Get-Date).AddSeconds(60)
    $connected = $false
    do {
        $connection = Get-NetTCPConnection -OwningProcess $prime.Id -RemoteAddress '127.0.0.1' -RemotePort 8080 -State Established -ErrorAction SilentlyContinue
        if ($connection) {
            $connected = $true
        } elseif ($connected -and (Get-Item -LiteralPath $serverLog).Length -gt $logLength) {
            $request = Get-Content -LiteralPath $serverLog -Tail 12 | Where-Object { $_ -match '\[REQ\] prompt=\d+ cached=' } | Select-Object -Last 1
            if ($request) {
                Add-Content -LiteralPath $warmLog -Value "$(Get-Date -Format o) OMP warm-up completed"
                return
            }
        }

        if ($prime.HasExited) { throw "OMP exited with code $($prime.ExitCode)" }
        Start-Sleep -Milliseconds 200
    } while ((Get-Date) -lt $completeBy)
    throw 'OMP warm-up timed out'
} catch {
    Add-Content -LiteralPath $warmLog -Value "$(Get-Date -Format o) $($_.Exception.Message)"
    throw
} finally {
    if ($prime -and !$prime.HasExited) {
        $prime.Kill()
        $prime.WaitForExit(5000) | Out-Null
    }
}

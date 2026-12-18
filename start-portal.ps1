<#
.SYNOPSIS
  Launch the Video Processing Portal with a public tunnel (cloudflared -> ssh localhost.run -> local-only).
.PARAMETER NoTunnel
  Skip the public tunnel (local-only testing on http://127.0.0.1:8080).
#>
param([switch]$NoTunnel)

$ErrorActionPreference = 'Stop'
$repoRoot = $PSScriptRoot
$secretKeyPath = Join-Path $repoRoot '.portal_secret_key'

if (-not (Test-Path $secretKeyPath)) {
    Write-Host "First run: generating a portal session secret key at .portal_secret_key"
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $key = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
    Set-Content -Path $secretKeyPath -Value $key -NoNewline -Encoding ASCII
}
$env:PORTAL_SECRET_KEY = (Get-Content $secretKeyPath -Raw).Trim()

$securePass = Read-Host -Prompt 'Enter portal password' -AsSecureString
$bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($securePass)
try {
    $env:PORTAL_PASSWORD = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
} finally {
    [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
}
if ([string]::IsNullOrEmpty($env:PORTAL_PASSWORD)) {
    Write-Error 'No password entered. Aborting.'
    exit 1
}

$port = if ($env:PORTAL_PORT) { $env:PORTAL_PORT } else { '8080' }

function Start-Tunnel {
    param(
        [string]$Name,
        [string]$Exe,
        [string[]]$ArgList,
        [string]$UrlPattern,
        [string]$LogPath,
        [string]$ErrLogPath
    )
    Write-Host "Starting public tunnel via $Name ..."
    $proc = Start-Process -FilePath $Exe -ArgumentList $ArgList `
        -RedirectStandardOutput $LogPath -RedirectStandardError $ErrLogPath `
        -NoNewWindow -PassThru
    $url = $null
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if ($proc.HasExited) {
            Write-Warning "$Name exited unexpectedly. See $ErrLogPath"
            return @{ Process = $null; Url = $null }
        }
        $content = ''
        if (Test-Path $LogPath) { $content += (Get-Content -Raw $LogPath -ErrorAction SilentlyContinue) }
        if (Test-Path $ErrLogPath) { $content += (Get-Content -Raw $ErrLogPath -ErrorAction SilentlyContinue) }
        if ($content -match $UrlPattern) {
            $url = $matches[0]
            break
        }
    }
    return @{ Process = $proc; Url = $url }
}

$tunnelProc = $null
if (-not $NoTunnel) {
    $logDir = Join-Path $repoRoot 'logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $tunnelLog = Join-Path $logDir 'portal_tunnel.log'
    $tunnelErrLog = Join-Path $logDir 'portal_tunnel.err.log'
    Remove-Item -ErrorAction SilentlyContinue $tunnelLog, $tunnelErrLog

    $result = $null
    if (Get-Command cloudflared -ErrorAction SilentlyContinue) {
        # --config NUL ignores ~/.cloudflared/config.yml; --protocol http2 avoids Windows QUIC upload stalls.
        $result = Start-Tunnel -Name 'Cloudflare (trycloudflare.com)' -Exe 'cloudflared' `
            -ArgList @('tunnel', '--config', 'NUL', '--no-autoupdate', '--protocol', 'http2', '--url', "http://127.0.0.1:$port") `
            -UrlPattern 'https://[a-z0-9-]+\.trycloudflare\.com' -LogPath $tunnelLog -ErrLogPath $tunnelErrLog
    } elseif (Get-Command ssh -ErrorAction SilentlyContinue) {
        Write-Host "cloudflared not found; falling back to ssh + localhost.run (URL rotates ~hourly)."
        $result = Start-Tunnel -Name 'localhost.run' -Exe 'ssh' `
            -ArgList @('-o', 'StrictHostKeyChecking=no', '-o', 'ServerAliveInterval=60', '-o', 'ExitOnForwardFailure=yes', '-R', "80:127.0.0.1:$port", 'nokey@localhost.run') `
            -UrlPattern 'https://[a-z0-9-]+\.lhr\.life' -LogPath $tunnelLog -ErrLogPath $tunnelErrLog
    } else {
        Write-Warning "Neither cloudflared nor ssh found on PATH. Portal will be local-only."
    }

    if ($result) {
        $tunnelProc = $result.Process
        if ($result.Url) {
            Write-Host "`n============================================================"
            Write-Host " Public URL: $($result.Url)"
            Write-Host " Share this URL and the portal password with collaborators."
            Write-Host "============================================================`n"
        } elseif ($tunnelProc) {
            Write-Warning "Tunnel started but no URL detected within 30s. Check $tunnelLog and $tunnelErrLog"
        }
    }
}

Write-Host "Launching portal on http://127.0.0.1:$port (Ctrl+C to stop) ..."
try {
    do {
        uv run --extra portal video-processing-portal
        $portalExit = $LASTEXITCODE
        if ($portalExit -eq 3) {
            Write-Host "Restarting the portal with the latest code (same public URL) ..."
        }
    } while ($portalExit -eq 3)
} finally {
    if ($tunnelProc -and -not $tunnelProc.HasExited) {
        Write-Host "Stopping tunnel ..."
        Stop-Process -Id $tunnelProc.Id -Force -ErrorAction SilentlyContinue
    }
}

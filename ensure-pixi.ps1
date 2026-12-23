$ErrorActionPreference = 'Stop'
$installerPath = $null
$exitCode = 0

try {
    $manifestPath = Join-Path $PSScriptRoot 'pixi.toml'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw
    $requirementMatch = [regex]::Match(
        $manifest,
        '(?m)^\s*requires-pixi\s*=\s*"(?<requirement>[^"]+)"\s*(?:#.*)?$'
    )
    if (-not $requirementMatch.Success) {
        throw 'Could not find requires-pixi in pixi.toml.'
    }

    $versionMatch = [regex]::Match(
        $requirementMatch.Groups['requirement'].Value,
        '^\s*>=\s*(?<version>\d+(?:\.\d+){1,3})(?:\s*(?:,|$))'
    )
    if (-not $versionMatch.Success) {
        throw 'requires-pixi must start with a minimum version constraint such as >=0.86.0.'
    }
    $requiredVersion = [version]$versionMatch.Groups['version'].Value

    $pixi = Get-Command pixi -CommandType Application -ErrorAction SilentlyContinue
    if ($pixi) {
        $versionOutput = & $pixi.Source --version 2>$null
        $installedVersionMatch = [regex]::Match(
            ($versionOutput -join ' '),
            '\bpixi\s+(?<version>\d+(?:\.\d+){1,3})\b'
        )
        if ($installedVersionMatch.Success) {
            $installedVersion = [version]$installedVersionMatch.Groups['version'].Value
            if ($installedVersion -ge $requiredVersion) {
                exit 0
            }
            Write-Host "[WARN] Installed pixi $installedVersion is older than required $requiredVersion." -ForegroundColor Yellow
        }
    }

    Write-Host "[WARN] pixi $requiredVersion is required by pixi.toml." -ForegroundColor Yellow
    $confirmation = Read-Host "Do you want to install pixi $requiredVersion? [Y/n]"
    if ($confirmation -and $confirmation -notmatch '^(?i)y(es)?$') {
        Write-Host 'Installation cancelled.'
        $exitCode = 1
    }
    else {
        $release = Invoke-RestMethod `
            -Uri "https://api.github.com/repos/prefix-dev/pixi/releases/tags/v$requiredVersion" `
            -Headers @{ 'User-Agent' = 'ensure-pixi' }
        $asset = $release.assets | Where-Object { $_.name -eq 'pixi-x86_64-pc-windows-msvc.msi' } |
            Select-Object -First 1
        if (-not $asset -or $asset.digest -notmatch '^sha256:(?<hash>[0-9a-fA-F]{64})$') {
            throw "Could not retrieve the SHA-256 digest for the Pixi $requiredVersion installer."
        }

        $installerPath = Join-Path ([System.IO.Path]::GetTempPath()) "pixi-$requiredVersion.msi"
        Write-Host "Downloading pixi $requiredVersion..."
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $installerPath -UseBasicParsing

        Write-Host 'Verifying checksum...'
        $actualHash = (Get-FileHash -LiteralPath $installerPath -Algorithm SHA256).Hash
        if ($actualHash -ne $Matches['hash']) {
            throw 'Checksum mismatch. Aborting installation.'
        }
        Write-Host '[OK] Checksum verified.' -ForegroundColor Green

        Write-Host "Installing pixi $requiredVersion..."
        $process = Start-Process -FilePath 'msiexec.exe' `
            -ArgumentList "/i `"$installerPath`" /norestart" -Wait -PassThru
        if ($process.ExitCode -notin @(0, 3010)) {
            throw "Installation failed with exit code $($process.ExitCode)."
        }

        if (-not (Get-Command pixi -CommandType Application -ErrorAction SilentlyContinue)) {
            throw 'pixi was installed but is not in PATH. Restart your terminal and try again.'
        }
        Write-Host "[OK] pixi $requiredVersion successfully installed." -ForegroundColor Green
    }
}
catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    $exitCode = 1
}
finally {
    if ($installerPath -and (Test-Path -LiteralPath $installerPath)) {
        Remove-Item -LiteralPath $installerPath -Force
    }
}

exit $exitCode

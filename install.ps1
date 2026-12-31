$ErrorActionPreference = "Stop"

$AppName = "gx_ai"
$InstallDir = "$env:USERPROFILE\.gx_ai\bin"
$ModelDir = "$env:USERPROFILE\.gx_ai\model"
$BaseUrl = if ($env:GX_AI_BASE_URL) { $env:GX_AI_BASE_URL } else { "https://github.com/sadikahasan6/gx_AI/releases/latest/download" }

if (-not [Environment]::Is64BitOperatingSystem) {
    Write-Error "32-bit Windows is not supported."
    exit 1
}
$Arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
$TmpZip = Join-Path $env:TEMP "gx_ai-windows.zip"

$Archive = $null
$Url = "$BaseUrl/$AppName-windows-$Arch.zip"
Write-Host "Downloading gx_ai (windows-$Arch)..."
try {
    Invoke-WebRequest -Uri $Url -OutFile $TmpZip -ErrorAction Stop
    $Archive = $Url
} catch {
    Write-Error "No gx_ai archive found at $Url. Publish a release first or set GX_AI_BASE_URL."; exit 1
}

$ArchiveName = Split-Path $Archive -Leaf
$Sums = (Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/checksums.txt").Content
if ($Sums -is [byte[]]) { $Sums = [System.Text.Encoding]::UTF8.GetString($Sums) }
$Expected = $null
foreach ($line in ($Sums -split "`n")) {
    if ($line -match '^\s*([0-9a-fA-F]{64})\s+(\S+)\s*$' -and $Matches[2] -eq $ArchiveName) { $Expected = $Matches[1].ToLower(); break }
}
if (-not $Expected) {
    Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue
    Write-Error "No checksum published for $ArchiveName; refusing to install."; exit 1
}
$Actual = (Get-FileHash -Algorithm SHA256 $TmpZip).Hash.ToLower()
if ($Actual -ne $Expected) {
    Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue
    Write-Error "Checksum mismatch for $ArchiveName (expected $Expected, got $Actual); refusing to install."; exit 1
}
Write-Host "Checksum verified"

$ExistingExe = Join-Path $InstallDir "$AppName.exe"
$OldExe = Join-Path $InstallDir "$AppName.exe.old"
if (Test-Path $ExistingExe) {
    Remove-Item $OldExe -Force -ErrorAction SilentlyContinue
    try { Rename-Item $ExistingExe "$AppName.exe.old" -Force -ErrorAction Stop } catch {
        Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue
        Write-Error "Could not replace running $AppName.exe: $($_.Exception.Message)"; exit 1
    }
}

Expand-Archive -Path $TmpZip -DestinationPath $InstallDir -Force
Remove-Item $TmpZip -Force -ErrorAction SilentlyContinue

$ModelSrc = Join-Path $InstallDir "gx_ai-local.model"
$ModelDst = Join-Path $ModelDir "gx_ai-local.model"
if (Test-Path $ModelSrc) {
    Copy-Item $ModelSrc $ModelDst -Force
    Write-Host "Installed model to $ModelDst"
} else {
    & (Join-Path $InstallDir "$AppName.exe") train-qa --out $ModelDst
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$InstallDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$InstallDir", "User")
    Write-Host "Added $InstallDir to PATH (restart terminal)."
}

Write-Host "gx_ai is ready. Run: gx_ai serve --qa-model $ModelDst --port 8080"

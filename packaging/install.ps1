# Windows PowerShell 5.1+ and 7+ installer for TensorFold (x64 standalone Vulkan release).
[CmdletBinding()]
param(
    [string]$Version = "",
    [string]$Prefix = "",
    [string]$BaseUrl = "https://github.com/ashhart/TensorFold/releases/download",
    [ValidateSet("auto", "vulkan")]
    [string]$Backend = "auto",
    [switch]$DryRun,
    [switch]$Yes,
    [switch]$NoModifyPath,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$DefaultBaseUrl = "https://github.com/ashhart/TensorFold/releases/download"
$DefaultApiUrl = "https://api.github.com/repos/ashhart/TensorFold/releases/latest"
$UseColor = ([string]::IsNullOrEmpty($env:NO_COLOR)) -and ($null -ne $Host.UI)

function Write-Step {
    param([string]$Message)
    if ($UseColor) { Write-Host "==> $Message" -ForegroundColor Cyan } else { Write-Host "==> $Message" }
}

function Write-Info {
    param([string]$Message)
    Write-Host "[info] $Message"
}

function Write-Ok {
    param([string]$Message)
    if ($UseColor) { Write-Host "[ok] $Message" -ForegroundColor Green } else { Write-Host "[ok] $Message" }
}

function Write-Warn {
    param([string]$Message)
    if ($UseColor) { Write-Host "[warn] $Message" -ForegroundColor Yellow } else { Write-Host "[warn] $Message" }
}

function Show-Usage {
    @"
TensorFold Windows installer (PowerShell 5.1+ and 7+)

Usage:
  .\install.ps1 [-Version <ver>] [-Prefix <dir>] [-Backend auto|vulkan] [-BaseUrl <url>] [-DryRun] [-Yes] [-NoModifyPath]

Options:
  -Version <ver>    Install a specific version (e.g. 1.4.4, v1.4.4, or latest)
  -Prefix <dir>     Install directory (default: %LOCALAPPDATA%\TensorFold\bin)
  -Backend <mode>   Backend selection: auto (default) or vulkan (stage x64 Vulkan archive)
  -BaseUrl <url>    Override release base URL (HTTPS only, or http://127.0.0.1:... for tests)
  -DryRun           Show detected hardware, URLs, and install plan without changing anything
  -Yes              Run non-interactively
  -NoModifyPath     Do not modify User PATH; only print PATH instructions
  -Help             Show this help text
"@ | Write-Host
}

function Enable-Tls12 {
    if ($PSVersionTable.PSVersion.Major -lt 6) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    }
}

function Test-SafeUrl {
    param(
        [string]$Url,
        [bool]$AllowLoopback,
        [string]$PinnedLoopbackAuthority = "",
        [bool]$ForbidQuery = $false
    )
    $trimmed = $Url.Trim()
    if ([string]::IsNullOrWhiteSpace($trimmed)) {
        throw "Refusing empty URL."
    }
    if ($trimmed -match "[\s`"'`$;&|<>]" -and $ForbidQuery) {
        throw "Refusing -BaseUrl containing unsafe characters."
    }
    if ($trimmed -match "[\s`"'`$|<>]") {
        throw "Refusing URL containing unsafe characters."
    }
    $parsed = $null
    if (-not [System.Uri]::TryCreate($trimmed, [System.UriKind]::Absolute, [ref]$parsed)) {
        throw "Refusing malformed URL: $Url"
    }
    if (-not [string]::IsNullOrEmpty($parsed.UserInfo)) {
        throw "Refusing URL with embedded credentials."
    }
    if ($ForbidQuery -and -not [string]::IsNullOrEmpty($parsed.Query)) {
        throw "Refusing -BaseUrl containing query parameters."
    }
    if ($parsed.Scheme -eq "https") {
        if ([string]::IsNullOrEmpty($parsed.Host)) {
            throw "Refusing HTTPS URL with empty host."
        }
        return @{ Url = $trimmed; IsLoopback = $false; Authority = $parsed.Authority }
    }
    if ($AllowLoopback -and $parsed.Scheme -eq "http" -and $parsed.Host -eq "127.0.0.1") {
        if (-not [string]::IsNullOrEmpty($PinnedLoopbackAuthority) -and $parsed.Authority -ne $PinnedLoopbackAuthority) {
            throw "Refusing HTTP redirect outside permitted loopback authority ($PinnedLoopbackAuthority)."
        }
        return @{ Url = $trimmed; IsLoopback = $true; Authority = $parsed.Authority }
    }
    throw "Refusing non-HTTPS URL (only https:// or permitted http://127.0.0.1:... is allowed)."
}

function Resolve-SemVer {
    param([string]$Raw)
    $clean = $Raw.Trim()
    if ($clean.StartsWith("v") -or $clean.StartsWith("V")) {
        $clean = $clean.Substring(1)
    }
    if ($clean -notmatch "^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$") {
        throw "Invalid version string: $Raw (expected MAJOR.MINOR.PATCH)"
    }
    if ($clean.Contains("..")) {
        throw "Invalid version string: $Raw"
    }
    return $clean
}

function Get-HostArch {
    $raw = ""
    try {
        $raw = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    } catch {
        $raw = ""
    }
    if ([string]::IsNullOrWhiteSpace($raw)) {
        if (-not [string]::IsNullOrWhiteSpace($env:PROCESSOR_ARCHITEW6432)) {
            $raw = $env:PROCESSOR_ARCHITEW6432
        } else {
            $raw = $env:PROCESSOR_ARCHITECTURE
        }
    }
    switch ($raw.ToUpperInvariant()) {
        "X64" { return "x64" }
        "AMD64" { return "x64" }
        "ARM64" { return "arm64" }
        default { throw "Unsupported Windows architecture: $raw (64-bit x64 required for prebuilt releases)." }
    }
}

function Get-GpuInfo {
    param([string]$RequestedBackend)
    $nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    $vulkanDll = Join-Path (Join-Path $env:SystemRoot "System32") "vulkan-1.dll"
    $hasVulkan = Test-Path -LiteralPath $vulkanDll
    if ($null -ne $nvidia) {
        $driver = ""
        try {
            $lines = & $nvidia.Source --query-gpu=driver_version --format=csv,noheader 2>$null
            if ($null -ne $lines) {
                $first = ($lines | Select-Object -First 1)
                if ($null -ne $first) { $driver = $first.ToString().Trim() }
            }
        } catch {
            $driver = ""
        }
        $summary = "NVIDIA GPU detected (driver $driver)"
        if ($driver -match "^([0-9]+)\." -and [int]$Matches[1] -lt 580) {
            $summary = "NVIDIA GPU detected (driver $driver; R580+ recommended for CUDA builds)"
        }
        $cudaHint = 'Prebuilt Windows archives ship standalone Vulkan (windows-x86_64-vulkan / vulkan_tf.exe). For native CUDA (tensorfold-native.exe), build from source per docs/WINDOWS.md: zig build native install -Dsm=89 -Dstrip=true -Dnvcc="%CUDA_PATH%\bin\nvcc.exe"'
        return @{ Supported = $true; Backend = "vulkan"; Summary = "$summary; using prebuilt Vulkan runtime"; Guidance = $cudaHint }
    }
    if ($hasVulkan) {
        return @{ Supported = $true; Backend = "vulkan"; Summary = "Vulkan 1.2+ runtime detected (vulkan-1.dll)"; Guidance = "" }
    }
    if ($RequestedBackend -eq "vulkan") {
        return @{ Supported = $true; Backend = "vulkan"; Summary = "Vulkan archive requested explicitly via -Backend vulkan"; Guidance = "Install a Vulkan 1.2+ GPU driver before running inference." }
    }
    return @{
        Supported = $false
        Backend = "none"
        Summary = "No Vulkan runtime or NVIDIA GPU detected"
        Guidance = 'Install a Vulkan 1.2+ GPU driver (or pass -Backend vulkan when staging), or build native CUDA from source per docs/WINDOWS.md.'
    }
}

function Invoke-SafeHttpRequest {
    param(
        [string]$Url,
        [bool]$AllowLoopback,
        [string]$PinnedLoopbackAuthority,
        [string]$OutFile = ""
    )
    $curUrl = $Url
    for ($hop = 0; $hop -lt 6; $hop++) {
        $null = Test-SafeUrl -Url $curUrl -AllowLoopback $AllowLoopback -PinnedLoopbackAuthority $PinnedLoopbackAuthority
        $req = [System.Net.HttpWebRequest]::Create($curUrl)
        $req.Method = "GET"
        $req.AllowAutoRedirect = $false
        $req.UserAgent = "TensorFold-Installer"
        $req.Timeout = 300000
        $req.ReadWriteTimeout = 300000
        $resp = $null
        try {
            try {
                $resp = [System.Net.HttpWebResponse]$req.GetResponse()
            } catch [System.Net.WebException] {
                if ($null -ne $_.Exception.Response) {
                    $resp = [System.Net.HttpWebResponse]$_.Exception.Response
                } else {
                    throw
                }
            }
            $code = [int]$resp.StatusCode
            if ($code -eq 200) {
                $stream = $resp.GetResponseStream()
                try {
                    if (-not [string]::IsNullOrEmpty($OutFile)) {
                        $fs = [System.IO.File]::Create($OutFile)
                        try { $stream.CopyTo($fs) } finally { $fs.Dispose() }
                        return ""
                    }
                    $reader = New-Object System.IO.StreamReader($stream, [System.Text.Encoding]::UTF8)
                    try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
                } finally {
                    $stream.Dispose()
                }
            }
            if ($code -in @(301, 302, 303, 307, 308)) {
                $loc = $resp.Headers["Location"]
                if ([string]::IsNullOrWhiteSpace($loc)) {
                    throw "Redirect without Location header from: $curUrl"
                }
                $nextUri = New-Object System.Uri((New-Object System.Uri($curUrl)), $loc)
                $curUrl = $nextUri.AbsoluteUri
                continue
            }
            throw "Download failed (HTTP $code): $curUrl"
        } finally {
            if ($null -ne $resp) { $resp.Dispose() }
        }
    }
    throw "Too many redirects while downloading: $Url"
}

function Resolve-TargetVersion {
    param([string]$Requested, [string]$CleanBaseUrl, [bool]$AllowLoopback, [string]$PinnedAuth, [bool]$IsDryRun)
    if (-not [string]::IsNullOrWhiteSpace($Requested) -and $Requested -ne "latest") {
        return (Resolve-SemVer -Raw $Requested)
    }
    if ($IsDryRun) {
        return "latest"
    }
    if ($CleanBaseUrl -eq $DefaultBaseUrl) {
        Write-Info "Resolving latest stable TensorFold release..."
        $jsonText = Invoke-SafeHttpRequest -Url $DefaultApiUrl -AllowLoopback $false -PinnedLoopbackAuthority ""
        $release = $jsonText | ConvertFrom-Json
        if ($null -eq $release -or [string]::IsNullOrWhiteSpace($release.tag_name)) {
            throw "Could not determine latest version; pass -Version <MAJOR.MINOR.PATCH>."
        }
        return (Resolve-SemVer -Raw $release.tag_name)
    }
    $rawTag = (Invoke-SafeHttpRequest -Url "$CleanBaseUrl/latest" -AllowLoopback $AllowLoopback -PinnedLoopbackAuthority $PinnedAuth).Trim()
    return (Resolve-SemVer -Raw $rawTag)
}

function Test-ArchiveSha256 {
    param([string]$ArchivePath, [string]$ChecksumPath, [string]$ExpectedFileName)
    $line = (Get-Content -LiteralPath $ChecksumPath -TotalCount 1)
    if ([string]::IsNullOrWhiteSpace($line)) {
        throw "Empty SHA-256 checksum file for $ExpectedFileName."
    }
    $parts = $line.Trim() -split "\s+"
    $expected = $parts[0].ToLowerInvariant()
    if ($expected -notmatch "^[0-9a-f]{64}$") {
        throw "Malformed SHA-256 checksum for $ExpectedFileName."
    }
    if ($parts.Length -ge 2) {
        $recorded = $parts[1].TrimStart("*").Replace("./", "").Replace(".\", "")
        if ([System.IO.Path]::GetFileName($recorded) -ne $ExpectedFileName) {
            throw "Checksum filename mismatch: expected $ExpectedFileName, got $recorded."
        }
    }
    $actual = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 verification failed for $ExpectedFileName (expected $expected, got $actual)."
    }
    Write-Ok "SHA-256 verified ($actual)"
}

function Expand-SafeZip {
    param([string]$ZipPath, [string]$DestDir)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $fullDest = [System.IO.Path]::GetFullPath($DestDir)
    if (-not $fullDest.EndsWith([System.IO.Path]::DirectorySeparatorChar.ToString())) {
        $fullDest = $fullDest + [System.IO.Path]::DirectorySeparatorChar
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $zip.Entries) {
            $unixType = (($entry.ExternalAttributes -shr 16) -band 0xF000)
            if ($unixType -eq 0xA000 -or (($entry.ExternalAttributes -band 0x400) -ne 0)) {
                throw "Refusing zip archive containing link or reparse entry: $($entry.FullName)"
            }
            $rel = $entry.FullName.Replace("/", "\")
            if ([System.IO.Path]::IsPathRooted($rel) -or $rel.Contains("..")) {
                throw "Refusing zip archive with unsafe entry: $($entry.FullName)"
            }
            $target = [System.IO.Path]::GetFullPath((Join-Path $DestDir $rel))
            if (-not $target.StartsWith($fullDest, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing zip archive entry escaping extract root: $($entry.FullName)"
            }
        }
    } finally {
        $zip.Dispose()
    }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $DestDir)
    $badItem = Get-ChildItem -LiteralPath $DestDir -Recurse -Force | Where-Object { ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0 } | Select-Object -First 1
    if ($null -ne $badItem) {
        throw "Refusing extracted archive containing reparse point: $($badItem.FullName)"
    }
}

function Resolve-AbsoluteFileSystemPath {
    param([string]$InputPath)
    if ([string]::IsNullOrWhiteSpace($InputPath)) {
        throw "Path cannot be empty."
    }
    $provider = $null
    $drive = $null
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InputPath, [ref]$provider, [ref]$drive)
    if ($null -eq $provider -or $provider.Name -ne "FileSystem") {
        throw "Refusing non-filesystem path: $InputPath"
    }
    return [System.IO.Path]::GetFullPath($resolved)
}

function Install-AtomicFile {
    param([string]$SourcePath, [string]$DestPath)
    $absSource = Resolve-AbsoluteFileSystemPath -InputPath $SourcePath
    $absDest = Resolve-AbsoluteFileSystemPath -InputPath $DestPath
    $token = [Guid]::NewGuid().ToString("N").Substring(0, 8)
    $stage = "$absDest.install.$PID.$token.tmp"
    $backup = "$absDest.bak.$PID.$token.tmp"
    try {
        Copy-Item -LiteralPath $absSource -Destination $stage -Force
        if (Test-Path -LiteralPath $absDest) {
            [System.IO.File]::Replace($stage, $absDest, $backup, $true)
            Remove-Item -LiteralPath $backup -Force -ErrorAction SilentlyContinue
        } else {
            [System.IO.File]::Move($stage, $absDest)
        }
    } finally {
        if (Test-Path -LiteralPath $stage) {
            Remove-Item -LiteralPath $stage -Force -ErrorAction SilentlyContinue
        }
    }
}

function Format-NormalizedDirPath {
    param([string]$DirPath)
    $clean = $DirPath.Trim()
    if ($clean -match "^[A-Za-z]:\\+$") {
        return $clean.Substring(0, 2) + "\"
    }
    if ($clean -match "^[A-Za-z]:$") {
        return $clean
    }
    return $clean.TrimEnd("\")
}

function Update-UserPath {
    param([string]$TargetDir, [bool]$SkipModify, [bool]$IsDryRun)
    $normTarget = Format-NormalizedDirPath -DirPath $TargetDir
    $current = [Environment]::GetEnvironmentVariable("Path", "User")
    $entries = @()
    if (-not [string]::IsNullOrEmpty($current)) {
        $entries = $current.Split(";") | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }
    $alreadyPresent = $false
    foreach ($entry in $entries) {
        $normEntry = Format-NormalizedDirPath -DirPath $entry
        if ($normEntry.Equals($normTarget, [System.StringComparison]::OrdinalIgnoreCase)) {
            $alreadyPresent = $true
            break
        }
    }
    if ($alreadyPresent) {
        Write-Ok "User PATH already includes $normTarget"
        return
    }
    if ($SkipModify) {
        Write-Info "Add TensorFold to your PATH manually:"
        Write-Host "  `$env:Path = `"$normTarget;`$env:Path`""
        return
    }
    if ($IsDryRun) {
        Write-Info "Dry run: would add $normTarget to User PATH"
        return
    }
    $updated = if ([string]::IsNullOrEmpty($current)) { $normTarget } else { "$($current.TrimEnd(';'));$normTarget" }
    [Environment]::SetEnvironmentVariable("Path", $updated, "User")
    $env:Path = "$normTarget;$env:Path"
    Write-Ok "Added $normTarget to User PATH (idempotent)"
}

if ($Help) { Show-Usage; exit 0 }

Enable-Tls12
$BaseCheck = Test-SafeUrl -Url ($BaseUrl.TrimEnd("/")) -AllowLoopback $true -ForbidQuery $true
$CleanBaseUrl = $BaseCheck.Url.TrimEnd("/")
$AllowLoopback = [bool]$BaseCheck.IsLoopback
$PinnedAuth = if ($AllowLoopback) { [string]$BaseCheck.Authority } else { "" }

$Arch = Get-HostArch
if ($Arch -eq "arm64") {
    throw 'No prebuilt Windows ARM64 release archive is published yet. Build from source per docs/WINDOWS.md (vcvarsall.bat arm64_amd64): zig build native install -Dsm=121 -Dstrip=true -Dnvcc="%CUDA_PATH%\bin\nvcc.exe"'
}

$Gpu = Get-GpuInfo -RequestedBackend $Backend
$PlatformSlug = "windows-x86_64-vulkan"

if ([string]::IsNullOrWhiteSpace($Prefix)) {
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw "LOCALAPPDATA is unset; pass -Prefix <dir>."
    }
    $Prefix = Join-Path (Join-Path $env:LOCALAPPDATA "TensorFold") "bin"
}
$Prefix = Format-NormalizedDirPath -DirPath (Resolve-AbsoluteFileSystemPath -InputPath $Prefix)

Write-Step "TensorFold Windows installer"
Write-Info "Platform: $PlatformSlug (arch: $Arch, backend: $($Gpu.Backend))"
Write-Info "Hardware: $($Gpu.Summary)"
if (-not [string]::IsNullOrWhiteSpace($Gpu.Guidance)) { Write-Warn $Gpu.Guidance }
if (-not $Gpu.Supported) {
    throw "No prebuilt Windows release archive matches this host configuration. $($Gpu.Guidance)"
}

$ResolvedVersion = Resolve-TargetVersion -Requested $Version -CleanBaseUrl $CleanBaseUrl -AllowLoopback $AllowLoopback -PinnedAuth $PinnedAuth -IsDryRun $DryRun.IsPresent
if ($ResolvedVersion -eq "latest") {
    $AssetName = "tensorfold-<version>-$PlatformSlug.zip"
    $ArchiveUrl = "$CleanBaseUrl/v<version>/$AssetName"
} else {
    $AssetName = "tensorfold-$ResolvedVersion-$PlatformSlug.zip"
    $ArchiveUrl = "$CleanBaseUrl/v$ResolvedVersion/$AssetName"
}
$ChecksumUrl = "$ArchiveUrl.sha256"

Write-Info "Version:  $ResolvedVersion"
Write-Info "Archive:  $ArchiveUrl"
Write-Info "Checksum: $ChecksumUrl"
Write-Info "Install:  $(Join-Path $Prefix "vulkan_tf.exe")"

if ($DryRun) {
    Update-UserPath -TargetDir $Prefix -SkipModify $NoModifyPath.IsPresent -IsDryRun $true
    Write-Ok "Dry run complete; no files were downloaded or modified."
    exit 0
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("tensorfold-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
try {
    Write-Step "Downloading and verifying archive"
    $ArchivePath = Join-Path $TempDir $AssetName
    $ChecksumPath = Join-Path $TempDir "$AssetName.sha256"
    $null = Invoke-SafeHttpRequest -Url $ArchiveUrl -AllowLoopback $AllowLoopback -PinnedLoopbackAuthority $PinnedAuth -OutFile $ArchivePath
    $null = Invoke-SafeHttpRequest -Url $ChecksumUrl -AllowLoopback $AllowLoopback -PinnedLoopbackAuthority $PinnedAuth -OutFile $ChecksumPath
    Test-ArchiveSha256 -ArchivePath $ArchivePath -ChecksumPath $ChecksumPath -ExpectedFileName $AssetName

    Write-Step "Extracting and installing binary"
    $ExtractDir = Join-Path $TempDir "extract"
    New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null
    Expand-SafeZip -ZipPath $ArchivePath -DestDir $ExtractDir

    $NativeBin = Get-ChildItem -Path $ExtractDir -Filter "tensorfold-native.exe" -File -Recurse | Select-Object -First 1
    if ($null -eq $NativeBin) {
        $NativeBin = Get-ChildItem -Path $ExtractDir -Filter "tensorfold.exe" -File -Recurse | Select-Object -First 1
    }
    $VulkanBin = Get-ChildItem -Path $ExtractDir -Filter "vulkan_tf.exe" -File -Recurse | Select-Object -First 1
    New-Item -ItemType Directory -Path $Prefix -Force | Out-Null

    if ($null -ne $NativeBin) {
        $DestExe = Join-Path $Prefix "tensorfold.exe"
        Install-AtomicFile -SourcePath $NativeBin.FullName -DestPath $DestExe
        Write-Ok "Installed $DestExe"
        $GrammarDll = Get-ChildItem -Path $ExtractDir -Filter "tfgrammar.dll" -File -Recurse | Select-Object -First 1
        if ($null -ne $GrammarDll) {
            Install-AtomicFile -SourcePath $GrammarDll.FullName -DestPath (Join-Path $Prefix "tfgrammar.dll")
            Write-Ok "Preserved $(Join-Path $Prefix "tfgrammar.dll")"
        }
        Update-UserPath -TargetDir $Prefix -SkipModify $NoModifyPath.IsPresent -IsDryRun $false
        Write-Step "Next steps"
        Write-Info "  tensorfold start --check"
        Write-Info "  tensorfold setup claude-code"
    } elseif ($null -ne $VulkanBin) {
        $DestExe = Join-Path $Prefix "vulkan_tf.exe"
        Install-AtomicFile -SourcePath $VulkanBin.FullName -DestPath $DestExe
        Write-Ok "Installed $DestExe"
        $ArchiveRoot = Split-Path -Parent (Split-Path -Parent $VulkanBin.FullName)
        $InstallRoot = if ([System.IO.Path]::GetFileName($Prefix).Equals("bin", [System.StringComparison]::OrdinalIgnoreCase)) { Split-Path -Parent $Prefix } else { $Prefix }
        $ShareSrc = Join-Path (Join-Path $ArchiveRoot "share") "tensorfold"
        if (Test-Path -LiteralPath $ShareSrc) {
            $ShareDst = Join-Path (Join-Path $InstallRoot "share") "tensorfold"
            $shareBase = [System.IO.Path]::GetFullPath($ShareSrc).TrimEnd("\") + "\"
            foreach ($f in (Get-ChildItem -LiteralPath $ShareSrc -File -Recurse)) {
                $relPath = [System.IO.Path]::GetFullPath($f.FullName).Substring($shareBase.Length)
                $dstFile = Join-Path $ShareDst $relPath
                New-Item -ItemType Directory -Path (Split-Path -Parent $dstFile) -Force | Out-Null
                Install-AtomicFile -SourcePath $f.FullName -DestPath $dstFile
            }
            Write-Ok "Preserved runtime assets in $ShareDst"
        }
        foreach ($meta in @("VERSION", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")) {
            $metaSrc = Join-Path $ArchiveRoot $meta
            if (Test-Path -LiteralPath $metaSrc) {
                Install-AtomicFile -SourcePath $metaSrc -DestPath (Join-Path $InstallRoot $meta)
            }
        }
        Update-UserPath -TargetDir $Prefix -SkipModify $NoModifyPath.IsPresent -IsDryRun $false
        Write-Step "Next steps"
        Write-Info "Open a new terminal if PATH was updated, then verify and serve with vulkan_tf:"
        Write-Info "  vulkan_tf --version"
        Write-Info "  vulkan_tf info"
        Write-Info "  vulkan_tf serve <MODEL_DIR> --host 127.0.0.1 --port 8080"
        Write-Info '  vulkan_tf generate <MODEL_DIR> --prompt "Hello"'
    } else {
        throw "Release archive is missing vulkan_tf.exe (or tensorfold-native.exe)."
    }
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

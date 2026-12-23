function Initialize-Install {
  param([string]$RepositoryRoot, [string]$ProductName)
  $script:InstallProduct = $ProductName
  $script:InstallState = Join-Path $RepositoryRoot ".setup"
  $script:InstallLog = Join-Path $script:InstallState "install.log"
  $script:InstallLock = $null
  New-Item -ItemType Directory -Force -Path $script:InstallState | Out-Null
  if ((Test-Path -LiteralPath $script:InstallLog) -and (Get-Item -LiteralPath $script:InstallLog).Length -gt 1MB) {
    Move-Item -LiteralPath $script:InstallLog -Destination "$script:InstallLog.1" -Force
  }
  Add-InstallLog "start pid=$PID platform=$([Environment]::OSVersion.Platform)"
}

function Add-InstallLog {
  param([string]$Message)
  if (-not $script:InstallLog) { return }
  $stamp = [DateTimeOffset]::Now.ToString("o")
  Add-Content -LiteralPath $script:InstallLog -Value "$stamp $Message" -Encoding UTF8
}

function Enter-InstallLock {
  param([int]$TimeoutSeconds = 60)
  if ($script:InstallLock) { return }
  $path = Join-Path $script:InstallState "install.lock"
  $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
  while ([DateTime]::UtcNow -lt $deadline) {
    try {
      $stream = [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
      Start-Sleep -Milliseconds 250
      continue
    }
    # The lock file is open from here on, so any failure must release it instead of waiting on itself.
    try {
      $stream.SetLength(0)
      $bytes = [Text.Encoding]::UTF8.GetBytes("pid=$PID`nstarted=$([DateTimeOffset]::Now.ToString('o'))`n")
      $stream.Write($bytes, 0, $bytes.Length)
      $stream.Flush()
      Add-InstallLog "lock acquired"
      $script:InstallLock = $stream
      return
    } catch {
      $stream.Dispose()
      throw
    }
  }
  throw "Another $script:InstallProduct installation is still running. Wait for it to finish, then retry. Lock: $path"
}

function Exit-InstallLock {
  if (-not $script:InstallLock) { return }
  $script:InstallLock.Dispose()
  $script:InstallLock = $null
  Remove-Item -LiteralPath (Join-Path $script:InstallState "install.lock") -Force -ErrorAction SilentlyContinue
  Add-InstallLog "lock released"
}

function Write-InstallFailure {
  param($ErrorRecord)
  $message = if ($ErrorRecord.Exception) { $ErrorRecord.Exception.Message } else { [string]$ErrorRecord }
  Add-InstallLog "failure: $message"
  Write-Host ""
  Write-Host "$script:InstallProduct setup failed: $message" -ForegroundColor Red
  Write-Host "Read the full setup log: $script:InstallLog" -ForegroundColor Yellow
}

function Test-InstallTransientError {
  param($ErrorRecord)
  $message = if ($ErrorRecord.Exception) { $ErrorRecord.Exception.ToString() } else { [string]$ErrorRecord }
  if ($message -match '(?i)checksum|hash mismatch|access denied|permission|unauthorized|forbidden|not found|404|unsupported|invalid argument|license') { return $false }
  return $message -match '(?i)timed? out|temporar|connection|name resolution|network|reset by peer|429|408|500|502|503|504|service unavailable|gateway'
}

function Invoke-InstallRetry {
  param([string]$Label, [scriptblock]$Operation, [int]$Attempts = 3)
  for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
    try {
      & $Operation
      return
    } catch {
      if ($attempt -ge $Attempts -or -not (Test-InstallTransientError $_)) { throw }
      $delay = [Math]::Min(4, [Math]::Pow(2, $attempt - 1))
      Add-InstallLog "$Label transient failure attempt=$attempt retry_in=${delay}s"
      Start-Sleep -Seconds $delay
    }
  }
}

# Runs a native command and returns its exit code and its stdout/stderr as plain text lines.
# Windows PowerShell 5.1, which run.bat starts, raises a terminating error for the first stderr
# line of a redirected native command while $ErrorActionPreference is "Stop", and uv and npm print
# ordinary progress there ("Using CPython 3.12"). The preference is relaxed for this call only;
# callers check ExitCode.
function Invoke-InstallNative {
  param([string]$FilePath, [string[]]$Arguments = @())
  $previous = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $lines = @(& $FilePath @Arguments 2>&1 | ForEach-Object { [string]$_ })
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $previous
  }
  return [pscustomobject]@{ ExitCode = $exitCode; Output = $lines }
}

# Refuse to traverse links during cleanup. Check every component rather than resolving
# only the final path, since a junction above it can redirect an apparently local path.
function Assert-InstallDirectoryHasNoLinks {
  param([string]$Path)
  $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
  if (-not $item.PSIsContainer) { throw "Expected a directory: $Path" }
  while ($null -ne $item) {
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
      throw "Refusing cleanup through a link or junction: $($item.FullName)"
    }
    $item = $item.Parent
  }
}

# An interrupted first setup can leave a .venv folder without a Python inside it, and uv refuses to
# reuse or replace such a folder ("not a valid Python environment"), so every retry fails the same way.
# Only a folder with no Python executable is removed; a working environment is never touched.
function Remove-IncompleteVenv {
  param([string]$RepositoryRoot)
  if ([string]::IsNullOrWhiteSpace($RepositoryRoot)) { throw "Repository root is required for environment repair." }
  $root = [IO.Path]::GetFullPath($RepositoryRoot).TrimEnd([IO.Path]::DirectorySeparatorChar)
  $driveRoot = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($RepositoryRoot)).TrimEnd([IO.Path]::DirectorySeparatorChar)
  if ($root -eq $driveRoot) { throw "Refusing environment cleanup at a filesystem root: $RepositoryRoot" }
  $venv = Join-Path $root ".venv"
  if (-not (Test-Path -LiteralPath $venv)) { return }
  if (Test-Path -LiteralPath (Join-Path $venv "Scripts\python.exe")) { return }
  Assert-InstallDirectoryHasNoLinks $root
  Assert-InstallDirectoryHasNoLinks $venv
  $resolvedRoot = (Resolve-Path -LiteralPath $root -ErrorAction Stop).ProviderPath.TrimEnd([IO.Path]::DirectorySeparatorChar)
  $resolvedVenv = (Resolve-Path -LiteralPath $venv -ErrorAction Stop).ProviderPath
  $expectedVenv = Join-Path $resolvedRoot ".venv"
  if (-not [string]::Equals($resolvedVenv, $expectedVenv, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing environment cleanup outside the repository: $resolvedVenv"
  }
  # Inspect one directory at a time so enumeration does not follow a nested junction.
  $pending = New-Object 'System.Collections.Generic.Stack[string]'
  $pending.Push($resolvedVenv)
  while ($pending.Count -gt 0) {
    $directory = $pending.Pop()
    foreach ($child in @(Get-ChildItem -LiteralPath $directory -Force -ErrorAction Stop)) {
      if (($child.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing environment cleanup containing a link or junction: $($child.FullName)"
      }
      if ($child.PSIsContainer) { $pending.Push($child.FullName) }
    }
  }
  Assert-InstallDirectoryHasNoLinks $resolvedVenv
  Add-InstallLog "removing incomplete .venv left by an interrupted setup"
  Remove-Item -LiteralPath $resolvedVenv -Recurse -Force
}

function Invoke-NativeQuiet {
  # Runs a native command for its exit code ($LASTEXITCODE) and stdout lines, dropping
  # stderr. Use it for probes such as "docker info": under Windows PowerShell 5.1 with
  # $ErrorActionPreference = "Stop", redirecting a native command's stderr (2>$null,
  # *>$null) turns any stderr line into a terminating error.
  param([string]$FilePath, [string[]]$Arguments = @())
  $previous = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    return @(& $FilePath @Arguments 2>$null | ForEach-Object { [string]$_ })
  } finally {
    $ErrorActionPreference = $previous
  }
}

# The CUDA version the NVIDIA driver supports, such as "13.2", or $null without a usable NVIDIA GPU.
# Drivers print it as "CUDA Version: 13.2" and newer ones (seen on 621.01) as "CUDA UMD Version: 13.5".
function ConvertFrom-NvidiaSmi {
  param([string]$Text)
  if ($Text -match 'CUDA (?:UMD )?Version\s*:\s*([0-9]+\.[0-9]+)') { return $Matches[1] }
  return $null
}
function Get-DriverCudaVersion {
  if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
  return ConvertFrom-NvidiaSmi ((Invoke-NativeQuiet "nvidia-smi") -join "`n")
}

# Names the PyTorch build to install. A project that uses PyTorch declares one uv dependency group per CUDA
# build in pyproject.toml ([dependency-groups] cu126, cu130, ...), each taking torch from that PyTorch index,
# so the versions are locked in uv.lock. This returns the newest of those groups the driver supports, for
# "uv sync --group <name>", or $null (use the default build) with no NVIDIA GPU or an older driver.
# No CUDA or PyTorch version belongs in a launcher: to support another one, add its group to pyproject.toml.
function Get-CudaGroup {
  param([string]$RepositoryRoot, [string]$DriverVersion = (Get-DriverCudaVersion))
  if (-not $DriverVersion) { return $null }
  $driver = [version]$DriverVersion
  $best = $null
  $bestVersion = $null
  $project = [IO.File]::ReadAllText((Join-Path $RepositoryRoot "pyproject.toml"))
  foreach ($match in [regex]::Matches($project, '(?m)^cu([0-9]+)([0-9])\s*=')) {
    $candidate = [version]("{0}.{1}" -f $match.Groups[1].Value, $match.Groups[2].Value)
    if ($candidate -le $driver -and ($null -eq $bestVersion -or $candidate -gt $bestVersion)) {
      $best = "cu" + $match.Groups[1].Value + $match.Groups[2].Value
      $bestVersion = $candidate
    }
  }
  return $best
}

function Save-InstallDownload {
  param([string]$Url, [string]$Destination, [string]$Label = "download")
  $parent = Split-Path -Parent $Destination
  if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
  $partial = "$Destination.partial"
  Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
  $methods = @()
  $methods += { Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $partial }
  if (Get-Command Start-BitsTransfer -ErrorAction SilentlyContinue) { $methods += { Start-BitsTransfer -Source $Url -Destination $partial } }
  if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
    $methods += { & curl.exe --fail --location --silent --show-error --output $partial $Url; if ($LASTEXITCODE -ne 0) { throw "curl download failed with exit $LASTEXITCODE" } }
  }
  $lastError = $null
  for ($attempt = 0; $attempt -lt 3; $attempt++) {
    $method = $methods[$attempt % $methods.Count]
    try {
      & $method
      if (-not (Test-Path -LiteralPath $partial) -or (Get-Item -LiteralPath $partial).Length -eq 0) { throw "$Label returned an empty file" }
      Move-Item -LiteralPath $partial -Destination $Destination -Force
      Add-InstallLog "$Label completed"
      return
    } catch {
      $lastError = $_
      Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
      if (-not (Test-InstallTransientError $_)) { throw }
      if ($attempt -lt 2) { Start-Sleep -Seconds ([Math]::Pow(2, $attempt)) }
    }
  }
  throw "$Label failed after 3 bounded attempts: $($lastError.Exception.Message)"
}

function Assert-InstallFreeSpace {
  param([string]$Path, [double]$RequiredGB)
  $full = [IO.Path]::GetFullPath($Path)
  $root = [IO.Path]::GetPathRoot($full)
  $drive = [IO.DriveInfo]::new($root)
  $available = $drive.AvailableFreeSpace / 1GB
  if ($available -lt $RequiredGB) { throw "Insufficient disk space for $script:InstallProduct. Required: ${RequiredGB} GB. Available: $([Math]::Round($available, 1)) GB on $root" }
  Add-InstallLog "disk available_gb=$([Math]::Round($available, 1)) required_gb=$RequiredGB"
}

function Complete-Install {
  Add-InstallLog "bootstrap complete"
  Exit-InstallLock
}

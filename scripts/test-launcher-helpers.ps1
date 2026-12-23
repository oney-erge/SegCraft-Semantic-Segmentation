# Checks the launcher helpers in scripts/install-utils.ps1 under the PowerShell that run.bat starts
# (Windows PowerShell 5.1). Run it with:  powershell -NoProfile -File scripts\test-launcher-helpers.ps1
# The launchers were once only parsed, never executed, under 5.1, and a plain "Using CPython ..." line on
# stderr aborted every first run.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "install-utils.ps1")

function Assert-That([bool]$Condition, [string]$Message) {
  if (-not $Condition) { throw "FAILED: $Message" }
  Write-Host "ok: $Message"
}

# 1. stderr output from a native command is captured, not fatal, and the exit code survives.
$result = Invoke-InstallNative "cmd.exe" @("/c", "echo progress on stderr 1>&2 & exit 3")
Assert-That ($result.ExitCode -eq 3) "native exit code is returned (got $($result.ExitCode))"
Assert-That (($result.Output -join " ") -match "progress on stderr") "stderr text is captured as a plain line"
Assert-That ($ErrorActionPreference -eq "Stop") "the caller's ErrorActionPreference is restored"

$clean = Invoke-InstallNative "cmd.exe" @("/c", "echo fine & exit 0")
Assert-That ($clean.ExitCode -eq 0) "a successful command returns exit code 0"

# 2. A quiet probe drops stderr without failing and leaves the exit code in $LASTEXITCODE.
$quiet = Invoke-NativeQuiet "cmd.exe" @("/c", "echo engine not running 1>&2 & exit 1")
Assert-That ($LASTEXITCODE -eq 1) "a quiet probe keeps the exit code (got $LASTEXITCODE)"
Assert-That ($quiet.Count -eq 0) "a quiet probe drops stderr"
$bare = Invoke-NativeQuiet "hostname.exe"
Assert-That (($bare -join "").Length -gt 0) "a quiet probe works without arguments"
$listed = Invoke-NativeQuiet "cmd.exe" @("/c", "echo id-123 & exit 0")
Assert-That (($listed -join " ") -match "id-123") "a quiet probe returns stdout"
Assert-That ($ErrorActionPreference -eq "Stop") "the caller's ErrorActionPreference is restored after a probe"

# 3. An interrupted setup's .venv (no Python inside) is removed; a working one is never touched.
$scratchParent = if ($env:LAUNCHER_TEST_SCRATCH_ROOT) { $env:LAUNCHER_TEST_SCRATCH_ROOT } else { Join-Path $env:LOCALAPPDATA "launcher-kit-test-scratch" }
$scratchParent = [IO.Path]::GetFullPath($scratchParent).TrimEnd([IO.Path]::DirectorySeparatorChar)
$userTemp = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA "Temp")).TrimEnd([IO.Path]::DirectorySeparatorChar)
if ($scratchParent -eq $userTemp -or $scratchParent.StartsWith($userTemp + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
  throw "Launcher test scratch must be outside the Windows user Temp directory."
}
New-Item -ItemType Directory -Path $scratchParent -Force | Out-Null
Assert-InstallDirectoryHasNoLinks $scratchParent
$scratchParent = (Resolve-Path -LiteralPath $scratchParent).ProviderPath.TrimEnd([IO.Path]::DirectorySeparatorChar)
$scratch = Join-Path $scratchParent ("launcher-helper-test-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $scratch | Out-Null
$links = @()
try {
  Initialize-Install -RepositoryRoot $scratch -ProductName "helper test"

  # Both spellings of the driver's CUDA version are read; output without one means no usable GPU.
  Assert-That ((ConvertFrom-NvidiaSmi "| Driver Version: 595.10   CUDA Version: 13.2     |") -eq "13.2") "the older nvidia-smi header is read"
  Assert-That ((ConvertFrom-NvidiaSmi "| KMD Version: 621.01   CUDA UMD Version: 13.5     |") -eq "13.5") "the newer nvidia-smi header is read"
  Assert-That ($null -eq (ConvertFrom-NvidiaSmi "NVIDIA-SMI has failed")) "a failed nvidia-smi selects no CUDA build"

  # The PyTorch build follows the driver and the groups the project declares, never a version in a script.
  Set-Content -LiteralPath (Join-Path $scratch "pyproject.toml") -Value @(
    "[dependency-groups]", 'dev = ["pytest"]', 'cu130 = ["torch"]', 'cu126 = ["torch"]', "[tool.uv.sources]", 'torch = [{ index = "pytorch-cu132", group = "cu132" }]')
  foreach ($case in @(@("13.2", "cu130"), @("13.0", "cu130"), @("12.9", "cu126"), @("12.6", "cu126"), @("12.4", $null), @("", $null))) {
    $group = Get-CudaGroup $scratch $case[0]
    Assert-That ($group -eq $case[1]) "driver CUDA '$($case[0])' selects '$($case[1])' (got '$group')"
  }

  # A lock that fails after its file was opened is released, so the next attempt does not wait on itself.
  $realLog = ${function:Add-InstallLog}
  function Add-InstallLog { param([string]$Message) throw "log unavailable" }
  $failed = $false
  try { Enter-InstallLock -TimeoutSeconds 2 } catch { $failed = $_.Exception.Message -match "log unavailable" }
  Set-Item function:Add-InstallLog $realLog
  Assert-That $failed "a lock failure reports its own cause"
  Enter-InstallLock -TimeoutSeconds 2
  Exit-InstallLock
  Assert-That $true "the lock can be taken again after a failure"

  New-Item -ItemType Directory -Path (Join-Path $scratch ".venv\Lib") -Force | Out-Null
  Remove-IncompleteVenv $scratch
  Assert-That (-not (Test-Path -LiteralPath (Join-Path $scratch ".venv"))) "a .venv without Python is removed"

  New-Item -ItemType Directory -Path (Join-Path $scratch ".venv\Scripts") -Force | Out-Null
  Set-Content -LiteralPath (Join-Path $scratch ".venv\Scripts\python.exe") -Value "stub"
  Remove-IncompleteVenv $scratch
  Assert-That (Test-Path -LiteralPath (Join-Path $scratch ".venv\Scripts\python.exe")) "a .venv with Python is left alone"

  Remove-IncompleteVenv (Join-Path $scratch "does-not-exist")
  Assert-That $true "a missing folder is a no-op"

  Remove-Item -LiteralPath (Join-Path $scratch ".venv\Scripts\python.exe") -Force
  Remove-IncompleteVenv $scratch
  $outside = Join-Path $scratch "outside"
  New-Item -ItemType Directory -Path $outside | Out-Null
  Set-Content -LiteralPath (Join-Path $outside "keep.txt") -Value "keep"
  $link = Join-Path $scratch ".venv"
  New-Item -ItemType Junction -Path $link -Target $outside | Out-Null
  $links += $link
  $refused = $false
  try { Remove-IncompleteVenv $scratch } catch { $refused = $_.Exception.Message -match 'link or junction' }
  Assert-That $refused "a junction as .venv is refused"
  Assert-That (Test-Path -LiteralPath (Join-Path $outside "keep.txt")) "junction target contents survive"
  [IO.Directory]::Delete($link)
  $links = @()

  New-Item -ItemType Directory -Path $link | Out-Null
  $nestedLink = Join-Path $link "nested"
  New-Item -ItemType Junction -Path $nestedLink -Target $outside | Out-Null
  $links += $nestedLink
  $refused = $false
  try { Remove-IncompleteVenv $scratch } catch { $refused = $_.Exception.Message -match 'link or junction' }
  Assert-That $refused "a nested junction is refused"
  Assert-That (Test-Path -LiteralPath (Join-Path $outside "keep.txt")) "nested junction target contents survive"
  [IO.Directory]::Delete($nestedLink)
  $links = @()

  New-Item -ItemType Directory -Path (Join-Path $outside ".venv") | Out-Null
  $rootLink = Join-Path $scratch "linked-repository"
  New-Item -ItemType Junction -Path $rootLink -Target $outside | Out-Null
  $links += $rootLink
  $refused = $false
  try { Remove-IncompleteVenv $rootLink } catch { $refused = $_.Exception.Message -match 'link or junction' }
  Assert-That $refused "a linked repository root is refused"
  Assert-That (Test-Path -LiteralPath (Join-Path $outside ".venv")) "environment through a linked root survives"
  $refused = $false
  try { Remove-IncompleteVenv ([IO.Path]::GetPathRoot($scratch)) } catch { $refused = $_.Exception.Message -match 'filesystem root' }
  Assert-That $refused "filesystem root is refused"
} finally {
  foreach ($linkPath in $links) {
    if (Test-Path -LiteralPath $linkPath) {
      $item = Get-Item -LiteralPath $linkPath -Force
      if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0) { throw "Unexpected test link replacement: $linkPath" }
      [IO.Directory]::Delete($linkPath)
    }
  }
  $resolvedScratch = (Resolve-Path -LiteralPath $scratch -ErrorAction Stop).ProviderPath
  if (-not [string]::Equals($resolvedScratch, $scratch, [StringComparison]::OrdinalIgnoreCase) -or
      -not $resolvedScratch.StartsWith($scratchParent + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean unexpected test path: $resolvedScratch"
  }
  Assert-InstallDirectoryHasNoLinks $resolvedScratch
  Remove-Item -LiteralPath $resolvedScratch -Recurse -Force
}
Write-Host "All launcher helper checks passed."

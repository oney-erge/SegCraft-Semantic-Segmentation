param(
  [ValidateSet("run", "doctor", "repair", "docker", "stop", "logs")]
  [string]$Action = "run",
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
. .\scripts\install-utils.ps1
Initialize-Install -RepositoryRoot $PSScriptRoot -ProductName "SegCraft"
trap { Write-InstallFailure $_; Exit-InstallLock; exit 1 }
$UvVersion = "0.12.5"
$Url = "http://127.0.0.1:8000"
function Resolve-Uv {
  $command = Get-Command uv -ErrorAction SilentlyContinue
  foreach ($candidate in @($(if ($command) { $command.Source }), "$env:USERPROFILE\.local\bin\uv.exe", "$env:USERPROFILE\.cargo\bin\uv.exe")) {
    if ($candidate -and (Test-Path -LiteralPath $candidate)) { return $candidate }
  }
  return $null
}
function Ensure-Uv {
  $uv = Resolve-Uv
  if ($uv) { return $uv }
  $installer = Join-Path $env:TEMP "segcraft-uv-$UvVersion.ps1"
  try {
    Save-InstallDownload -Url "https://astral.sh/uv/$UvVersion/install.ps1" -Destination $installer -Label "uv download"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer
  } finally { Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue }
  $uv = Resolve-Uv
  if (-not $uv) { throw "uv installed but could not be located." }
  return $uv
}
function Wait-Ready {
  for ($i = 0; $i -lt 120; $i++) {
    if (Test-Ready) { return $true }
    Start-Sleep -Milliseconds 500
  }
  return $false
}
# Port 8000 is also LocalDeploy's default, and it answers /health too, so "something answered" is not enough:
# only SegCraft says service = segcraft. Otherwise this launcher reported SegCraft as already running and opened LocalDeploy.
function Test-Ready { try { return ((Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 2).service -eq "segcraft") } catch { return $false } }

if ($Action -in @("docker", "stop", "logs")) {
  $docker = Get-Command docker -ErrorAction SilentlyContinue
  $engineRunning = $false
  if ($docker) { $null = Invoke-NativeQuiet docker @("info"); $engineRunning = ($LASTEXITCODE -eq 0) }
  if ($Action -eq "stop" -and -not $engineRunning) { Write-Host "The native server runs in the foreground. Press Ctrl+C in its terminal to stop it."; exit 0 }
  if ($Action -eq "logs" -and -not $engineRunning) { Write-Host "The native server writes logs to its foreground terminal."; exit 0 }
  if (-not $docker) { throw "Docker is not installed." }
  if (-not $engineRunning) { throw "Docker is installed but its engine is not running." }
  if ($Action -eq "stop") { docker compose down; exit $LASTEXITCODE }
  if ($Action -eq "logs") { docker compose logs --follow; exit $LASTEXITCODE }
  Enter-InstallLock
  Assert-InstallFreeSpace -Path $PSScriptRoot -RequiredGB 3
  docker compose up --detach --build
  if ($LASTEXITCODE -ne 0) { throw "Docker Compose failed to start SegCraft." }
  if (-not (Wait-Ready)) { docker compose logs; throw "SegCraft did not become healthy at $Url." }
  Complete-Install
  Write-Host "SegCraft is ready at $Url" -ForegroundColor Green
  if (-not $NoBrowser) { Start-Process $Url }
  exit 0
}

$uv = Resolve-Uv
if ($Action -eq "doctor") {
  if (-not $uv) { throw "uv is missing. Run .\run.ps1 once." }
  & $uv run --frozen --no-sync segcraft doctor
  exit $LASTEXITCODE
}
# uv.lock holds a CPU build of PyTorch for Windows and one build per CUDA group in pyproject.toml.
$cudaGroup = if ($env:SEGCRAFT_CPU_ONLY -eq "1") { $null } else { Get-CudaGroup $PSScriptRoot }
Enter-InstallLock
Assert-InstallFreeSpace -Path $PSScriptRoot -RequiredGB $(if ($cudaGroup) { 6 } else { 3 })
if (-not $uv) { $uv = Ensure-Uv }
Remove-IncompleteVenv $PSScriptRoot
$syncArgs = @("sync", "--frozen") + $(if ($cudaGroup) {
  Write-Host "NVIDIA GPU found: using the $cudaGroup build of PyTorch (a large download the first time)." -ForegroundColor Cyan
  @("--extra", "app", "--extra", "video", "--extra", "transformers", "--group", $cudaGroup)
} else { @("--extra", "web") })
if ($Action -eq "repair") { $syncArgs += "--reinstall" }
Invoke-InstallRetry "dependency synchronization" {
  $result = Invoke-InstallNative $uv $syncArgs
  if ($result.ExitCode -ne 0) { throw "uv sync failed: $($result.Output -join [Environment]::NewLine)" }
  $result.Output | Write-Host
}
Complete-Install
if (Test-Ready) {
  Write-Host "SegCraft is already running at $Url" -ForegroundColor Green
  if (-not $NoBrowser) { Start-Process $Url }
  exit 0
}
$env:SEGCRAFT_OPEN_BROWSER = if ($NoBrowser) { "0" } else { "1" }
& $uv run --frozen --no-sync segcraft-web
exit $LASTEXITCODE

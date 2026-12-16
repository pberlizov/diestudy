# Installs diestudy on a Windows computer, for this user only:
#   uv, a small program from Astral that installs Python tools (skipped when uv is already installed);
#   diestudy with PyTorch, and its trained networks (131 MB), each checked against its checksum;
#   a "Die study" icon on the desktop, which opens diestudy in the browser.
# Run it in PowerShell with:
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/pberlizov/diestudy/v0.4.1/install.ps1 | iex"

$ErrorActionPreference = "Stop"
$Version = "0.4.1"
$Wheel = if ($env:DIESTUDY_WHEEL) { $env:DIESTUDY_WHEEL } else {
    "https://github.com/pberlizov/diestudy/releases/download/v$Version/diestudy-$Version-py3-none-any.whl" }

function Check($what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)." }
}

$Uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $Uv -and (Test-Path "$env:USERPROFILE\.local\bin\uv.exe")) { $Uv = "$env:USERPROFILE\.local\bin\uv.exe" }
if (-not $Uv) {
    Write-Host "Installing uv."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    Check "Installing uv"
    $Uv = "$env:USERPROFILE\.local\bin\uv.exe"
}

Write-Host "Installing diestudy $Version. The first install downloads Python and PyTorch, which takes a few minutes."
& $Uv tool install --force --python 3.12 "diestudy[deep] @ $Wheel"
Check "Installing diestudy"
$Bin = (& $Uv tool dir --bin).Trim()
& $Uv tool update-shell | Out-Null

Write-Host "Downloading the trained networks."
& "$Bin\diestudy.exe" weights fetch
Check "Downloading the networks"
& "$Bin\diestudy.exe" shortcut
Check "Making the desktop icon"

Write-Host ""
Write-Host "diestudy is installed. Double-click Die study on your desktop to start,"
Write-Host "or type diestudy in a new PowerShell window."

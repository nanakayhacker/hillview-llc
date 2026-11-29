# Creates the "FieldCapture" shortcut(s) to the app: one on the Desktop and,
# unless -DesktopOnly is given, one in the Start Menu. build_windows.bat offers
# the Desktop one (optional); this can also be run by hand:
#   powershell -ExecutionPolicy Bypass -File install_shortcuts.ps1 -ExePath "C:\...\FieldCapture.exe"
# Exits 0 only if every shortcut now exists.
param([Parameter(Mandatory = $true)][string]$ExePath, [switch]$DesktopOnly)

$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $ExePath)) {
    Write-Host "The program is not at $ExePath, so no shortcut can be made."
    exit 1
}
$workDir = Split-Path -Parent $ExePath
$shell = New-Object -ComObject WScript.Shell
$failed = $false
# GetFolderPath returns the REAL Desktop even when Windows has redirected it (for example into OneDrive).
$folders = @([Environment]::GetFolderPath("Desktop"))
if (-not $DesktopOnly) { $folders += [Environment]::GetFolderPath("Programs") }
foreach ($folder in $folders) {
    try {
        $path = Join-Path $folder "FieldCapture.lnk"
        $link = $shell.CreateShortcut($path)
        $link.TargetPath = $ExePath
        $link.WorkingDirectory = $workDir
        $link.Description = "FieldCapture -- alluvial gold exploration data capture"
        $link.Save()
        if (Test-Path -LiteralPath $path) { Write-Host "Shortcut created: $path" } else { throw "the shortcut file was not written" }
    } catch {
        Write-Host "Could not create a shortcut in ${folder}: $($_.Exception.Message)"
        $failed = $true
    }
}
if ($failed) { exit 1 }
exit 0

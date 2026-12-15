:: Ensures Pixi is on PATH, else offers to install it (adapted from Geoscience ANALYST).

@echo off
setlocal enabledelayedexpansion

for /f %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
set "WARN=%ESC%[33m"
set "ERR=%ESC%[31m"
set "OK=%ESC%[32m"
set "R=%ESC%[0m"
set "PIXI_VERSION=0.86.0"
set "PIXI_MSI_SHA256=aa24651fa8d63039d750ef9ae3686fa2c394b9e15c968de07b28826aaf8fefaa"

where pixi >nul 2>nul && exit /b 0

echo.
echo %WARN%[WARN]%R% pixi is not found on your system
echo.
set "confirm=y"
set /p confirm="Do you want to install pixi %PIXI_VERSION%? [Y/n] "
if /i "!confirm!" neq "y" ( echo Installation cancelled. & exit /b 1 )

set "PIXI_MSI=%TEMP%\pixi-%PIXI_VERSION%.msi"
echo Downloading pixi %PIXI_VERSION%...
curl.exe -fsSL -o "%PIXI_MSI%" "https://github.com/prefix-dev/pixi/releases/download/v%PIXI_VERSION%/pixi-x86_64-pc-windows-msvc.msi"
if errorlevel 1 ( echo %ERR%[ERROR]%R% Download failed. & goto :cleanup_fail )

echo Verifying checksum...
for /f "skip=1 tokens=*" %%h in ('certutil -hashfile "%PIXI_MSI%" SHA256') do (
    if not defined ACTUAL_HASH set "ACTUAL_HASH=%%h"
)
if /i "!ACTUAL_HASH!" neq "%PIXI_MSI_SHA256%" ( echo %ERR%[ERROR]%R% Checksum mismatch. Aborting. & goto :cleanup_fail )
echo %OK%[OK]%R% Checksum verified

echo Installing pixi %PIXI_VERSION%...
msiexec /i "%PIXI_MSI%" /norestart
if errorlevel 1 ( echo %ERR%[ERROR]%R% Installation failed. & goto :cleanup_fail )
goto :cleanup_ok

:cleanup_fail
if exist "%PIXI_MSI%" del "%PIXI_MSI%"
exit /b 1

:cleanup_ok
if exist "%PIXI_MSI%" del "%PIXI_MSI%"

where pixi >nul 2>nul
if errorlevel 1 (
    echo %WARN%[WARN]%R% pixi not found in PATH. Please restart your terminal and try again.
    exit /b 1
)
echo %OK%[OK]%R% pixi %PIXI_VERSION% successfully installed

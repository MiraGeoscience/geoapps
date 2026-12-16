:: Starts the geoapps notebooks, installing Pixi first if needed.

@echo off
setlocal EnableDelayedExpansion

pushd "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0ensure-pixi.ps1"
set "EXIT_CODE=!errorlevel!"
if !EXIT_CODE! equ 0 (
  pixi run --frozen --environment runtime start
  set "EXIT_CODE=!errorlevel!"
)
popd

if !EXIT_CODE! neq 0 (
  echo "** ERROR: Failed to start geoapps **"
  pause
)
exit /B %EXIT_CODE%

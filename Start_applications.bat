:: Starts the geoapps notebook applications from the locked Pixi runtime environment.
:: Requires Pixi and uv on PATH (see README.rst).

@echo off
setlocal EnableDelayedExpansion

pushd "%~dp0"
pixi run --frozen --environment runtime start-notebook
set "EXIT_CODE=!errorlevel!"
popd

if !EXIT_CODE! neq 0 (
  echo "** ERROR: Failed to start geoapps **"
  pause
)
exit /B %EXIT_CODE%

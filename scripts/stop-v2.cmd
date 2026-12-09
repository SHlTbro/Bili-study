@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"

set "NO_PAUSE=0"
if /I "%~1"=="--no-pause" set "NO_PAUSE=1"

set "REPO_ROOT=%~dp0.."
set "BACKEND_DIR=%REPO_ROOT%\bili-study-agent"
set "DEFAULT_PY=%BACKEND_DIR%\.venv\Scripts\python.exe"

if defined EDU_PYTHON (
  set "PY_BIN=%EDU_PYTHON%"
) else (
  set "PY_BIN=%DEFAULT_PY%"
)

echo [1/3] Draining backend workers if active...
if exist "%PY_BIN%" (
  pushd "%BACKEND_DIR%"
  "%PY_BIN%" -m app.domains.video_learning.task_worker --stop >nul 2>&1
  "%PY_BIN%" -m app.domains.video_learning.task_worker --wait-stopped --timeout 10 >nul 2>&1
  if exist "scripts\manage_workers.py" (
    "%PY_BIN%" scripts\manage_workers.py stop >nul 2>&1
  )
  popd
)

echo [2/3] Stopping backend :9988 and frontend :3322...
for %%P in (9988 3322) do (
  for /f "tokens=5" %%Q in ('netstat -ano -p tcp ^| findstr /C:":%%P " ^| findstr /C:"LISTENING"') do (
    echo   taskkill pid %%Q ^(port %%P^)
    taskkill /F /T /PID %%Q >nul 2>&1
  )
)

echo [3/3] Done. VM five stores at 192.168.85.101 remain running.
if "%NO_PAUSE%"=="0" pause
exit /b 0

@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "BACKEND_DIR=%ROOT%backend"
set "FRONTEND_DIR=%ROOT%frontend"
set "BACKEND_PYTHON=%BACKEND_DIR%\.venv\Scripts\python.exe"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer was not found on PATH.
    echo Install it from https://www.python.org/downloads/ and enable "Add python.exe to PATH".
    pause
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js 22 or newer and npm were not found on PATH.
    echo Install the LTS release from https://nodejs.org/ and reopen this window.
    pause
    exit /b 1
)

if not exist "%BACKEND_PYTHON%" (
    echo [Setup] Creating Python virtual environment in backend\.venv ...
    python -m venv "%BACKEND_DIR%\.venv"
    if errorlevel 1 (
        echo [ERROR] Could not create the Python virtual environment.
        pause
        exit /b 1
    )
    echo [Setup] Installing backend dependencies ...
    "%BACKEND_PYTHON%" -m pip install --disable-pip-version-check -r "%BACKEND_DIR%\requirements-dev.txt"
    if errorlevel 1 (
        echo [ERROR] Backend dependency installation failed. Check your internet connection and retry.
        pause
        exit /b 1
    )
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo [Setup] Installing frontend dependencies with npm ci ...
    pushd "%FRONTEND_DIR%"
    call npm ci
    if errorlevel 1 (
        popd
        echo [ERROR] Frontend dependency installation failed. Check your internet connection and retry.
        pause
        exit /b 1
    )
    popd
)

echo Starting Margin - AI Research Paper Assistant ...
echo   API docs: http://localhost:8000/docs
echo   App:      http://localhost:3000
echo First start can take a few seconds while the category classifier trains.

start "Margin - Backend" /D "%BACKEND_DIR%" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
start "Margin - Frontend" /D "%FRONTEND_DIR%" cmd /k "npm run dev"

echo Both servers are launching in separate windows. Close those windows to stop them.
endlocal

@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python 3.13 or newer is required. Install it and ensure "python" is on PATH.
        exit /b 1
    )

    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 13) else 1)" >nul 2>nul
    if errorlevel 1 (
        echo Python 3.13 or newer is required. Select a supported Python version as the "python" command.
        exit /b 1
    )

    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create the project virtual environment.
        exit /b 1
    )
)

".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3, 13) else 1)" >nul 2>nul
if errorlevel 1 (
    echo The project environment must use Python 3.13 or newer.
    exit /b 1
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install project dependencies.
    exit /b 1
)

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
".venv\Scripts\python.exe" -m hf_app
exit /b %errorlevel%

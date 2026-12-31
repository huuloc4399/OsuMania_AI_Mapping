@echo off
cd /d "%~dp0"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [LOI] Chua co moi truong .venv. Hay chay setup_windows.bat truoc!
    pause
    exit /b 1
)
"%VENV_PY%" "%~dp0scripts\launch_app.py"
if errorlevel 1 (
    echo.
    echo [LOI] App dong voi ma loi %errorlevel%.
    pause
)

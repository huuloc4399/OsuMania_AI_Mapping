@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
if errorlevel 1 (
    echo.
    echo [LOI] Qua trinh cai dat gap su co. Vui long kiem tra thong bao phia tren.
    pause
    exit /b 1
)
pause

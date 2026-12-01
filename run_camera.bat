@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Setup has not been completed. Please double-click setup_windows.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python integrated_monitor.py --source 0
if errorlevel 1 (
    echo.
    echo The monitor stopped with an error. See README.md troubleshooting.
    pause
)

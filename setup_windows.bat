@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel% equ 0 (
    set "PYTHON=py -3"
) else (
    set "PYTHON=python"
)

%PYTHON% --version || goto :python_error
if not exist ".venv\Scripts\python.exe" %PYTHON% -m venv .venv || goto :error
call ".venv\Scripts\activate.bat" || goto :error

python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt || goto :error
python scripts\download_models.py || goto :error
python -c "import cv2, torch, ultralytics; print('Validation OK - torch=' + torch.__version__ + ', CUDA=' + str(torch.cuda.is_available()) + ', ultralytics=' + ultralytics.__version__)" || goto :error
python integrated_monitor.py --help || goto :error

echo.
echo Setup complete. Double-click run_camera.bat to start the camera monitor.
pause
exit /b 0

:python_error
echo Python 3.10 or 3.11 was not found. Install it from https://www.python.org/downloads/ and select "Add Python to PATH".
pause
exit /b 1

:error
echo.
echo Setup failed. Review the error above, then see README.md troubleshooting.
pause
exit /b 1

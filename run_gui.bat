@echo off
rem Launch the FYP traffic signal optimisation GUI. Run setup_windows.bat once first.
setlocal
cd /d "%~dp0src"
rem ---- find Python: prefer 3.12, then the py launcher default, then python
set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY (py --version >nul 2>&1 && set "PY=py")
if not defined PY (python --version >nul 2>&1 && set "PY=python")
if not defined PY (
    echo.
    echo  Python was not found. Install Python 3.12 from
    echo  https://www.python.org/downloads/windows/  and tick
    echo  "Add python.exe to PATH" on the first screen. See SETUP_GUIDE.txt.
    echo.
    pause
    exit /b 1
)

echo Starting the GUI (keep this window open while it runs)...
%PY% gui.py
if errorlevel 1 (
    echo.
    echo  The GUI stopped with an error - see the messages above.
    echo  If this is a new computer, run setup_windows.bat first.
    pause
)

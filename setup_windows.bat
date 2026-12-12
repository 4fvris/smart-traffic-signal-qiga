@echo off
rem ======================================================================
rem  One-time setup for the FYP traffic signal optimisation system.
rem  Installs SUMO and the Python packages, then runs a self-test.
rem  Requires Python 3.12 (3.13 / 3.14 also work). See SETUP_GUIDE.txt.
rem ======================================================================
setlocal
cd /d "%~dp0"
title FYP system setup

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

echo Using:
%PY% --version
%PY% -c "import sys; v=sys.version_info[:2]; sys.exit(0 if (3,12)<=v<=(3,14) else 1)" || (
    echo.
    echo  WARNING: this Python version is not 3.12-3.14. The SUMO packages
    echo  may not install. Python 3.12 is recommended - see SETUP_GUIDE.txt.
    echo.
)
%PY% -c "import tkinter" >nul 2>&1 || (
    echo.
    echo  WARNING: tkinter is missing, so the GUI will not open. Re-run the
    echo  Python installer, choose Modify, and tick "tcl/tk and IDLE".
    echo.
)

echo.
echo === Installing packages (about 300 MB, several minutes) ===
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo  Package installation FAILED. Check the internet connection and the
    echo  Python version, then run this file again.
    pause
    exit /b 1
)

echo.
echo === Self-test ===
cd src
%PY% -c "import simulation, sumolib; print('simulation backend :', simulation.backend_name()); print('sumo-gui           :', sumolib.checkBinary('sumo-gui'))"
if errorlevel 1 goto failed
echo.
echo Running every scenario once (a few seconds)...
%PY% simulation.py
if errorlevel 1 goto failed

echo.
echo ======================================================================
echo  Setup complete. "simulation backend" above should read libsumo.
echo  Start the GUI with run_gui.bat
echo ======================================================================
pause
exit /b 0

:failed
echo.
echo  Self-test FAILED - see the messages above and SETUP_GUIDE.txt, Section 9.
pause
exit /b 1

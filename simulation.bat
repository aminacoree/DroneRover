@echo off 
setlocal

set "SCRIPT_PATH=%~dp0main.py"
set "CONFIG_PATH=%~dp0launch.ini"

if not exist "%CONFIG_PATH%" (
    echo Config file not found:
    echo %CONFIG_PATH%
    pause
    exit /b 1
)

for /f "usebackq tokens=1,* delims==" %%A in ("%CONFIG_PATH%") do (
    set "%%A=%%B"
)

echo ISAAC_PATH=%ISAAC_PATH%


if not exist "%ISAAC_PATH%" (
    echo Isaac Sim not found
    pause
    exit /b 1
)

cd /d "%ISAAC_PATH%"
call python.bat "%SCRIPT_PATH%"
pause 

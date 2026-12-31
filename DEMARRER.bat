@echo off
cd /d "%~dp0"
py -3.12 -V >nul 2>&1
if errorlevel 1 goto autre
py -3.12 main.py
goto fin
:autre
python main.py
:fin
pause

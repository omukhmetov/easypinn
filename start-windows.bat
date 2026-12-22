@echo off
cd /d "%~dp0"
py -3 --version >nul 2>&1
if not errorlevel 1 (
  py -3 start.py
  goto end
)
python --version >nul 2>&1
if not errorlevel 1 (
  python start.py
  goto end
)
echo Python is not installed. Get it here, then start this file again:
echo https://www.python.org/downloads/
start https://www.python.org/downloads/
:end
pause

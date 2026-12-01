@echo off
REM One-time setup: creates a venv and installs everything (needs Python 3.10+)
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Now run start_frontend.bat
pause

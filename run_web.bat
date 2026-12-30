@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8088"
".venv\Scripts\python.exe" web_server.py --port 8088
pause

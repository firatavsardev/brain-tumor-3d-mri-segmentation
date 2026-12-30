@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\streamlit.exe" run app.py --server.port 8501
pause

@echo off
cd /d "%~dp0"
"..\.venv\Scripts\python.exe" runner.pyc --port 8775
pause

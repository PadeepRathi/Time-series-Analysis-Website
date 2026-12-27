@echo off
cd /d "%~dp0"
if exist "dist_protected\runner.pyc" (
    ".venv\Scripts\python.exe" "dist_protected\runner.pyc" --port 8775
) else (
    ".venv\Scripts\python.exe" app.py --port 8775
)
pause

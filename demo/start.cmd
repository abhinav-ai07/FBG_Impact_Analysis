@echo off
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m demo.server --open
) else (
    python -m demo.server --open
)
if errorlevel 1 pause

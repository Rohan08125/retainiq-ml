@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. Follow the Windows setup in README.md.
    exit /b 1
)
rem src.launch defaults to API 18002 and dashboard 18503. Arguments can override them.
".venv\Scripts\python.exe" -m src.launch %*
exit /b %errorlevel%


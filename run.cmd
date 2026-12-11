@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Chua co moi truong Python. Chay setup.ps1 truoc.
  echo powershell -ExecutionPolicy Bypass -File setup.ps1
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 main_app.py %*
if errorlevel 1 pause

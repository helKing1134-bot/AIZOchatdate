@echo off
rem Removes an old emokit copy that is loaded before this folder (needs administrator rights).
net session >nul 2>nul
if %errorlevel% neq 0 (
  echo Asking for administrator rights...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0install.py" --remove-old
) else (
  python "%~dp0install.py" --remove-old
)
echo.
pause

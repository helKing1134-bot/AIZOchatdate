@echo off
rem emokit install helper. Double-click to run.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0install.py"
) else (
  python "%~dp0install.py"
)
echo.
pause

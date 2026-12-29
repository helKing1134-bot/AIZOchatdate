@echo off
rem Opens the emokit app window (no console needed after this).
cd /d "%USERPROFILE%"
where pyw >nul 2>nul
if %errorlevel%==0 (
  start "" pyw -3 -m emokit.app
) else (
  start "" pythonw -m emokit.app
)

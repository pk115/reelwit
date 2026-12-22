@echo off
setlocal
where py >nul 2>&1
if errorlevel 1 goto plain
py -3.12 -X utf8 "%~dp0install.py" %*
goto finish
:plain
python -X utf8 "%~dp0install.py" %*
:finish
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%

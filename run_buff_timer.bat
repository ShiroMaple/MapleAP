@echo off
setlocal
cd /d "%~dp0"
python buff_timer.py %*
endlocal

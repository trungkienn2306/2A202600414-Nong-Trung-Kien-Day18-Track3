@echo off
set PYTHONUTF8=1
.venv\Scripts\python.exe -u main.py > run_output.txt 2>&1
echo Exit code: %ERRORLEVEL%

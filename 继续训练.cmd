@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
".venv/Scripts/python.exe" -B -u train50.py >> results\batch.log 2>> results\batch.err
if errorlevel 1 (pause & exit /b 1)
".venv/Scripts/python.exe" -B -u -X utf8 verify24.py > results\verify.log 2>&1
if errorlevel 1 pause

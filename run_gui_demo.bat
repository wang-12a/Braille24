@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal
set "OMP_NUM_THREADS=1"
set "MPLCONFIGDIR=%~dp0cache"
set "PYTHONPATH="
".venv\Scripts\python.exe" -B -X utf8 gui_demo.py
if errorlevel 1 pause

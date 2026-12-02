@echo off
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
"%~dp0.venv\Scripts\python.exe" "%~dp0engine\engine_cli.py" %*

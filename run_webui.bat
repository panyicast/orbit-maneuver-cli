@echo off
setlocal
set PYTHONPATH=
set PYTHONHOME=
echo Starting SMART Orbit Strategy WebUI at http://127.0.0.1:8765/ ...
"%~dp0.venv\Scripts\python.exe" "%~dp0webui\server.py" --host 127.0.0.1 --port 8765 %*

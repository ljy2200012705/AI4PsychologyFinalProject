@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m part3.demo --chain-gpu 3 --port 7864 --open
if errorlevel 1 pause

@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m part3.demo --open
if errorlevel 1 pause

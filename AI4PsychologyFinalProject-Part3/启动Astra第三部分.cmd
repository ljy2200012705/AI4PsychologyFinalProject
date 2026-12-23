@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if not defined PART3_GPU set "PART3_GPU=0"
"%PYTHON%" -B -X utf8 -m part3.demo --chain-gpu "%PART3_GPU%" --part3-openai --openai-model gpt-6.3-astra --port 7866 --open
if errorlevel 1 pause

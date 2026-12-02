@echo off
rem Usage: run.bat [text|ptt|continuous]
cd /d "%~dp0"
if "%~1"=="" (
  .venv\Scripts\python agent.py
) else (
  .venv\Scripts\python agent.py --mode %1
)

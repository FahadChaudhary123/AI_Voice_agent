@echo off
rem Opens the voice agent in a window (no console).
cd /d "%~dp0"
start "" .venv\Scripts\pythonw.exe gui.py

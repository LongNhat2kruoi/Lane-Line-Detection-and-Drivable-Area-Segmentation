@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m road.demo --open
if errorlevel 1 pause

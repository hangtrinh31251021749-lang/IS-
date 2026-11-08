@echo off
title MCI Clinical Platform - Local Demo
cd /d "%~dp0"
if exist "C:\Users\NHU QUYNH\AppData\Local\Programs\Python\Python311\python.exe" (
    "C:\Users\NHU QUYNH\AppData\Local\Programs\Python\Python311\python.exe" run_local.py
) else (
    python run_local.py
)
pause

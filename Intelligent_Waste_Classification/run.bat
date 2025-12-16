@echo off
chcp 65001 >nul
echo ========================================
echo Intelligent Waste Classification System - Quick Start
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found, please install Python 3.8+
    pause
    exit /b 1
)

echo Python environment check passed
echo.

REM Check dependencies
echo Checking system dependencies...
python -c "import torch; import cv2; import tkinter; import serial; print('Dependencies OK')" 2>nul
if errorlevel 1 (
    echo.
    echo Some dependencies may be missing. Continue anyway? (Y/N)
    set /p choice=
    if /i "%choice%" neq "Y" (
        echo.
        echo Please run: python install_dependencies.py
        pause
        exit /b 1
    )
)

echo.
echo Starting Intelligent Waste Classification System...
python main_app.py

pause

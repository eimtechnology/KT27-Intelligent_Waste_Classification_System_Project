#!/bin/bash

echo "========================================"
echo "Intelligent Waste Classification System - Quick Start"
echo "========================================"
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 not found, please install Python 3.8+"
    exit 1
fi

echo "Python environment check passed"
echo

# Check dependencies
echo "Checking system dependencies..."
python3 -c "import torch; import cv2; import tkinter; import serial; print('Dependencies OK')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo
    echo "Some dependencies may be missing. Continue anyway? (y/N)"
    read -r choice
    if [[ ! "$choice" =~ ^[Yy]$ ]]; then
        echo
        echo "Please run: python3 install_dependencies.py"
        exit 1
    fi
fi

echo
echo "Starting Intelligent Waste Classification System..."
python3 main_app.py

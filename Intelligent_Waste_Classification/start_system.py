#!/usr/bin/env python3
"""
Intelligent Waste Classification System - Quick Start Script
"""

import sys
import os


def main():
    print("=" * 50)
    print("Intelligent Waste Classification System")
    print("=" * 50)
    
    # Check model file
    model_files = [
        'final_model_garbage_efficientnet_b3_adamw_label_smoothing.pth',
        'best_model_garbage_efficientnet_b3_adamw_label_smoothing.pth',
        'final_model_garbage_xception_pytorch.pth'
    ]
    
    model_found = False
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"✓ Found model file: {model_file}")
            model_found = True
            break
    
    if not model_found:
        print("✗ Model file not found")
        print("Please ensure one of the following files exists in the current directory:")
        for model_file in model_files:
            print(f"  - {model_file}")
        input("Press Enter to exit...")
        return
    
    # Check dependencies
    try:
        import torch
        import cv2
        import tkinter
        import serial
        import numpy
        import PIL
        print("✓ Dependency check passed")
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please install required dependencies:")
        print("\nMethod 1: Automatic Installation")
        print("python install_dependencies.py")
        print("\nMethod 2: Manual Installation")
        print("pip install -r requirements_simple.txt")
        input("Press Enter to exit...")
        return
    
    print("\nStarting application...")
    
    # Start application
    try:
        from main_app import SmartTrashClassifier
        import tkinter as tk
        
        root = tk.Tk()
        app = SmartTrashClassifier(root)
        root.mainloop()
    except Exception as e:
        print(f"Failed to start: {e}")
        input("Press Enter to exit...")


if __name__ == "__main__":
    main()

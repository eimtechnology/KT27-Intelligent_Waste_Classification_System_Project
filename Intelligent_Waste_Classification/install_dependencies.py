#!/usr/bin/env python3
"""
Intelligent Waste Classification System - Dependency Installation Script
Automatically installs and checks required Python packages.
"""

import subprocess
import sys
import os
from pathlib import Path


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python version too low, requires Python 3.8+")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def install_package(package, version=None):
    """Install a single package"""
    try:
        if version:
            package_spec = f"{package}{version}"
        else:
            package_spec = package
            
        print(f"Installing {package_spec}...")
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", package_spec
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"✓ {package} installed successfully")
            return True
        else:
            print(f"✗ {package} installation failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ {package} installation error: {e}")
        return False


def check_package(package):
    """Check if package is installed"""
    try:
        __import__(package)
        print(f"✓ {package} is installed")
        return True
    except ImportError:
        print(f"✗ {package} is not installed")
        return False


def main():
    """Main function"""
    print("=" * 60)
    print("Intelligent Waste Classification System - Dependency Installation")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Core dependencies list
    core_dependencies = [
        ("torch", ">=2.0.0"),
        ("torchvision", ">=0.15.0"),
        ("numpy", ">=1.24.0,<2.0.0"),
        ("pandas", ">=2.0.0"),
        ("opencv-python", ">=4.8.0"),
        ("Pillow", ">=10.0.0"),
        ("matplotlib", ">=3.7.0"),
        ("tqdm", ">=4.65.0"),
        ("pyserial", ">=3.5"),
    ]
    
    # Optional dependencies
    optional_dependencies = [
        ("albumentations", ">=1.3.0"),
        ("tensorboard", ">=2.13.0"),
        ("psutil", ">=5.9.0"),
    ]
    
    print("\n1. Checking existing installations...")
    missing_core = []
    for package, version in core_dependencies:
        package_name = package.split('-')[0]  # Handle opencv-python etc.
        if not check_package(package_name):
            missing_core.append((package, version))
    
    if not missing_core:
        print("✓ All core dependencies are installed")
    else:
        print(f"\n2. Installing missing core dependencies ({len(missing_core)})...")
        failed_installations = []
        
        for package, version in missing_core:
            if not install_package(package, version):
                failed_installations.append(package)
        
        if failed_installations:
            print(f"\n❌ The following packages failed to install: {', '.join(failed_installations)}")
            print("Please install manually or check network connection")
            return False
    
    print("\n3. Installing optional dependencies...")
    for package, version in optional_dependencies:
        install_package(package, version)
    
    print("\n4. Final verification...")
    all_packages = core_dependencies + optional_dependencies
    all_installed = True
    
    for package, _ in all_packages:
        package_name = package.split('-')[0]
        if not check_package(package_name):
            all_installed = False
    
    if all_installed:
        print("\n🎉 All dependencies installed successfully!")
        print("\nYou can now run:")
        print("  python main_app.py")
        return True
    else:
        print("\n⚠ Some dependencies may have issues, but the system might still work")
        return True


if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\nInstallation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nInstallation script error: {e}")
        sys.exit(1)

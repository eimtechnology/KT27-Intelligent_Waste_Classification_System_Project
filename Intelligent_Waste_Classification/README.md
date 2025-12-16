# Intelligent Waste Classification System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
</p>

An AI-powered waste classification system with hardware integration for automated waste sorting.

## 🎯 Overview

This system uses deep learning to automatically classify waste into 4 categories and controls servo motors to open the corresponding waste bins.

### Waste Categories

| Category | Description | Command |
|----------|-------------|---------|
| **Battery** | Hazardous waste | `4` |
| **General Waste** | Non-recyclable waste | `1` |
| **Organic Waste** | Food waste, plant matter | `2` |
| **Recyclables** | Paper, plastic, metal, glass | `3` |

## ✨ Features

- 🤖 **AI Classification** - EfficientNet, ResNet, Xception models
- 📷 **Real-time Camera** - Live classification from webcam
- 🔧 **Hardware Control** - Servo motor integration
- 💻 **Cross-Platform** - Windows, macOS, Linux support
- 🎨 **Modern GUI** - User-friendly interface

## 🚀 Quick Start

### 1. Install Dependencies

```bash
python install_dependencies.py
```

Or manually:
```bash
pip install -r requirements_simple.txt
```

### 2. Prepare Dataset

Download the dataset and place it in `garbage_dataset/`:

```
garbage_dataset/
├── battery/
├── Garbage/
├── Organics/
└── Recyclables/
```

### 3. Train Model (Optional)

```bash
python training/train_garbage.py --backbone efficientnet_b3 --num_epochs 30
```

### 4. Run Application

**Windows:**
```bash
run.bat
```

**macOS/Linux:**
```bash
./run.sh
```

Or directly:
```bash
python main_app.py
```

## 📁 Project Structure

```
Intelligent_Waste_Classification/
│
├── main_app.py              # Main GUI application (Tkinter)
├── desktop_gui_app.py       # Alternative GUI (PyQt5)
├── config.py                # System configuration
│
├── training/                # Model training scripts
│   ├── train_garbage.py     # Multi-backbone trainer
│   └── train_xception.py    # Xception model trainer
│
├── hardware_code/           # Hardware firmware (MicroPython)
│   ├── main.py              # Main controller
│   ├── servo_test.py        # Servo test program
│   └── README.md            # Hardware documentation
│
├── firmware/                # Legacy firmware folder
│
├── garbage_dataset/         # Training dataset
├── models/                  # Trained models
│
├── install_dependencies.py  # Dependency installer
├── start_system.py          # Quick start script
├── run.bat                  # Windows launcher
└── run.sh                   # macOS/Linux launcher
```

## 🔧 Hardware Setup

### GPIO Configuration

| Pin | Function |
|-----|----------|
| GPIO 20 | General Waste Bin Servo |
| GPIO 17 | Organic Waste Bin Servo |
| GPIO 16 | Recyclables Bin Servo |
| GPIO 14 | Servo Power Enable |

### Communication Protocol

Send commands via serial port (115200 baud):
- `1` - Open General Waste bin
- `2` - Open Organic Waste bin
- `3` - Open Recyclables bin
- `4` - Battery (no action)
- `test` - Test all servos
- `ping` - Connection test

## 📊 Training Options

```bash
# Basic training
python training/train_garbage.py --backbone efficientnet_b3 --num_epochs 30

# Advanced options
python training/train_garbage.py \
    --backbone efficientnet_b3 \
    --num_epochs 50 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --optimizer adamw \
    --loss_function label_smoothing \
    --use_mixup \
    --use_cutmix
```

### Supported Backbones
- `efficientnet_b0`, `efficientnet_b3`
- `resnet18`, `resnet34`, `resnet50`
- `mobilenet_v2`
- `xception`

## ❓ Troubleshooting

**Python not found:**
- Windows: Reinstall Python with "Add to PATH" checked
- macOS: `brew install python3`
- Linux: `sudo apt install python3 python3-pip`

**Missing dependencies:**
```bash
python install_dependencies.py
```

**Camera not working:**
- Check camera permissions
- Try different camera index

**Serial connection failed:**
- Verify USB cable connection
- Check correct COM port / device

## 📄 License

MIT License - See LICENSE file for details.

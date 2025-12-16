# Hardware Code

MicroPython firmware for the Intelligent Waste Classification System hardware controller.

## Files

| File | Description |
|------|-------------|
| `main.py` | Main hardware controller - receives commands and controls servos |
| `servo_test.py` | Servo testing program - tests all three servos |

## Hardware Requirements

- **Microcontroller**: Raspberry Pi Pico or ESP32 with MicroPython
- **Servos**: 3x SG90 or similar servo motors
- **Power**: Separate 5V power supply for servos (recommended)

## GPIO Pin Configuration

| GPIO Pin | Function |
|----------|----------|
| GPIO 20 | General Waste Bin Servo |
| GPIO 17 | Organic Waste Bin Servo |
| GPIO 16 | Recyclables Bin Servo |
| GPIO 14 | Servo Power Enable |
| GPIO 0 | UART TX |
| GPIO 1 | UART RX |

## Communication Protocol

Serial communication at **115200 baud**.

### Commands

| Command | Action |
|---------|--------|
| `1` | Open General Waste Bin |
| `2` | Open Organic Waste Bin |
| `3` | Open Recyclables Bin |
| `4` | Hazardous Waste (no action) |
| `test` | Test all servos sequentially |
| `ping` | Connection test (returns "pong") |
| `status` | Get system status |

### Response Format

JSON formatted responses:

```json
{"type": "classification_result", "command": "1", "bin_opened": true, "timestamp": 12345.67}
{"type": "pong", "timestamp": 12345.67}
{"type": "system_status", "status": "ready", "timestamp": 12345.67}
```

## Installation

1. Install MicroPython on your microcontroller
2. Copy `main.py` to the device (as `main.py` for auto-start)
3. Connect via USB or UART

## Testing

Run the servo test to verify hardware connections:

```python
import servo_test
servo_test.main()
```

Or copy `servo_test.py` to the device and run it.

## Servo Calibration

Default angles can be adjusted in the code:
- `closed_angle = 110` - Bin closed position
- `open_angle = 160` - Bin open position

PWM duty cycle calibration:
- `servo_min_duty = 1802` - 0 degrees
- `servo_max_duty = 7864` - 180 degrees

Adjust these values based on your specific servo motors.


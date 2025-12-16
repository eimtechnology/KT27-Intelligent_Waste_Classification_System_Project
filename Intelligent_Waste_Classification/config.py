"""
Intelligent Waste Classification System - Configuration File
Contains hardware pin configurations, communication parameters, and model settings.
"""

# Hardware Pin Configuration
HARDWARE_CONFIG = {
    # UART Communication
    'UART': {
        'TX_PIN': 0,        # Transmit pin
        'RX_PIN': 1,        # Receive pin
        'BAUDRATE': 115200  # Baud rate
    },
    
    # ST7789 Display Pins
    'DISPLAY': {
        'SPI_SCK': 10,      # SPI clock pin
        'SPI_MOSI': 11,     # SPI data pin
        'RESET_PIN': 12,    # Reset pin
        'CS_PIN': 9,        # Chip select pin
        'DC_PIN': 8,        # Data/command pin
        'BACKLIGHT_PIN': 13, # Backlight pin
        'WIDTH': 135,       # Display width
        'HEIGHT': 240,      # Display height
        'ROTATION': 0       # Rotation angle
    },
    
    # Servo Pin Configuration
    'SERVOS': {
        'GARBAGE_PIN': 20,    # General waste bin servo
        'ORGANIC_PIN': 17,    # Organic waste bin servo
        'RECYCLABLE_PIN': 16, # Recyclable bin servo
        'FREQUENCY': 50,      # PWM frequency
        'CLOSED_DUTY': 25,    # Closed position duty cycle
        'OPEN_DUTY': 125      # Open position duty cycle
    },
    
    # Status LED
    'STATUS_LED': {
        'PIN': 25  # Status indicator LED pin
    }
}

# Software Configuration
SOFTWARE_CONFIG = {
    # AI Model Configuration
    'MODEL': {
        'PATH': 'final_model_garbage_efficientnet_b3_adamw_label_smoothing.pth',
        'INPUT_SIZE': (224, 224),
        'NUM_CLASSES': 4,
        'CLASS_NAMES': ['battery', 'Garbage', 'Organics', 'Recyclables'],
        'CLASS_NAMES_DISPLAY': ['Battery', 'General Waste', 'Organic Waste', 'Recyclables']
    },
    
    # Image Processing Configuration
    'IMAGE_PROCESSING': {
        'NORMALIZE_MEAN': [0.485, 0.456, 0.406],
        'NORMALIZE_STD': [0.229, 0.224, 0.225],
        'CONFIDENCE_THRESHOLD': 0.5  # Confidence threshold
    },
    
    # Camera Configuration
    'CAMERA': {
        'DEFAULT_ID': 0,
        'FRAME_WIDTH': 640,
        'FRAME_HEIGHT': 480,
        'FPS': 30
    },
    
    # GUI Configuration
    'GUI': {
        'WINDOW_WIDTH': 1400,
        'WINDOW_HEIGHT': 900,
        'CAMERA_PREVIEW_WIDTH': 640,
        'CAMERA_PREVIEW_HEIGHT': 480
    }
}

# Communication Protocol Configuration
COMMUNICATION_CONFIG = {
    # Message Type Definitions
    'MESSAGE_TYPES': {
        'CLASSIFICATION_RESULT': 'classification_result',
        'TEST_SERVOS': 'test_servos',
        'TEST_SERVO': 'test_servo',
        'GET_STATUS': 'get_status',
        'PING': 'ping',
        'PONG': 'pong',
        'SYSTEM_STATUS': 'system_status'
    },
    
    # Serial Port Configuration
    'SERIAL': {
        'DEFAULT_BAUDRATE': 115200,
        'TIMEOUT': 1,
        'AVAILABLE_BAUDRATES': [9600, 19200, 38400, 57600, 115200]
    }
}

# System Status Configuration
SYSTEM_CONFIG = {
    # System Status Definitions
    'STATUS': {
        'READY': 'ready',
        'PROCESSING': 'processing',
        'ERROR': 'error',
        'TESTING': 'testing'
    },
    
    # Bin Types
    'BIN_TYPES': {
        'GARBAGE': 'Garbage',
        'ORGANIC': 'Organics',
        'RECYCLABLE': 'Recyclables',
        'BATTERY': 'battery'
    },
    
    # Servo Control Timing
    'SERVO_TIMING': {
        'OPEN_DURATION': 3,    # Open duration (seconds)
        'CLOSE_DELAY': 0.5     # Close delay (seconds)
    }
}

# Logging Configuration
LOGGING_CONFIG = {
    'LOG_LEVEL': 'INFO',
    'LOG_FORMAT': '[{timestamp}] {message}',
    'LOG_FILE': 'trash_classification.log',
    'MAX_LOG_SIZE': 1024 * 1024,  # 1MB
    'BACKUP_COUNT': 5
}

# Error Handling Configuration
ERROR_CONFIG = {
    'MAX_RETRY_COUNT': 3,
    'RETRY_DELAY': 1,  # seconds
    'TIMEOUT': 10      # seconds
}

# Development Environment Configuration
DEV_CONFIG = {
    'DEBUG_MODE': True,
    'SIMULATION_MODE': False,  # Hardware simulation mode
    'LOG_TO_FILE': True,
    'LOG_TO_CONSOLE': True
}


def get_config(section, key=None):
    """Get configuration value"""
    config_map = {
        'hardware': HARDWARE_CONFIG,
        'software': SOFTWARE_CONFIG,
        'communication': COMMUNICATION_CONFIG,
        'system': SYSTEM_CONFIG,
        'logging': LOGGING_CONFIG,
        'error': ERROR_CONFIG,
        'dev': DEV_CONFIG
    }
    
    if section not in config_map:
        raise ValueError(f"Unknown configuration section: {section}")
        
    if key is None:
        return config_map[section]
    else:
        return config_map[section].get(key)


def validate_config():
    """Validate configuration validity"""
    errors = []
    
    # Validate hardware configuration
    try:
        hardware = get_config('hardware')
        required_pins = [
            'UART.TX_PIN', 'UART.RX_PIN',
            'DISPLAY.SPI_SCK', 'DISPLAY.SPI_MOSI',
            'SERVOS.GARBAGE_PIN', 'SERVOS.ORGANIC_PIN', 'SERVOS.RECYCLABLE_PIN'
        ]
        
        for pin_path in required_pins:
            section, key = pin_path.split('.')
            if key not in hardware[section]:
                errors.append(f"Missing hardware configuration: {pin_path}")
                
    except Exception as e:
        errors.append(f"Hardware configuration validation failed: {e}")
    
    # Validate software configuration
    try:
        software = get_config('software')
        if 'PATH' not in software['MODEL']:
            errors.append("Missing model path configuration")
    except Exception as e:
        errors.append(f"Software configuration validation failed: {e}")
    
    return errors


if __name__ == "__main__":
    # Configuration validation test
    errors = validate_config()
    if errors:
        print("Configuration validation failed:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("Configuration validation passed")

"""
Intelligent Waste Classification System - Desktop GUI Application
Professional visualization interface program

Features:
- Real-time camera preview
- AI model loading and inference
- Serial communication management
- System status monitoring
- User interaction control
"""

import sys
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageQt
import numpy as np
import json
import time
import threading
import serial
import serial.tools.list_ports
from datetime import datetime
import os

# GUI Framework
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QGridLayout, QLabel, QPushButton, 
                             QComboBox, QTextEdit, QGroupBox, QProgressBar,
                             QSlider, QSpinBox, QCheckBox, QTabWidget,
                             QTableWidget, QTableWidgetItem, QMessageBox,
                             QFileDialog, QSplitter, QFrame)
from PyQt5.QtCore import QTimer, QThread, pyqtSignal, Qt, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QIcon

# Import pretrained models
from torchvision import models
import torch.nn.functional as F


class TrashClassifier(nn.Module):
    """Waste Classification Model Class"""
    
    def __init__(self, num_classes=4):
        super(TrashClassifier, self).__init__()
        # Use pretrained EfficientNet-B3
        self.model = models.efficientnet_b3(pretrained=True)
        
        # Modify final classification layer
        num_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_features, num_classes)
        )
        
    def forward(self, x):
        return self.model(x)


class CameraThread(QThread):
    """Camera Thread"""
    frame_ready = pyqtSignal(np.ndarray)
    
    def __init__(self, camera_id=0):
        super().__init__()
        self.camera_id = camera_id
        self.running = False
        self.cap = None
        
    def run(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"Cannot open camera {self.camera_id}")
            return
            
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Convert to RGB format
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(frame_rgb)
            else:
                break
                
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()


class SerialThread(QThread):
    """Serial Communication Thread"""
    data_received = pyqtSignal(dict)
    connection_status = pyqtSignal(bool)
    
    def __init__(self):
        super().__init__()
        self.serial_port = None
        self.running = False
        
    def connect_serial(self, port, baudrate=115200):
        """Connect to serial port"""
        try:
            self.serial_port = serial.Serial(port, baudrate, timeout=1)
            self.connection_status.emit(True)
            return True
        except Exception as e:
            print(f"Serial connection failed: {e}")
            self.connection_status.emit(False)
            return False
            
    def disconnect_serial(self):
        """Disconnect serial port"""
        if self.serial_port:
            self.serial_port.close()
        self.connection_status.emit(False)
        
    def send_command(self, command):
        """Send command to hardware"""
        if self.serial_port and self.serial_port.is_open:
            try:
                message = json.dumps(command) + '\n'
                self.serial_port.write(message.encode())
                return True
            except Exception as e:
                print(f"Failed to send command: {e}")
                return False
        return False
        
    def run(self):
        """Serial listener thread"""
        self.running = True
        while self.running:
            if self.serial_port and self.serial_port.is_open:
                try:
                    if self.serial_port.in_waiting:
                        data = self.serial_port.readline()
                        if data:
                            try:
                                message = json.loads(data.decode().strip())
                                self.data_received.emit(message)
                            except json.JSONDecodeError:
                                pass
                except Exception as e:
                    print(f"Serial read error: {e}")
                    break
            time.sleep(0.1)
            
    def stop(self):
        self.running = False
        self.disconnect_serial()


class TrashClassificationGUI(QMainWindow):
    """Intelligent Waste Classification System GUI Main Window"""
    
    def __init__(self):
        super().__init__()
        self.camera_thread = None
        self.serial_thread = None
        self.model = None
        self.class_names = ['battery', 'Garbage', 'Organics', 'Recyclables']
        self.class_names_display = ['Battery', 'General Waste', 'Organic Waste', 'Recyclables']
        
        self.init_ui()
        self.init_model()
        self.init_serial()
        
    def init_ui(self):
        """Initialize user interface"""
        self.setWindowTitle("Intelligent Waste Classification System v1.0")
        self.setGeometry(100, 100, 1400, 900)
        
        # Set styles
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f0f0;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                border: none;
                color: white;
                padding: 8px 16px;
                text-align: center;
                font-size: 14px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        
        # Create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create main layout
        main_layout = QHBoxLayout(central_widget)
        
        # Create splitter
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # Left panel - Camera and control
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Right panel - Status and logs
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter ratio
        splitter.setSizes([800, 600])
        
    def create_left_panel(self):
        """Create left panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Camera preview area
        camera_group = QGroupBox("Camera Preview")
        camera_layout = QVBoxLayout(camera_group)
        
        self.camera_label = QLabel()
        self.camera_label.setMinimumSize(640, 480)
        self.camera_label.setStyleSheet("border: 2px solid #cccccc; background-color: black;")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setText("Camera Not Started")
        camera_layout.addWidget(self.camera_label)
        
        # Camera control buttons
        camera_control_layout = QHBoxLayout()
        
        self.start_camera_btn = QPushButton("Start Camera")
        self.start_camera_btn.clicked.connect(self.start_camera)
        camera_control_layout.addWidget(self.start_camera_btn)
        
        self.stop_camera_btn = QPushButton("Stop Camera")
        self.stop_camera_btn.clicked.connect(self.stop_camera)
        self.stop_camera_btn.setEnabled(False)
        camera_control_layout.addWidget(self.stop_camera_btn)
        
        self.capture_btn = QPushButton("Capture & Classify")
        self.capture_btn.clicked.connect(self.capture_and_classify)
        self.capture_btn.setEnabled(False)
        camera_control_layout.addWidget(self.capture_btn)
        
        camera_layout.addLayout(camera_control_layout)
        layout.addWidget(camera_group)
        
        # Classification result display
        result_group = QGroupBox("Classification Result")
        result_layout = QVBoxLayout(result_group)
        
        self.result_label = QLabel("Waiting for classification...")
        self.result_label.setStyleSheet("font-size: 16px; padding: 10px; background-color: #f8f8f8; border-radius: 5px;")
        result_layout.addWidget(self.result_label)
        
        self.confidence_label = QLabel("Confidence: 0%")
        self.confidence_label.setStyleSheet("font-size: 14px; color: #666;")
        result_layout.addWidget(self.confidence_label)
        
        layout.addWidget(result_group)
        
        return panel
        
    def create_right_panel(self):
        """Create right panel"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Create tab widget
        tab_widget = QTabWidget()
        layout.addWidget(tab_widget)
        
        # System status tab
        status_tab = self.create_status_tab()
        tab_widget.addTab(status_tab, "System Status")
        
        # Serial communication tab
        serial_tab = self.create_serial_tab()
        tab_widget.addTab(serial_tab, "Serial Port")
        
        # Control panel tab
        control_tab = self.create_control_tab()
        tab_widget.addTab(control_tab, "Control Panel")
        
        # Log tab
        log_tab = self.create_log_tab()
        tab_widget.addTab(log_tab, "System Log")
        
        return panel
        
    def create_status_tab(self):
        """Create system status tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # System status indicators
        status_group = QGroupBox("System Status")
        status_layout = QGridLayout(status_group)
        
        # Camera status
        self.camera_status_label = QLabel("Camera: Disconnected")
        self.camera_status_label.setStyleSheet("color: red; font-weight: bold;")
        status_layout.addWidget(QLabel("Camera Status:"), 0, 0)
        status_layout.addWidget(self.camera_status_label, 0, 1)
        
        # Model status
        self.model_status_label = QLabel("AI Model: Not Loaded")
        self.model_status_label.setStyleSheet("color: red; font-weight: bold;")
        status_layout.addWidget(QLabel("AI Model Status:"), 1, 0)
        status_layout.addWidget(self.model_status_label, 1, 1)
        
        # Serial status
        self.serial_status_label = QLabel("Serial: Disconnected")
        self.serial_status_label.setStyleSheet("color: red; font-weight: bold;")
        status_layout.addWidget(QLabel("Serial Status:"), 2, 0)
        status_layout.addWidget(self.serial_status_label, 2, 1)
        
        # Hardware status
        self.hardware_status_label = QLabel("Hardware: Disconnected")
        self.hardware_status_label.setStyleSheet("color: red; font-weight: bold;")
        status_layout.addWidget(QLabel("Hardware Status:"), 3, 0)
        status_layout.addWidget(self.hardware_status_label, 3, 1)
        
        layout.addWidget(status_group)
        
        # Statistics
        stats_group = QGroupBox("Statistics")
        stats_layout = QGridLayout(stats_group)
        
        self.total_classifications = QLabel("0")
        stats_layout.addWidget(QLabel("Total Classifications:"), 0, 0)
        stats_layout.addWidget(self.total_classifications, 0, 1)
        
        self.successful_classifications = QLabel("0")
        stats_layout.addWidget(QLabel("Successful:"), 1, 0)
        stats_layout.addWidget(self.successful_classifications, 1, 1)
        
        self.accuracy_rate = QLabel("0%")
        stats_layout.addWidget(QLabel("Success Rate:"), 2, 0)
        stats_layout.addWidget(self.accuracy_rate, 2, 1)
        
        layout.addWidget(stats_group)
        
        return widget
        
    def create_serial_tab(self):
        """Create serial communication tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Serial connection settings
        connection_group = QGroupBox("Serial Connection")
        connection_layout = QGridLayout(connection_group)
        
        # Port selection
        self.port_combo = QComboBox()
        self.refresh_ports()
        connection_layout.addWidget(QLabel("Port:"), 0, 0)
        connection_layout.addWidget(self.port_combo, 0, 1)
        
        # Baud rate selection
        self.baudrate_combo = QComboBox()
        self.baudrate_combo.addItems(['9600', '19200', '38400', '57600', '115200'])
        self.baudrate_combo.setCurrentText('115200')
        connection_layout.addWidget(QLabel("Baud Rate:"), 1, 0)
        connection_layout.addWidget(self.baudrate_combo, 1, 1)
        
        # Connection buttons
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self.connect_serial)
        connection_layout.addWidget(self.connect_btn, 2, 0)
        
        self.disconnect_btn = QPushButton("Disconnect")
        self.disconnect_btn.clicked.connect(self.disconnect_serial)
        self.disconnect_btn.setEnabled(False)
        connection_layout.addWidget(self.disconnect_btn, 2, 1)
        
        layout.addWidget(connection_group)
        
        # Communication data
        data_group = QGroupBox("Communication Data")
        data_layout = QVBoxLayout(data_group)
        
        self.serial_data_text = QTextEdit()
        self.serial_data_text.setMaximumHeight(200)
        data_layout.addWidget(self.serial_data_text)
        
        layout.addWidget(data_group)
        
        return widget
        
    def create_control_tab(self):
        """Create control panel tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Servo control
        servo_group = QGroupBox("Servo Control")
        servo_layout = QGridLayout(servo_group)
        
        # General waste bin
        self.garbage_btn = QPushButton("General Waste")
        self.garbage_btn.clicked.connect(lambda: self.test_servo("Garbage"))
        servo_layout.addWidget(self.garbage_btn, 0, 0)
        
        # Organic waste bin
        self.organic_btn = QPushButton("Organic Waste")
        self.organic_btn.clicked.connect(lambda: self.test_servo("Organics"))
        servo_layout.addWidget(self.organic_btn, 0, 1)
        
        # Recyclables bin
        self.recyclable_btn = QPushButton("Recyclables")
        self.recyclable_btn.clicked.connect(lambda: self.test_servo("Recyclables"))
        servo_layout.addWidget(self.recyclable_btn, 1, 0)
        
        # Battery bin
        self.battery_btn = QPushButton("Battery")
        self.battery_btn.clicked.connect(lambda: self.test_servo("battery"))
        servo_layout.addWidget(self.battery_btn, 1, 1)
        
        # Test all servos
        self.test_all_btn = QPushButton("Test All Servos")
        self.test_all_btn.clicked.connect(self.test_all_servos)
        servo_layout.addWidget(self.test_all_btn, 2, 0, 1, 2)
        
        layout.addWidget(servo_group)
        
        # System control
        system_group = QGroupBox("System Control")
        system_layout = QVBoxLayout(system_group)
        
        self.get_status_btn = QPushButton("Get System Status")
        self.get_status_btn.clicked.connect(self.get_system_status)
        system_layout.addWidget(self.get_status_btn)
        
        self.ping_btn = QPushButton("Ping Hardware")
        self.ping_btn.clicked.connect(self.ping_hardware)
        system_layout.addWidget(self.ping_btn)
        
        layout.addWidget(system_group)
        
        return widget
        
    def create_log_tab(self):
        """Create log tab"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Log display
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text)
        
        # Log controls
        log_control_layout = QHBoxLayout()
        
        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.clicked.connect(self.clear_log)
        log_control_layout.addWidget(self.clear_log_btn)
        
        self.save_log_btn = QPushButton("Save Log")
        self.save_log_btn.clicked.connect(self.save_log)
        log_control_layout.addWidget(self.save_log_btn)
        
        layout.addLayout(log_control_layout)
        
        return widget
        
    def init_model(self):
        """Initialize AI model"""
        try:
            # Load pretrained model
            model_path = "final_model_garbage_efficientnet_b3_adamw_label_smoothing.pth"
            if os.path.exists(model_path):
                self.model = TrashClassifier()
                self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
                self.model.eval()
                self.model_status_label.setText("AI Model: Loaded")
                self.model_status_label.setStyleSheet("color: green; font-weight: bold;")
                self.log_message("AI model loaded successfully")
            else:
                self.log_message("Warning: Pretrained model file not found")
        except Exception as e:
            self.log_message(f"Model loading failed: {e}")
            
    def init_serial(self):
        """Initialize serial communication"""
        self.serial_thread = SerialThread()
        self.serial_thread.data_received.connect(self.handle_serial_data)
        self.serial_thread.connection_status.connect(self.update_serial_status)
        self.serial_thread.start()
        
    def refresh_ports(self):
        """Refresh available serial ports list"""
        self.port_combo.clear()
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.port_combo.addItems(ports)
        
    def connect_serial(self):
        """Connect serial port"""
        port = self.port_combo.currentText()
        baudrate = int(self.baudrate_combo.currentText())
        
        if self.serial_thread.connect_serial(port, baudrate):
            self.connect_btn.setEnabled(False)
            self.disconnect_btn.setEnabled(True)
            self.log_message(f"Serial connected: {port}")
        else:
            self.log_message(f"Serial connection failed: {port}")
            
    def disconnect_serial(self):
        """Disconnect serial port"""
        self.serial_thread.disconnect_serial()
        self.connect_btn.setEnabled(True)
        self.disconnect_btn.setEnabled(False)
        self.log_message("Serial disconnected")
        
    def update_serial_status(self, connected):
        """Update serial status display"""
        if connected:
            self.serial_status_label.setText("Serial: Connected")
            self.serial_status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.serial_status_label.setText("Serial: Disconnected")
            self.serial_status_label.setStyleSheet("color: red; font-weight: bold;")
            
    def handle_serial_data(self, data):
        """Handle serial data"""
        self.serial_data_text.append(f"[{datetime.now().strftime('%H:%M:%S')}] {json.dumps(data, ensure_ascii=False)}")
        
        # Handle different message types
        msg_type = data.get('type', '')
        if msg_type == 'pong':
            self.log_message("Hardware heartbeat response OK")
        elif msg_type == 'system_status':
            self.log_message(f"Hardware status: {data.get('status', 'unknown')}")
        elif msg_type == 'classification_result':
            self.log_message(f"Hardware processing complete: {data.get('bin_opened', False)}")
            
    def start_camera(self):
        """Start camera"""
        if not self.camera_thread:
            self.camera_thread = CameraThread()
            self.camera_thread.frame_ready.connect(self.update_camera_frame)
            self.camera_thread.start()
            
        self.start_camera_btn.setEnabled(False)
        self.stop_camera_btn.setEnabled(True)
        self.capture_btn.setEnabled(True)
        self.camera_status_label.setText("Camera: Running")
        self.camera_status_label.setStyleSheet("color: green; font-weight: bold;")
        self.log_message("Camera started")
        
    def stop_camera(self):
        """Stop camera"""
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.wait()
            self.camera_thread = None
            
        self.start_camera_btn.setEnabled(True)
        self.stop_camera_btn.setEnabled(False)
        self.capture_btn.setEnabled(False)
        self.camera_status_label.setText("Camera: Stopped")
        self.camera_status_label.setStyleSheet("color: red; font-weight: bold;")
        self.camera_label.setText("Camera Not Started")
        self.log_message("Camera stopped")
        
    def update_camera_frame(self, frame):
        """Update camera frame"""
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale image to fit label
        scaled_pixmap = pixmap.scaled(self.camera_label.size(), Qt.KeepAspectRatio)
        self.camera_label.setPixmap(scaled_pixmap)
        
    def capture_and_classify(self):
        """Capture and classify image"""
        if not self.camera_thread or not self.model:
            self.log_message("Camera or model not ready")
            return
            
        # Get current frame
        if hasattr(self.camera_thread, 'cap') and self.camera_thread.cap:
            ret, frame = self.camera_thread.cap.read()
            if ret:
                self.classify_image(frame)
            else:
                self.log_message("Cannot get camera image")
        else:
            self.log_message("Camera not ready")
            
    def classify_image(self, image):
        """Classify image"""
        try:
            # Image preprocessing
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            
            # Data transformation
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            input_tensor = transform(pil_image).unsqueeze(0)
            
            # Model inference
            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
            # Get results
            class_idx = predicted.item()
            confidence_value = confidence.item() * 100
            class_name = self.class_names[class_idx]
            class_name_display = self.class_names_display[class_idx]
            
            # Update display
            self.result_label.setText(f"Result: {class_name_display}")
            self.confidence_label.setText(f"Confidence: {confidence_value:.1f}%")
            
            # Send result to hardware
            result_data = {
                'type': 'classification_result',
                'result': {
                    'class': class_name,
                    'confidence': confidence_value,
                    'timestamp': time.time()
                }
            }
            self.serial_thread.send_command(result_data)
            
            # Update statistics
            self.update_statistics(True)
            
            self.log_message(f"Classification complete: {class_name_display} (Confidence: {confidence_value:.1f}%)")
            
        except Exception as e:
            self.log_message(f"Image classification failed: {e}")
            self.result_label.setText("Classification Failed")
            self.confidence_label.setText("Confidence: 0%")
            self.update_statistics(False)
            
    def test_servo(self, bin_type):
        """Test single servo"""
        command = {
            'type': 'test_servo',
            'bin_type': bin_type
        }
        if self.serial_thread.send_command(command):
            self.log_message(f"Sent servo test command: {bin_type}")
        else:
            self.log_message("Servo test command failed")
            
    def test_all_servos(self):
        """Test all servos"""
        command = {
            'type': 'test_servos'
        }
        if self.serial_thread.send_command(command):
            self.log_message("Sent test all servos command")
        else:
            self.log_message("Test all servos command failed")
            
    def get_system_status(self):
        """Get system status"""
        command = {
            'type': 'get_status'
        }
        if self.serial_thread.send_command(command):
            self.log_message("Sent get status command")
        else:
            self.log_message("Get status command failed")
            
    def ping_hardware(self):
        """Ping hardware"""
        command = {
            'type': 'ping'
        }
        if self.serial_thread.send_command(command):
            self.log_message("Sent ping")
        else:
            self.log_message("Ping failed")
            
    def update_statistics(self, success):
        """Update statistics"""
        total = int(self.total_classifications.text()) + 1
        self.total_classifications.setText(str(total))
        
        if success:
            successful = int(self.successful_classifications.text()) + 1
            self.successful_classifications.setText(str(successful))
            
        # Calculate accuracy rate
        if total > 0:
            accuracy = (int(self.successful_classifications.text()) / total) * 100
            self.accuracy_rate.setText(f"{accuracy:.1f}%")
            
    def log_message(self, message):
        """Log message"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] {message}"
        self.log_text.append(log_entry)
        
    def clear_log(self):
        """Clear log"""
        self.log_text.clear()
        
    def save_log(self):
        """Save log"""
        filename, _ = QFileDialog.getSaveFileName(self, "Save Log", "", "Text Files (*.txt)")
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.log_text.toPlainText())
                self.log_message(f"Log saved to: {filename}")
            except Exception as e:
                self.log_message(f"Failed to save log: {e}")
                
    def closeEvent(self, event):
        """Window close event"""
        if self.camera_thread:
            self.camera_thread.stop()
        if self.serial_thread:
            self.serial_thread.stop()
        event.accept()


def main():
    """Main function"""
    app = QApplication(sys.argv)
    
    # Set application info
    app.setApplicationName("Intelligent Waste Classification System")
    app.setApplicationVersion("1.0")
    
    # Create main window
    window = TrashClassificationGUI()
    window.show()
    
    # Run application
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

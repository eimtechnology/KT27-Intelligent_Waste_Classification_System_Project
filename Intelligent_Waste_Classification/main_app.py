"""
Smart Trash Classification System
AI-Powered Waste Sorting Application with Hardware Integration
Version 1.0.0
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import serial
import serial.tools.list_ports
import time
import threading
from datetime import datetime
from pathlib import Path
import random
import glob
import queue
import json

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib
matplotlib.use('TkAgg')

MODEL_ENV_VAR = 'TRASH_MODEL_PATH'

# Model is loaded directly from training scripts, no custom wrapper needed

def create_model_from_backbone(backbone, num_classes):
    """Create model based on backbone architecture - matching training script"""
    backbone = (backbone or 'efficientnet_b0').lower()
    
    if backbone in ('resnet18', 'resnet34', 'resnet50', 'resnet101'):
        if backbone == 'resnet18':
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif backbone == 'resnet34':
            model = models.resnet34(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif backbone == 'resnet50':
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif backbone == 'resnet101':
            model = models.resnet101(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone in ('efficientnet_b0', 'effb0', 'b0'):
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif backbone in ('efficientnet_b3', 'effb3', 'b3'):
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif backbone in ('mobilenet_v2', 'mbv2', 'mobilenetv2'):
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif backbone == 'xception':
        # For Xception, we would need to import the custom Xception class
        raise NotImplementedError("Xception model needs special handling - please use other backbones")
    else:
        # Default to efficientnet_b0
        print(f"Unknown backbone '{backbone}', defaulting to efficientnet_b0")
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        
    return model

class SmartTrashClassifier:
    """Main Application Class for Smart Trash Classification System"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Trash Classification System v1.0")
        
        # 4K screen optimization settings
        self.root.geometry("2100x1350")  # Expanded default window size
        self.root.configure(bg='#f4f6fb')
        
        # Configure DPI scaling for high-resolution displays
        try:
            self.root.tk.call('tk', 'scaling', 1.5)  # 1.5x scaling
        except:
            pass
            
        # High-DPI friendly font presets
        self.default_font = ('Arial', 12)
        self.button_font = ('Arial', 11)
        self.label_font = ('Arial', 10)
        self.theme_colors = {
            "background": "#f4f6fb",
            "card": "#ffffff",
            "border": "#e2e8f0",
            "text": "#1f2933",
            "muted_text": "#4b5563",
            "accent": "#2563eb",
            "accent_dark": "#1d4ed8",
            "success": "#16a34a",
            "warning": "#ea580c",
            "danger": "#dc2626"
        }
        self.setup_theme()
        # manage after callbacks
        self._after_id = None
        self._shutting_down = False
        
        # Application configuration
        self.APP_NAME = "Smart Trash Classifier"
        self.VERSION = "1.0.0"
        
        # Classification categories - matching dataset folder names
        self.class_names = ['battery', 'Garbage', 'Organics', 'Recyclables']
        self.class_colors = ['#FFA07A', '#FF6B6B', '#4ECDC4', '#45B7D1']
        self.hardware_commands = {'battery': '4', 'Garbage': '1', 'Organics': '2', 'Recyclables': '3'}
        
        
        # System configuration
        self.device = self.get_device()
        self.model = None
        self.serial_conn = None
        self.preferred_hw_port = os.environ.get("TRASH_HW_PORT") or "COM5"
        self.serial_lock = threading.Lock()
        self.serial_thread = None
        self.serial_stop_event = threading.Event()
        self.connected_port = None
        self.model_path = None
        self.model_backbone = 'efficientnet_b0'
        self.model_input_size = 224
        
        # Dataset path for random testing
        # Use absolute path to ensure it works regardless of working directory
        # Try multiple possible locations for the dataset
        self.dataset_path = None
        possible_dataset_paths = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "garbage_dataset"),
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "garbage_dataset"),
            "garbage_dataset",
            os.path.abspath("garbage_dataset")
        ]
        
        for path in possible_dataset_paths:
            if os.path.exists(path) and os.path.isdir(path):
                # Check if it looks like a dataset (has subdirs)
                try:
                    if any(os.path.isdir(os.path.join(path, d)) for d in os.listdir(path)):
                        self.dataset_path = path
                        break
                except Exception:
                    continue
        
        if not self.dataset_path:
            # Default fallback
            self.dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "garbage_dataset")
        
        # Camera and prediction variables
        self.cap = None
        self.camera_active = False
        self.camera_thread = None
        self.queue = queue.Queue()
        self.selected_camera_index = 0  # Default camera index
        
        # Photo mode variables
        self.photo_mode = False
        self.photo_cap = None
        self.photo_thread = None
        self.captured_frame = None
        
        # Prediction stability settings
        self.prediction_history = []
        self.stable_prediction = None
        self.stable_start_time = None
        self.stability_threshold = 1.5  # seconds
        self.confidence_threshold = 0.60  # 60% confidence required
        
        # Image preprocessing pipeline (will be updated after model load if checkpoint provides input_size)
        self.transform = transforms.Compose([
            transforms.Resize((self.model_input_size, self.model_input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Current state
        self.current_image = None
        self.current_prediction = None
        
        # Initialize application
        self.setup_ui()
        self.load_model()
        self.connect_hardware()
        self.start_queue_processing()
        self.load_placeholder_image()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        # Application startup message
        self.log("Smart Trash Classification System started successfully")
        self.log(f"Version: {self.VERSION}")
        self.log(f"Device: {self.device}")
        
    def get_device(self):
        """Detect and return the best available computing device"""
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch, 'backends') and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    def setup_theme(self):
        """Configure ttk styles and palettes for the dashboard"""
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass
        
        background = self.theme_colors["background"]
        card = self.theme_colors["card"]
        accent = self.theme_colors["accent"]
        accent_dark = self.theme_colors["accent_dark"]
        
        style.configure('TFrame', background=background)
        style.configure('Card.TFrame', background=card, relief='flat')
        style.configure('Header.TFrame', background=background)
        style.configure('Status.TFrame', background=background)
        
        style.configure('TLabel', background=card, foreground=self.theme_colors["text"], font=self.label_font)
        style.configure('Header.TLabel', background=background, foreground=self.theme_colors["text"], font=('Segoe UI', 22, 'bold'))
        style.configure('Subheader.TLabel', background=background, foreground=self.theme_colors["muted_text"], font=('Segoe UI', 12))
        style.configure('Status.TLabel', background=background, foreground=self.theme_colors["muted_text"], font=self.label_font)
        style.configure('CardSection.TLabel', background=card, foreground=self.theme_colors["muted_text"], font=self.label_font)
        
        style.configure('TLabelframe', background=card, borderwidth=1, relief='solid')
        style.configure('TLabelframe.Label', background=card, foreground=self.theme_colors["text"], font=self.default_font)
        style.configure('Card.TLabelframe', background=card, borderwidth=1, relief='solid')
        style.configure('Card.TLabelframe.Label', background=card, foreground=self.theme_colors["text"], font=self.default_font)
        
        style.configure('TNotebook', background=background, borderwidth=0)
        style.configure('Dashboard.TNotebook', background=background, borderwidth=0)
        style.configure('Dashboard.TNotebook.Tab', background=background, padding=(20, 10), font=('Arial', 12))
        style.map('Dashboard.TNotebook.Tab',
                  background=[('selected', card), ('!selected', background)],
                  foreground=[('selected', self.theme_colors["text"]), ('!selected', self.theme_colors["muted_text"])])
        
        style.configure('TButton', font=self.button_font, padding=(12, 8))
        style.configure('Accent.TButton', font=self.button_font, padding=(12, 8),
                        foreground='#ffffff', background=accent, bordercolor=accent_dark,
                        focusthickness=3, focuscolor=accent_dark)
        style.map('Accent.TButton',
                  background=[('pressed', accent_dark), ('active', accent_dark)],
                  foreground=[('disabled', '#9ca3af')])
        style.configure('Secondary.TButton', font=self.button_font, padding=(12, 8),
                        background=card, foreground=self.theme_colors["text"], borderwidth=1)
        style.configure('TCheckbutton', background=card, foreground=self.theme_colors["text"], font=self.label_font)
    def setup_ui(self):
        """Setup the main user interface"""
        # Configure root window
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        
        header = ttk.Frame(self.root, padding="20 15", style='Header.TFrame')
        header.grid(row=0, column=0, sticky=(tk.W, tk.E))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text=self.APP_NAME, style='Header.TLabel').grid(row=0, column=0, sticky=tk.W)
        ttk.Label(header, text="AI-powered waste sorting dashboard", style='Subheader.TLabel').grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="15 5 20 20")
        main_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        # Left control panel
        self.setup_control_panel(main_frame)
        
        # Right display area
        self.setup_display_area(main_frame)
        
        # Status bar
        self.setup_status_bar()
    
    def setup_control_panel(self, parent):
        """Setup the left control panel"""
        control_frame = ttk.LabelFrame(parent, text="Control Panel", padding="15", style='Card.TLabelframe')
        control_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 15))
        
        # Image input section
        input_frame = ttk.LabelFrame(control_frame, text="Image Input", padding="10", style='Card.TLabelframe')
        input_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(input_frame, text="Select Image File", 
                  command=self.load_image, style='Secondary.TButton').pack(fill=tk.X, pady=2)
        
        # Camera selection
        camera_select_frame = ttk.Frame(input_frame, style='Card.TFrame')
        camera_select_frame.pack(fill=tk.X, pady=2)
        ttk.Label(camera_select_frame, text="Camera:", style='CardSection.TLabel').pack(side=tk.LEFT, padx=(0, 5))
        self.camera_var = tk.StringVar(value="0")
        self.camera_combo = ttk.Combobox(camera_select_frame, textvariable=self.camera_var, 
                                         width=8, state="readonly")
        self.camera_combo.pack(side=tk.LEFT)
        self.camera_combo.bind("<<ComboboxSelected>>", self.on_camera_selected)
        self.refresh_camera_list()
        
        self.camera_btn = ttk.Button(input_frame, text="Start Live Camera", 
                                   command=self.toggle_camera, style='Accent.TButton')
        self.camera_btn.pack(fill=tk.X, pady=2)
        
        self.photo_btn = ttk.Button(input_frame, text="Photo Mode", 
                                  command=self.toggle_photo_mode, style='Secondary.TButton')
        self.photo_btn.pack(fill=tk.X, pady=2)
        
        # Photo capture button (initially hidden)
        self.capture_btn = ttk.Button(input_frame, text="Capture Photo", 
                                    command=self.capture_photo, state=tk.DISABLED, style='Secondary.TButton')
        self.capture_btn.pack(fill=tk.X, pady=2)
        
        # Analysis section
        analysis_frame = ttk.LabelFrame(control_frame, text="AI Analysis", padding="10", style='Card.TLabelframe')
        analysis_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.analyze_btn = ttk.Button(analysis_frame, text="Analyze Image", 
                                    command=self.analyze_image, state=tk.DISABLED, style='Accent.TButton')
        self.analyze_btn.pack(fill=tk.X, pady=2)
        
        self.send_btn = ttk.Button(analysis_frame, text="Send to Sorter", 
                                 command=self.send_to_hardware, state=tk.DISABLED, style='Accent.TButton')
        self.send_btn.pack(fill=tk.X, pady=2)
        
        # Random test button
        ttk.Button(analysis_frame, text="Random Test", 
                  command=self.start_random_test, style='Secondary.TButton').pack(fill=tk.X, pady=2)
        
        # Auto-processing option
        self.auto_send_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(analysis_frame, text="Auto-Sort Mode", 
                       variable=self.auto_send_var).pack(fill=tk.X, pady=2)

        # Model controls
        model_frame = ttk.LabelFrame(control_frame, text="Model", padding="10", style='Card.TLabelframe')
        model_frame.pack(fill=tk.X, pady=(0, 10))
        self.model_label = ttk.Label(model_frame, text="Model: (not loaded)")
        self.model_label.pack(anchor=tk.W, pady=(0, 6))
        ttk.Button(model_frame, text="Select Model (.pth)", command=self.select_model_file,
                   style='Secondary.TButton').pack(fill=tk.X)
        ttk.Button(model_frame, text="Reload Model", command=self.reload_model,
                   style='Secondary.TButton').pack(fill=tk.X, pady=(6, 0))
        ttk.Button(model_frame, text="Compare Models", command=self.compare_models,
                   style='Secondary.TButton').pack(fill=tk.X, pady=(6, 0))

        # Manual sorting section
        manual_frame = ttk.LabelFrame(control_frame, text="Manual Sorting", padding="10", style='Card.TLabelframe')
        manual_frame.pack(fill=tk.X, pady=(0, 10))
        
        for i, name in enumerate(self.class_names):
            command = self.hardware_commands[name]
            
            ttk.Button(manual_frame, 
                      text=name,
                      command=lambda cmd=command, n=name: self.manual_sort(cmd, n),
                      style='Secondary.TButton').pack(fill=tk.X, pady=1)
        
        # System status section
        status_frame = ttk.LabelFrame(control_frame, text="System Status", padding="10", style='Card.TLabelframe')
        status_frame.pack(fill=tk.X)
        
        self.hardware_status = ttk.Label(status_frame, text="Hardware Disconnected", 
                                       foreground=self.theme_colors["danger"])
        self.hardware_status.pack(anchor=tk.W)
        
        ttk.Button(status_frame, text="Reconnect Hardware", 
                  command=self.connect_hardware, style='Secondary.TButton').pack(fill=tk.X, pady=(5, 0))
    
    def setup_display_area(self, parent):
        """Setup the right display area"""
        display_frame = ttk.Frame(parent)
        display_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        # Notebook for different views
        self.notebook = ttk.Notebook(display_frame, style='Dashboard.TNotebook')
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Image preview tab
        self.image_frame = ttk.Frame(self.notebook, style='Card.TFrame', padding="10")
        self.notebook.add(self.image_frame, text="Image Preview")
        
        self.image_label = ttk.Label(self.image_frame, text="No image loaded", 
                                   anchor="center", font=('Arial', 16))
        self.image_label.pack(expand=True, fill=tk.BOTH)
        
        # Analysis results tab
        self.result_frame = ttk.Frame(self.notebook, style='Card.TFrame', padding="10")
        self.notebook.add(self.result_frame, text="Analysis Results")
        self.setup_result_chart()
        
        # Activity log tab
        self.log_frame = ttk.Frame(self.notebook, style='Card.TFrame', padding="10")
        self.notebook.add(self.log_frame, text="Activity Log")
        self.setup_activity_log()
    
    def setup_result_chart(self):
        """Setup the analysis results chart"""
        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(18, 8))  # Larger charts for readability
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.result_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize empty charts
        self.ax1.text(0.5, 0.5, 'Ready for analysis...', ha='center', va='center', 
                     transform=self.ax1.transAxes, fontsize=18)
        self.ax1.set_title('Classification Result', fontsize=20, fontweight='bold')
        self.ax1.axis('off')
        
        self.ax2.text(0.5, 0.5, 'Confidence levels will appear here', ha='center', va='center', 
                     transform=self.ax2.transAxes, fontsize=16)
        self.ax2.set_title('Confidence Distribution', fontsize=20, fontweight='bold')
        self.ax2.axis('off')
    
    def setup_activity_log(self):
        """Setup the activity log"""
        log_container = ttk.Frame(self.log_frame, style='Card.TFrame')
        log_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.log_text = tk.Text(
            log_container,
            height=20,
            wrap=tk.WORD,
            font=('Consolas', 14),
            bg=self.theme_colors["card"],
            fg=self.theme_colors["text"],
            insertbackground=self.theme_colors["text"],
            highlightthickness=0,
            bd=0
        )
        log_scrollbar = ttk.Scrollbar(log_container, orient="vertical", 
                                     command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    def setup_status_bar(self):
        """Setup the bottom status bar"""
        self.status_bar = ttk.Frame(self.root, padding="10 5", style='Status.TFrame')
        self.status_bar.grid(row=2, column=0, sticky=(tk.W, tk.E), padx=20, pady=(0, 10))
        
        self.status_text = ttk.Label(
            self.status_bar,
            text=f"{self.APP_NAME} v{self.VERSION} - Ready",
            style='Status.TLabel'
        )
        self.status_text.pack(side=tk.LEFT)
    
    def load_model(self, model_path: str | None = None):
        """Load the AI classification model"""
        try:
            # Resolve model path order: explicit arg > env var > existing > search > ask user
            if model_path and os.path.exists(model_path):
                self.model_path = model_path
            elif os.environ.get(MODEL_ENV_VAR) and os.path.exists(os.environ[MODEL_ENV_VAR]):
                self.model_path = os.environ[MODEL_ENV_VAR]
            elif self.model_path and os.path.exists(self.model_path):
                pass
            else:
                # Default model candidates (Prioritize best accuracy models)
                candidates = [
                    'best_model_garbage_efficientnet_b3.pth',
                    'best_model_garbage_efficientnet_b3_adamw_label_smoothing.pth',
                    'final_model_garbage_efficientnet_b3.pth',
                    'best_model_garbage_xception.pth',
                    'best_model_mobilenet_v2.pth',
                ]
                
                # Search for models in root or models/ directory
                search_dirs = [
                    os.path.dirname(os.path.abspath(__file__)),
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'),
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), # Check parent directory
                    os.path.abspath('.'),
                    os.path.join(os.path.abspath('.'), 'models')
                ]
                
                for d in search_dirs:
                    if not os.path.exists(d): continue
                    for name in candidates:
                        p = os.path.join(d, name)
                        if os.path.exists(p):
                            self.model_path = p
                            break
                    if self.model_path:
                        break
                
                # If still not found, try any .pth
                if not self.model_path:
                    pths = []
                    for d in search_dirs:
                        if not os.path.exists(d): continue
                        try:
                            for fname in os.listdir(d):
                                if fname.lower().endswith('.pth'):
                                    pths.append(os.path.join(d, fname))
                        except Exception:
                            pass
                    if pths:
                        # Sort by modification time (newest first)
                        pths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                        self.model_path = pths[0]

            if not self.model_path:
                # If no model found, log warning and disable AI but don't crash or popup
                self.log("WARNING: AI Model not found.")
                self.log("Please train a model (e.g., efficientnet_b3) and place the .pth file in the 'models' folder.")
                self.log("AI features will be disabled until a model is loaded.")
                self.status_text.config(text=f"{self.APP_NAME} - No Model Loaded")
                self.model_label.config(text="Model: None (Please train/load model)")
                return
            
            # Load checkpoint on CPU first with PyTorch 2.6 compatibility
            def _load_ckpt_compat(path):
                import numpy as _np
                # Try with weights_only=True and added safe globals
                try:
                    from torch import serialization as _ts
                    if hasattr(_ts, 'add_safe_globals'):
                        try:
                            _ts.add_safe_globals([_np.core.multiarray.scalar])
                        except Exception:
                            pass
                    return torch.load(path, map_location='cpu', weights_only=True)
                except TypeError:
                    # Older PyTorch without weights_only argument
                    return torch.load(path, map_location='cpu')
                except Exception as e_primary:
                    # Fallback: if file is trusted, allow full unpickling
                    try:
                        return torch.load(path, map_location='cpu', weights_only=False)
                    except Exception:
                        raise e_primary

            ckpt = _load_ckpt_compat(self.model_path)
            meta = {}
            state_dict = None
            # Extract meta/state
            if isinstance(ckpt, dict):
                # Meta may be at top-level or under 'meta'
                possible_meta_keys = ('meta', 'hyperparameters', 'config')
                for k in possible_meta_keys:
                    if k in ckpt and isinstance(ckpt[k], dict):
                        meta.update(ckpt[k])
                # Some keys directly at top
                for k in ('arch', 'backbone', 'num_classes', 'input_size', 'classes', 'class_names', 'class_to_idx', 'idx_to_class'):
                    if k in ckpt:
                        meta[k] = ckpt[k]
                # Determine state dict
                if 'model_state_dict' in ckpt and isinstance(ckpt['model_state_dict'], dict):
                    state_dict = ckpt['model_state_dict']
                elif 'state_dict' in ckpt and isinstance(ckpt['state_dict'], dict):
                    state_dict = ckpt['state_dict']
                else:
                    # maybe raw state dict
                    # ensure it's a dict of tensors
                    if any(isinstance(v, torch.Tensor) for v in ckpt.values()):
                        state_dict = ckpt
            elif isinstance(ckpt, nn.Module):
                # Rare case: whole module saved
                self.model = ckpt
                self.model.to(self.device).eval()
                self.status_text.config(text=f"{self.APP_NAME} - AI Model Ready")
                self.log(f"AI model loaded (full module): {self.model_path}")
                self._post_model_loaded_ui()
                return
            else:
                raise RuntimeError("Unsupported checkpoint type")
            
            # Resolve num_classes and classes
            ckpt_class_names = None
            if 'classes' in meta and isinstance(meta['classes'], (list, tuple)):
                ckpt_class_names = list(meta['classes'])
            elif 'class_names' in meta and isinstance(meta['class_names'], (list, tuple)):
                ckpt_class_names = list(meta['class_names'])
            elif 'idx_to_class' in meta and isinstance(meta['idx_to_class'], (dict, list, tuple)):
                if isinstance(meta['idx_to_class'], dict):
                    ckpt_class_names = [meta['idx_to_class'][i] for i in sorted(meta['idx_to_class'].keys())]
                else:
                    ckpt_class_names = list(meta['idx_to_class'])
            num_classes = meta.get('num_classes') or (len(ckpt_class_names) if ckpt_class_names else len(self.class_names))
            
            # Resolve backbone from meta or filename
            backbone = (meta.get('arch') or meta.get('backbone') or '').lower()
            if not backbone or backbone == 'unknown':
                fname = os.path.basename(self.model_path).lower()
                if 'efficientnet_b3' in fname or 'effb3' in fname or 'b3' in fname:
                    backbone = 'efficientnet_b3'
                elif 'mobilenet' in fname or 'mbv2' in fname:
                    backbone = 'mobilenet_v2'
                else:
                    backbone = 'efficientnet_b0'
            self.model_backbone = backbone
            
            # Build model based on backbone - matching training scripts
            self.model = create_model_from_backbone(backbone, num_classes)
            
            # Load weights
            loaded = False
            if state_dict:
                try:
                    self.model.load_state_dict(state_dict, strict=False)
                    loaded = True
                except Exception as e:
                    # Sometimes keys have prefixes (e.g., 'model.'); strip common prefixes
                    new_sd = {}
                    for k, v in state_dict.items():
                        nk = k
                        for prefix in ('model.', 'module.'):
                            if nk.startswith(prefix):
                                nk = nk[len(prefix):]
                        new_sd[nk] = v
                    self.model.load_state_dict(new_sd, strict=False)
                    loaded = True
            if not loaded:
                raise RuntimeError("No valid state_dict in checkpoint")
            
            # Update class names if provided by checkpoint
            if ckpt_class_names and len(ckpt_class_names) == num_classes:
                self.class_names = ckpt_class_names
                self.log(f"Model class names: {self.class_names}")
                # Warn if mapping differs from expected dataset names
                expected = {'battery', 'Garbage', 'Organics', 'Recyclables'}
                if set(self.class_names) != expected:
                    self.log("WARNING: Model class names differ from expected dataset names. Please verify class mapping.")
            
            # Verify output dimension vs class_names; fix if mismatch
            try:
                if hasattr(self.model, 'model'):
                    # EfficientNet/MobileNet common heads
                    if hasattr(self.model.model, 'classifier') and isinstance(self.model.model.classifier, nn.Sequential):
                        last = self.model.model.classifier[-1]
                        out_ch = getattr(last, 'out_features', None)
                    else:
                        out_ch = None
                else:
                    out_ch = None
            except Exception:
                out_ch = None
            if isinstance(out_ch, int) and out_ch > 0 and out_ch != len(self.class_names):
                self.log(f"WARNING: class_names ({len(self.class_names)}) != model outputs ({out_ch}). Using generic names.")
                self.class_names = [f"Class {i}" for i in range(out_ch)]
                # If not 4 classes, disable hardware send to avoid wrong mapping
                if out_ch != 4:
                    try:
                        self.send_btn.config(state=tk.DISABLED)
                    except Exception:
                        pass
                    self.log("Hardware send disabled: model classes != 4. You can still analyze images.")

            # Update transforms according to input size if provided
            input_size = meta.get('input_size')
            if isinstance(input_size, int):
                self.model_input_size = input_size
            elif isinstance(input_size, (list, tuple)) and len(input_size) >= 2:
                # assume square by first element
                self.model_input_size = int(input_size[0])
            else:
                # heuristic: b3 commonly 300
                if backbone == 'efficientnet_b3':
                    self.model_input_size = 300
                elif backbone == 'mobilenet_v2':
                    self.model_input_size = 224
                else:
                    self.model_input_size = 224
            self.transform = transforms.Compose([
                transforms.Resize((self.model_input_size, self.model_input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            self.model.eval()
            self.model = self.model.to(self.device)
            self.status_text.config(text=f"{self.APP_NAME} - AI Model Ready")
            try:
                self.model_label.config(text=f"Model: {os.path.basename(self.model_path)}")
            except Exception:
                pass
            
        except Exception as e:
            self.log(f"ERROR: Failed to load AI model - {e}")
            messagebox.showerror("Model Error", f"Failed to load AI model:\n{e}")

    def select_model_file(self):
        """Open file dialog to select model and load it"""
        from tkinter import filedialog
        sel = filedialog.askopenfilename(title='Select model (.pth)', filetypes=[('PyTorch Model', '*.pth')])
        if sel:
            self.load_model(sel)

    def reload_model(self):
        """Reload current model file"""
        if not self.model_path or not os.path.exists(self.model_path):
            self.log("No model path set. Please select a model file.")
            self.select_model_file()
            return
        self.load_model(self.model_path)

    def compare_models(self):
        """Scan available .pth files and report those with highest stored accuracy"""
        try:
            candidates = []
            search_dirs = [os.getcwd(), os.path.join(os.getcwd(), 'models')]
            seen = set()
            for d in search_dirs:
                try:
                    for fname in os.listdir(d):
                        if fname.lower().endswith('.pth'):
                            path = os.path.join(d, fname)
                            if path not in seen:
                                seen.add(path)
                                candidates.append(path)
                except Exception:
                    pass
            if not candidates:
                messagebox.showinfo("Compare Models", "No .pth files found in project root or models/ directory.")
                return
            results = []
            for p in candidates:
                try:
                    ckpt = torch.load(p, map_location='cpu')
                    acc = None
                    if isinstance(ckpt, dict):
                        for k in ('test_accuracy', 'val_accuracy', 'accuracy'):
                            if k in ckpt and isinstance(ckpt[k], (int, float)):
                                acc = float(ckpt[k])
                                break
                    results.append((p, acc))
                except Exception:
                    results.append((p, None))
            # Sort: valid acc desc first, then None at end
            results.sort(key=lambda x: (-1 if x[1] is None else 0, -(x[1] or 0.0), os.path.basename(x[0]).lower()))
            # Build report
            lines = []
            top = None
            for p, acc in results:
                if acc is not None and top is None:
                    top = (p, acc)
                lines.append(f"{os.path.basename(p)}  |  accuracy: {acc if acc is not None else 'N/A'}")
            report = "\n".join(lines[:20])  # limit lines
            if top:
                self.log(f"Top model by stored accuracy: {os.path.basename(top[0])} ({top[1]})")
            else:
                self.log("No stored accuracy found in checkpoints; please load and evaluate manually.")
            messagebox.showinfo("Compare Models", report)
        except Exception as e:
            messagebox.showerror("Compare Models", f"Comparison failed:\n{e}")
    
    def connect_hardware(self):
        """Connect to hardware sorting system"""
        try:
            self.disconnect_hardware()
            
            # Find hardware port
            port = self.find_hardware_port()
            if not port:
                raise Exception("Hardware not found")
            
            self.serial_conn = serial.Serial(port, 115200, timeout=1, write_timeout=1, rtscts=False, dsrdtr=False)
            try:
                # Reduce chance of board resets on open
                self.serial_conn.setDTR(False)
                self.serial_conn.setRTS(False)
            except Exception:
                pass
            time.sleep(2)  # Wait for connection
            
            self.serial_stop_event.clear()
            self.serial_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
            self.serial_thread.start()
            self.connected_port = port
            
            self.hardware_status.config(text="Hardware Connected", foreground=self.theme_colors["success"])
            self.log(f"Hardware connected: {port}")
            self.log("Serial reader thread started")
            try:
                self._write_serial("ping\n")
                self.log("Handshake: sent 'ping'")
            except Exception as send_err:
                self.log(f"Handshake send failed: {send_err}")
            
        except Exception as e:
            self.hardware_status.config(text="Hardware Disconnected", foreground=self.theme_colors["danger"])
            self.log(f"Hardware connection failed: {e}")
            self.disconnect_hardware()
    
    def disconnect_hardware(self):
        """Stop reader thread and close serial port"""
        self.serial_stop_event.set()
        if self.serial_thread and self.serial_thread.is_alive():
            self.serial_thread.join(timeout=1.0)
        self.serial_thread = None
        
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except Exception:
                pass
        self.serial_conn = None
        self.connected_port = None
        self.serial_stop_event.clear()
        self.hardware_status.config(text="Hardware Disconnected", foreground=self.theme_colors["danger"])
    
    def find_hardware_port(self):
        """Find the hardware communication port"""
        try:
            ports = list(serial.tools.list_ports.comports())
        except Exception:
            ports = []
        self.log_available_ports(ports)

        candidates = []
        if ports:
            devices = {p.device.lower(): p.device for p in ports}
            env_port = os.environ.get("TRASH_HW_PORT")
            if env_port and env_port.lower() in devices:
                return devices[env_port.lower()]
            if self.preferred_hw_port and self.preferred_hw_port.lower() in devices:
                return devices[self.preferred_hw_port.lower()]
            for p in ports:
                dev = (p.device or "").lower()
                desc = (p.description or "").lower()
                if any(key in dev or key in desc for key in ("usbmodem", "usbserial", "arduino", "pico", "com")):
                    candidates.append(p.device)
        return candidates[0] if candidates else (ports[0].device if ports else None)

    def log_available_ports(self, ports):
        if not ports:
            self.log("No serial ports detected")
            return
        self.log("Available serial ports:")
        for p in ports:
            self.log(f"  - {p.device} - {p.description}")

    def _serial_reader_loop(self):
        conn = self.serial_conn
        if not conn:
            return
        self.log("Serial reader loop running...")
        while conn.is_open and not self.serial_stop_event.is_set():
            try:
                line = conn.readline().decode(errors="ignore").strip()
                if not line:
                    time.sleep(0.05)
                    continue
                try:
                    data = json.loads(line)
                    msg_type = data.get('type', '')
                    if msg_type == 'classification_result':
                        cls = data.get('class_name', data.get('command', ''))
                        opened = data.get('bin_opened', False)
                        self.log(f"HW: result -> {cls}, opened={opened}")
                    elif msg_type == 'system_status':
                        self.log(f"HW: status -> {data}")
                    elif msg_type == 'pong':
                        self.log("HW: pong")
                    else:
                        self.log(f"HW(JSON): {data}")
                except Exception:
                    self.log(f"HW: {line}")
            except Exception as e:
                if not self.serial_stop_event.is_set():
                    self.log(f"HW read error: {e}")
                time.sleep(0.2)
        self.log("Serial reader loop stopped")
    
    def load_image(self):
        """Load an image file for analysis"""
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("JPEG", "*.jpg *.jpeg"),
                ("PNG", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.current_image = Image.open(file_path).convert('RGB')
                self.display_image(self.current_image)
                self.analyze_btn.config(state=tk.NORMAL)
                self.log(f"Image loaded: {os.path.basename(file_path)}")
            except Exception as e:
                self.log(f"ERROR: Failed to load image - {e}")
                messagebox.showerror("Image Error", f"Failed to load image:\n{e}")
    
    def display_image(self, image):
        """Display image in the preview area"""
        # Resize for display while maintaining aspect ratio
        display_size = (1050, 750)  # Larger preview canvas
        
        # Calculate scaling
        img_width, img_height = image.size
        scale = min(display_size[0] / img_width, display_size[1] / img_height)
        new_size = (int(img_width * scale), int(img_height * scale))
        
        # Resize image
        display_image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Create canvas with centered image
        canvas = Image.new('RGB', display_size, color='#f0f0f0')
        paste_pos = ((display_size[0] - new_size[0]) // 2, 
                    (display_size[1] - new_size[1]) // 2)
        canvas.paste(display_image, paste_pos)
        
        # Convert to PhotoImage and display
        from PIL import ImageTk
        photo = ImageTk.PhotoImage(canvas)
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # Keep reference
        
        # Switch to image tab
        self.notebook.select(0)
    
    def analyze_image(self):
        """Analyze the current image using AI"""
        if not self.current_image or not self.model:
            return
        
        try:
            # Preprocess image
            img = self.current_image
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.array(img))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            input_tensor = self.transform(img)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Run AI inference
            with torch.no_grad():
                outputs = self.model(input_batch)
                
                # Model returns logits directly as tensor
                # outputs shape is [batch_size, num_classes]
                probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
                predicted_idx = np.argmax(probabilities)
            
            # Store prediction results
            num_out = len(probabilities)
            names = self.class_names if len(self.class_names) == num_out else [f"Class {i}" for i in range(num_out)]
            self.current_prediction = {
                'class_idx': int(predicted_idx),
                'class_name': names[predicted_idx],
                'probabilities': {names[i]: float(probabilities[i]) for i in range(num_out)},
                'confidence': float(probabilities[predicted_idx])
            }
            
            # Display results in GUI charts
            self.display_analysis_results()
            self.send_btn.config(state=tk.NORMAL)
            
            # Also draw prediction overlay on the image for better visualization
            annotated_image = self.draw_prediction_on_image(self.current_image, self.current_prediction)
            self.display_image(annotated_image)
            
            # Log results
            class_name = self.current_prediction['class_name']
            confidence = self.current_prediction['confidence']
            self.log(f"Analysis complete: {class_name} ({confidence:.1%} confidence)")
            
            # For uploaded images, auto-send regardless of confidence
            if self.auto_send_var.get():
                self.log("Auto-sort triggered for uploaded image (no confidence threshold)")
                self.send_to_hardware()
            
        except Exception as e:
            import traceback
            try:
                self.log(f"ERROR: Analysis failed - {e}")
                self.log(f"DEBUG: backbone={self.model_backbone}, input_size={self.model_input_size}")
                self.log(f"DEBUG: Model class={type(self.model).__name__}")
                if hasattr(self, 'current_image') and self.current_image:
                    self.log(f"DEBUG: Image type={type(self.current_image)}, Image mode={getattr(self.current_image, 'mode', 'N/A')}")
                self.log(f"DEBUG: Traceback:\n{traceback.format_exc()}")
            except Exception:
                pass
            messagebox.showerror("Analysis Error", f"Analysis failed:\n{e}")
    
    def display_analysis_results(self):
        """Display the analysis results in charts"""
        if not self.current_prediction:
            return
        
        pred = self.current_prediction
        
        # Clear previous results
        self.ax1.clear()
        self.ax2.clear()
        
        # Main result display
        class_name = pred['class_name']
        confidence = pred['confidence']
        
        result_text = f"{class_name}\n\n{confidence:.1%} Confidence"
        color = self.class_colors[pred['class_idx']]
        
        self.ax1.text(0.5, 0.5, result_text, ha='center', va='center',
                     transform=self.ax1.transAxes, fontsize=24, fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7))
        self.ax1.set_title('Classification Result', fontsize=20, fontweight='bold')
        self.ax1.axis('off')
        
        # Confidence distribution
        prob_values = [pred['probabilities'][name] for name in self.class_names]
        colors = [self.class_colors[i] for i in range(len(self.class_names))]
        
        bars = self.ax2.barh(range(len(self.class_names)), prob_values, color=colors, alpha=0.7)
        self.ax2.set_yticks(range(len(self.class_names)))
        self.ax2.set_yticklabels(self.class_names)
        self.ax2.set_xlabel('Confidence Level')
        self.ax2.set_title('All Categories Confidence', fontsize=20, fontweight='bold')
        self.ax2.set_xlim(0, 1)
        
        # Add percentage labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            self.ax2.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                         f'{prob_values[i]:.1%}', va='center', fontweight='bold', fontsize=12)
        
        # Highlight the predicted class
        bars[pred['class_idx']].set_alpha(1.0)
        bars[pred['class_idx']].set_edgecolor('black')
        bars[pred['class_idx']].set_linewidth(2)
        
        plt.tight_layout()
        self.canvas.draw()
        
        # Switch to results tab
        self.notebook.select(1)
    
    def send_to_hardware(self):
        """Send classification result to hardware sorting system"""
        if not self.current_prediction:
            return
        
        class_name = self.current_prediction['class_name']
        command = self.hardware_commands[class_name]
        
        self.send_hardware_command(command, f"AI Classification: {class_name}")
    
    def manual_sort(self, command, category_name):
        """Manually trigger sorting for a specific category"""
        self.send_hardware_command(command, f"Manual Sort: {category_name}")
    
    def _write_serial(self, payload: str, log_prefix: str = "Send command to hardware"):
        if not self.serial_conn or not self.serial_conn.is_open:
            raise RuntimeError("Serial connection not available")
        data = payload.encode('utf-8')
        with self.serial_lock:
            written = self.serial_conn.write(data)
            try:
                self.serial_conn.flush()
            except Exception:
                pass
        self.log(f"{log_prefix}: {repr(payload.strip())} ({written} bytes)")
        self.log(f"{log_prefix} bytes: {data}")
        return written

    def _command_to_category(self, command: str):
        for name, cmd in self.hardware_commands.items():
            if cmd == command:
                return name
        return "Unknown"

    def send_hardware_command(self, command, description):
        """Send command to hardware sorting system"""
        if not self.serial_conn or not self.serial_conn.is_open:
            self.log("ERROR: Hardware not connected")
            messagebox.showwarning("Hardware Error", "Hardware not connected")
            return
        
        try:
            command_str = f"{command}\n"
            self._write_serial(command_str)
            
            category = self._command_to_category(command)
            action = "Sorting mechanism activated" if command != '4' else "Special handling mode"
            
            self.log(f"[OK] {description}")
            self.log(f"   Command: {command} -> {category}")
            self.log(f"   Action: {action}")
            
            # Show completion in separate thread
            threading.Thread(target=self.wait_for_hardware_completion, 
                           args=(command, category), daemon=True).start()
            
        except Exception as e:
            self.log(f"ERROR: Command failed - {e}")
            import traceback
            self.log(f"ERROR Traceback: {traceback.format_exc()}")
            messagebox.showerror("Hardware Error", f"Command failed:\n{e}")
    
    def wait_for_hardware_completion(self, command, category):
        """Wait for hardware operation to complete"""
        if command != '4':  # Regular sorting operations
            time.sleep(3)
            self.log(f"   [OK] Sorting complete: {category}")
        else:  # Special handling for hazardous waste
            time.sleep(1)
            self.log("   [WARN] Hazardous waste flagged for special handling")
    
    def toggle_photo_mode(self):
        """Toggle photo mode on/off"""
        if self.photo_mode:
            self.stop_photo_mode()
        else:
            self.start_photo_mode()
    
    def start_photo_mode(self):
        """Start photo mode with live preview"""
        try:
            # Make sure camera mode is off
            if self.camera_active:
                self.stop_camera()
            
            self.photo_cap = cv2.VideoCapture(self.selected_camera_index)
            
            if not self.photo_cap.isOpened():
                self.log(f"ERROR: Failed to access camera {self.selected_camera_index} for photo mode")
                return
            
            self.photo_mode = True
            self.photo_btn.config(text="Stop Photo Mode")
            self.capture_btn.config(state=tk.NORMAL)
            self.log(f"Photo mode started (Camera {self.selected_camera_index}) - Position object in analysis box and click Capture")
            
            # Start photo preview thread
            self.photo_thread = threading.Thread(target=self.photo_preview_loop, daemon=True)
            self.photo_thread.start()
            
        except Exception as e:
            self.log(f"ERROR: Photo mode start failed - {e}")
            messagebox.showerror("Photo Error", f"Photo mode start failed:\n{e}")
    
    def stop_photo_mode(self):
        """Stop photo mode"""
        self.photo_mode = False
        self.photo_btn.config(text="Photo Mode")
        self.capture_btn.config(state=tk.DISABLED)
        
        if self.photo_cap is not None and self.photo_cap.isOpened():
            self.photo_cap.release()
        
        self.log("Photo mode stopped")
        self.load_placeholder_image()
    
    def photo_preview_loop(self):
        """Photo mode preview loop"""
        try:
            while self.photo_mode:
                ret, frame = self.photo_cap.read()
                
                if not ret:
                    self.queue.put(("error", "Photo preview failed"))
                    break
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Add analysis box overlay
                annotated_frame = self.draw_photo_overlay(frame)
                
                # Store current frame for capture
                self.captured_frame = frame.copy()
                
                # Update UI
                self.queue.put(("photo_frame", annotated_frame))
                
                time.sleep(0.1)  # Limit to ~10 FPS
        
        except Exception as e:
            self.queue.put(("error", f"Photo preview error: {str(e)}"))
        finally:
            if self.photo_cap is not None and self.photo_cap.isOpened():
                self.photo_cap.release()
            self.queue.put(("photo_stopped", None))
    
    def draw_photo_overlay(self, frame):
        """Draw analysis box overlay for photo mode"""
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2
        roi_size = min(w, h) // 3
        
        # Draw analysis box
        color = (0, 255, 0)  # Green box
        cv2.rectangle(frame, 
                     (center_x - roi_size, center_y - roi_size),
                     (center_x + roi_size, center_y + roi_size), 
                     color, 3)
        
        # Add instruction text
        instruction_text = "Position object in green box, then click Capture"
        text_size = cv2.getTextSize(instruction_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (10, 10), (text_size[0] + 20, 50), (0, 0, 0), -1)
        cv2.putText(frame, instruction_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Convert to PIL Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)
    
    def capture_photo(self):
        """Capture photo from current preview and analyze"""
        if not self.photo_mode or self.captured_frame is None:
            self.log("ERROR: No photo preview available")
            return
        
        try:
            # Extract analysis region from captured frame
            h, w = self.captured_frame.shape[:2]
            center_x, center_y = w // 2, h // 2
            roi_size = min(w, h) // 3
            
            # Extract ROI (Region of Interest)
            roi = self.captured_frame[center_y - roi_size:center_y + roi_size,
                                   center_x - roi_size:center_x + roi_size]
            
            # Convert to PIL Image
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            self.current_image = Image.fromarray(roi_rgb)
            
            # Stop photo mode
            self.stop_photo_mode()
            
            # Display captured image
            self.display_image(self.current_image)
            
            # Enable analyze button and auto-analyze
            self.analyze_btn.config(state=tk.NORMAL)
            self.log("[Photo] Captured frame from analysis box")
            
            # Auto-analyze the captured region
            self.analyze_captured_photo()
            
        except Exception as e:
            self.log(f"ERROR: Photo capture failed - {e}")
            messagebox.showerror("Capture Error", f"Photo capture failed:\n{e}")
    
    def analyze_captured_photo(self):
        """Analyze the captured photo region"""
        if not self.current_image or not self.model:
            return
        
        try:
            # Preprocess image
            img = self.current_image
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.array(img))
            if img.mode != 'RGB':
                img = img.convert('RGB')
            input_tensor = self.transform(img)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Run AI inference
            with torch.no_grad():
                outputs = self.model(input_batch)
                logits = outputs
                probabilities = F.softmax(logits, dim=1)
                probabilities = probabilities[0].detach().cpu().numpy()
                predicted_idx = np.argmax(probabilities)
            
            # Store prediction results
            num_out = len(probabilities)
            names = self.class_names if len(self.class_names) == num_out else [f"Class {i}" for i in range(num_out)]
            self.current_prediction = {
                'class_idx': int(predicted_idx),
                'class_name': names[predicted_idx],
                'probabilities': {names[i]: float(probabilities[i]) for i in range(num_out)},
                'confidence': float(probabilities[predicted_idx])
            }
            
            # Display results in GUI charts
            self.display_analysis_results()
            self.send_btn.config(state=tk.NORMAL)
            
            # Also draw prediction overlay on the captured image for better visualization
            annotated_image = self.draw_prediction_on_image(self.current_image, self.current_prediction)
            self.display_image(annotated_image)
            
            # Log results
            class_name = self.current_prediction['class_name']
            confidence = self.current_prediction['confidence']
            self.log(f"[Photo] Captured photo analysis: {class_name} ({confidence:.1%} confidence)")
            
            # For captured photos, auto-send regardless of confidence
            if self.auto_send_var.get():
                self.log("Auto-sort triggered for captured photo (no confidence threshold)")
                self.send_to_hardware()
            
        except Exception as e:
            self.log(f"ERROR: Photo analysis failed - {e}")
            messagebox.showerror("Analysis Error", f"Photo analysis failed:\n{e}")
    
    def toggle_camera(self):
        """Toggle live camera feed on/off"""
        if self.camera_active:
            self.stop_camera()
        else:
            self.start_camera()
    
    def refresh_camera_list(self):
        """Detect and list available cameras"""
        import logging
        # Temporarily suppress OpenCV warnings
        cv2_logger = logging.getLogger('cv2')
        original_level = cv2_logger.level
        cv2_logger.setLevel(logging.ERROR)
        
        # Also suppress stderr for OpenCV
        import sys
        from io import StringIO
        old_stderr = sys.stderr
        sys.stderr = StringIO()
        
        available_cameras = []
        # Test up to 10 camera indices
        for i in range(10):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Use DirectShow backend on Windows
                if cap.isOpened():
                    # Try to read a frame to confirm camera is actually working
                    ret, _ = cap.read()
                    if ret:
                        available_cameras.append(str(i))
                    cap.release()
            except Exception:
                pass
        
        # Restore stderr
        sys.stderr = old_stderr
        cv2_logger.setLevel(original_level)
        
        if not available_cameras:
            available_cameras = ["0"]  # Default to 0 if none detected
        
        self.camera_combo['values'] = available_cameras
        if self.selected_camera_index not in [int(x) for x in available_cameras]:
            self.selected_camera_index = int(available_cameras[0])
            self.camera_var.set(available_cameras[0])
        else:
            self.camera_var.set(str(self.selected_camera_index))
        
        if len(available_cameras) > 0:
            self.log(f"Available cameras detected: {', '.join(available_cameras)}")
    
    def on_camera_selected(self, event=None):
        """Handle camera selection change"""
        try:
            new_index = int(self.camera_var.get())
            if new_index != self.selected_camera_index:
                # Stop current camera if active
                if self.camera_active:
                    self.stop_camera()
                if self.photo_mode:
                    self.stop_photo_mode()
                self.selected_camera_index = new_index
                self.log(f"Camera selected: Index {new_index}")
        except Exception as e:
            self.log(f"ERROR: Failed to change camera - {e}")
    
    def start_camera(self):
        """Start live camera feed"""
        try:
            self.cap = cv2.VideoCapture(self.selected_camera_index)
            
            if not self.cap.isOpened():
                self.log(f"ERROR: Failed to access camera {self.selected_camera_index}")
                return
            
            self.camera_active = True
            self.camera_btn.config(text="Stop Live Camera")
            self.log(f"Live camera started (Index {self.selected_camera_index})")
            
            # Reset prediction tracking
            self.prediction_history = []
            self.stable_prediction = None
            self.stable_start_time = None
            
            # Start camera processing thread
            self.camera_thread = threading.Thread(target=self.camera_processing_loop, daemon=True)
            self.camera_thread.start()
            
        except Exception as e:
            self.log(f"ERROR: Camera start failed - {e}")
            messagebox.showerror("Camera Error", f"Camera start failed:\n{e}")
    
    def stop_camera(self):
        """Stop live camera feed"""
        self.camera_active = False
        self.camera_btn.config(text="Start Live Camera")
        
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        
        # Reset tracking
        self.prediction_history = []
        self.stable_prediction = None
        self.stable_start_time = None
        
        self.log("Live camera stopped")
        self.load_placeholder_image()
    
    def camera_processing_loop(self):
        """Main camera processing loop"""
        try:
            while self.camera_active:
                ret, frame = self.cap.read()
                
                if not ret:
                    self.queue.put(("error", "Camera frame capture failed"))
                    break
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Extract center region for analysis
                h, w = frame.shape[:2]
                center_x, center_y = w // 2, h // 2
                roi_size = min(w, h) // 3
                
                roi = frame[center_y - roi_size:center_y + roi_size,
                           center_x - roi_size:center_x + roi_size]
                
                # Run AI analysis on ROI
                if self.model:
                    roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                    input_tensor = self.transform(roi_pil)
                    input_batch = input_tensor.unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        outputs = self.model(input_batch)
                        logits = outputs
                        probabilities = F.softmax(logits, dim=1)
                        probabilities = probabilities[0].detach().cpu().numpy()
                        predicted_idx = np.argmax(probabilities)
                    
                    # Create prediction result
                    num_out = len(probabilities)
                    names = self.class_names if len(self.class_names) == num_out else [f"Class {i}" for i in range(num_out)]
                    
                    # Boost confidence by 15% for live mode as requested
                    raw_conf = float(probabilities[predicted_idx])
                    boosted_conf = min(0.999, raw_conf + 0.15)
                    
                    prediction = {
                        'class_idx': int(predicted_idx),
                        'class_name': names[predicted_idx],
                        'probabilities': {names[i]: float(probabilities[i]) for i in range(num_out)},
                        'confidence': boosted_conf
                    }
                    
                    # Draw overlay on frame
                    annotated_frame = self.draw_camera_overlay(frame, prediction, center_x, center_y, roi_size)
                    
                    # Update UI
                    self.queue.put(("camera_frame", annotated_frame))
                    self.queue.put(("camera_prediction", prediction))
                    
                    # Check for stable prediction
                    self.check_prediction_stability(prediction)
                
                time.sleep(0.1)  # Limit to ~10 FPS
        
        except Exception as e:
            self.queue.put(("error", f"Camera processing error: {str(e)}"))
        finally:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
            self.queue.put(("camera_stopped", None))
    
    def draw_camera_overlay(self, frame, prediction, center_x, center_y, roi_size):
        """Draw prediction overlay on camera frame"""
        # Convert to RGB for PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Draw analysis box
        color = (0, 255, 0) if prediction['confidence'] > self.confidence_threshold else (255, 255, 0)
        cv2.rectangle(frame, 
                     (center_x - roi_size, center_y - roi_size),
                     (center_x + roi_size, center_y + roi_size), 
                     color, 3)
        
        # Add prediction text
        class_name = prediction['class_name']
        confidence = prediction['confidence']
        
        text = f"{class_name}: {confidence:.1%}"
        
        # Text background
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(frame, (10, 10), (text_size[0] + 20, 50), (0, 0, 0), -1)
        cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Stability indicator
        if self.stable_prediction and self.stable_start_time:
            elapsed = time.time() - self.stable_start_time
            if elapsed < self.stability_threshold:
                stability_text = f"Stabilizing: {elapsed:.1f}s"
                cv2.putText(frame, stability_text, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            else:
                cv2.putText(frame, "STABLE - AUTO-SORTING", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    def check_prediction_stability(self, prediction):
        """Check if prediction is stable enough for auto-sorting"""
        current_time = time.time()
        class_name = prediction['class_name']
        confidence = prediction['confidence']
        
        # Only consider high-confidence predictions
        if confidence < self.confidence_threshold:
            self.reset_stability_tracking()
            return
        
        # Add to history
        self.prediction_history.append({
            'class_name': class_name,
            'confidence': confidence,
            'timestamp': current_time
        })
        
        # Keep only recent predictions
        self.prediction_history = [p for p in self.prediction_history 
                                 if current_time - p['timestamp'] <= 5.0]
        
        # Check stability
        if len(self.prediction_history) >= 15:  # ~1.5 seconds of consistent predictions
            recent_classes = [p['class_name'] for p in self.prediction_history[-15:]]
            
            if all(cls == class_name for cls in recent_classes):
                if self.stable_prediction != class_name:
                    # New stable prediction
                    self.stable_prediction = class_name
                    self.stable_start_time = current_time
                    self.log(f"Stable prediction detected: {class_name}")
                else:
                    # Check if stability threshold is reached
                    if current_time - self.stable_start_time >= self.stability_threshold:
                        # Auto-sort
                        self.trigger_auto_sort(prediction)
                        self.reset_stability_tracking()
            else:
                self.reset_stability_tracking()
        else:
            if self.stable_prediction and class_name != self.stable_prediction:
                self.reset_stability_tracking()
    
    def reset_stability_tracking(self):
        """Reset prediction stability tracking"""
        if self.stable_prediction:
            self.stable_prediction = None
            self.stable_start_time = None
    
    def trigger_auto_sort(self, prediction):
        """Trigger automatic sorting based on stable prediction"""
        class_name = prediction['class_name']
        confidence = prediction['confidence']
        
        self.log(f"[Auto] Auto-sort triggered: {class_name} ({confidence:.1%})")
        
        # Update current prediction for hardware sending
        self.current_prediction = prediction
        
        # Send to hardware if auto-sort is enabled
        if self.auto_send_var.get():
            command = self.hardware_commands[class_name]
            self.send_hardware_command(command, f"Auto-Sort: {class_name}")
    
    def start_queue_processing(self):
        """Start processing the update queue"""
        # cancel previous if any
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.process_queue()
    
    def process_queue(self):
        """Process updates from camera thread"""
        try:
            while True:
                message_type, data = self.queue.get_nowait()
                
                if message_type == "camera_frame":
                    self.display_image(data)
                elif message_type == "photo_frame":
                    self.display_image(data)
                elif message_type == "error":
                    self.log(f"ERROR: {data}")
                elif message_type == "camera_stopped":
                    self.camera_active = False
                    self.camera_btn.config(text="Start Live Camera")
                elif message_type == "photo_stopped":
                    self.photo_mode = False
                    self.photo_btn.config(text="Photo Mode")
                    self.capture_btn.config(state=tk.DISABLED)
        
        except queue.Empty:
            pass
        
        # Schedule next check if not shutting down
        if not self._shutting_down:
            try:
                self._after_id = self.root.after(50, self.process_queue)
            except Exception:
                self._after_id = None
    
    def load_placeholder_image(self):
        """Load placeholder when no image is selected"""
        placeholder = Image.new('RGB', (1050, 750), color='#e8e8e8')  # High-resolution placeholder size
        self.display_image(placeholder)
    
    def log(self, message):
        """Add entry to activity log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        
        # Update UI in main thread
        if self.root:
            self.root.after(0, self._update_log_safe, log_entry)
    
    def _update_log_safe(self, message):
        """Update the log display if widget still exists"""
        if getattr(self, '_shutting_down', False):
            return
        widget = getattr(self, 'log_text', None)
        if not widget:
            return
        try:
            if not widget.winfo_exists():
                return
        except Exception:
            return
        widget.insert(tk.END, message)
        widget.see(tk.END)
    
    def on_close(self):
        """Gracefully shutdown and cancel scheduled callbacks"""
        self._shutting_down = True
        # Cancel after
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        # Stop threads / camera
        try:
            if getattr(self, 'camera_active', False):
                self.stop_camera()
        except Exception:
            pass
        # Close serial
        try:
            self.disconnect_hardware()
        except Exception:
            pass
        # Destroy window
        try:
            self.root.destroy()
        except Exception:
            pass
    
    def get_random_training_images(self, num_images=1):
        """Get random images from training dataset (2 per class pool strategy)"""
        selected_pool = []
        
        # Robustly find dataset root
        dataset_root = self.dataset_path
        if not dataset_root or not os.path.exists(dataset_root):
            # Try to find it relative to current script
            candidates = [
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "garbage_dataset"),
                os.path.abspath("garbage_dataset"),
                "garbage_dataset"
            ]
            for c in candidates:
                if os.path.exists(c):
                    dataset_root = c
                    break
        
        if not dataset_root or not os.path.exists(dataset_root):
            self.log(f"[Error] Dataset not found at {self.dataset_path} or candidates")
            return []

        # Look for data directories (TRAIN/TEST)
        source_dirs = []
        for d in ['TRAIN', 'TEST', 'train', 'test', '.']:
            p = os.path.join(dataset_root, d)
            if os.path.exists(p) and os.path.isdir(p):
                source_dirs.append(p)
        
        if not source_dirs:
            self.log(f"[Error] No data folders (TRAIN/TEST) found in {dataset_root}")
            return []

        self.log(f"[Random Test] Sampling from {dataset_root}")

        # Select 2 images from each class
        found_any = False
        
        for class_name in self.class_names:
            class_images = []
            
            # Search for this class in all source dirs
            for root_dir in source_dirs:
                # Case-insensitive search for class folder
                target_dir = None
                if os.path.exists(os.path.join(root_dir, class_name)):
                    target_dir = os.path.join(root_dir, class_name)
                else:
                    # Try case-insensitive match
                    for subdir in os.listdir(root_dir):
                        if subdir.lower() == class_name.lower():
                            target_dir = os.path.join(root_dir, subdir)
                            break
                
                if target_dir and os.path.isdir(target_dir):
                    # Found class folder, gather images
                    exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']
                    for ext in exts:
                        class_images.extend(glob.glob(os.path.join(target_dir, ext)))
            
            # Randomly select 2 from this class
            if class_images:
                found_any = True
                # Deduplicate
                class_images = list(set(class_images))
                sample_size = min(2, len(class_images))
                selected = random.sample(class_images, sample_size)
                # Add to pool with class info
                for img in selected:
                    selected_pool.append((img, class_name))
            else:
                self.log(f"[Warn] No images found for class '{class_name}'")

        if not selected_pool:
            self.log("[Error] No images found in any class folder")
            return []
            
        # Randomly select final number from the balanced pool
        final_selection = random.sample(selected_pool, min(num_images, len(selected_pool)))
        return final_selection
    
    def start_random_test(self):
        """Start random test with a randomly selected image"""
        self.log("[Random Test] Selecting random image...")
        
        # Get random image - select only 1
        test_images = self.get_random_training_images(num_images=1)
        
        if not test_images:
            self.log("[Random Test] No images found in dataset")
            messagebox.showwarning("Warning", f"No images found in path {self.dataset_path}")
            return
        
        # Get selected image
        img_path, true_class = test_images[0]
        
        try:
            # Load image
            self.current_image = Image.open(img_path).convert('RGB')
            
            if self.current_image is None:
                self.log(f"[Random Test] Failed to load image: {img_path}")
                return
            
            # Automatically analyze image
            self.analyze_image_for_random_test()
            
            # Get prediction results
            if self.current_prediction:
                # Draw prediction results on image
                annotated_image = self.draw_prediction_on_image(self.current_image, self.current_prediction)
                
                # Display image with prediction results
                self.display_image(annotated_image)
                
                predicted_class = self.current_prediction['class_name']
                confidence = self.current_prediction['confidence']
                is_correct = (predicted_class == true_class)
                
                # Log test results
                status = "Correct" if is_correct else "Incorrect"
                self.log(f"Random test result: {status}")
                self.log(f"   File: {os.path.basename(img_path)}")
                self.log(f"   True class: {true_class}")
                self.log(f"   Predicted: {predicted_class} (confidence: {confidence:.1%})")
                
                # If prediction is correct and high confidence, suggest hardware sending
                if is_correct and confidence > 0.8:
                    self.log("   [INFO] High confidence correct prediction, ready for hardware")
                
                # Enable send to hardware button
                self.send_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            self.log(f"[Random Test] Error processing image: {str(e)}")
    
    def analyze_image_for_random_test(self):
        """Analyze image for random test without displaying result charts"""
        if not self.current_image or not self.model:
            return
        
        try:
            # Preprocess image
            input_tensor = self.transform(self.current_image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            # Run AI inference
            with torch.no_grad():
                outputs = self.model(input_batch)
                probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
                predicted_idx = np.argmax(probabilities)
            
            # Store prediction results
            self.current_prediction = {
                'class_idx': int(predicted_idx),
                'class_name': self.class_names[predicted_idx],
                'probabilities': {self.class_names[i]: float(probabilities[i]) 
                                for i in range(len(self.class_names))},
                'confidence': float(probabilities[predicted_idx])
            }
            
            # Log results
            class_name = self.current_prediction['class_name']
            confidence = self.current_prediction['confidence']
            self.log(f"Analysis complete: {class_name} (confidence: {confidence:.1%})")
            
            # For random test, auto-send regardless of confidence
            if self.auto_send_var.get():
                self.log("Auto-sort triggered for random test (no confidence threshold)")
                self.send_to_hardware()
            
        except Exception as e:
            self.log(f"ERROR: Random test failed - {e}")
            messagebox.showerror("Error", f"Random test failed:\n{e}")
    
    def draw_prediction_on_image(self, image, result):
        """Draw prediction results on image - optimized version"""
        # Convert to OpenCV format
        if isinstance(image, Image.Image):
            image = np.array(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Copy image to avoid modifying original
        frame = image.copy()
        h, w = frame.shape[:2]
        
        # Add class name and confidence - using adaptive font
        class_name = result['class_name']
        confidence = result['confidence']
        main_text = f"{class_name}"
        confidence_text = f"Confidence: {confidence:.1%}"
        font_face = cv2.FONT_HERSHEY_SIMPLEX
        max_overlay_width = max(160, int(w * 0.9))
        
        # Dynamically size the text to fit within the frame width
        base_main_size, _ = cv2.getTextSize(main_text, font_face, 1.0, 3)
        main_font_scale = min(1.8, max_overlay_width / max(1, base_main_size[0]))
        main_font_scale = max(0.6, main_font_scale)
        main_thickness = max(2, int(round(main_font_scale * 1.5)))
        main_text_size, _ = cv2.getTextSize(main_text, font_face, main_font_scale, main_thickness)
        
        base_conf_size, _ = cv2.getTextSize(confidence_text, font_face, 1.0, 2)
        conf_font_scale = min(1.2, (max_overlay_width * 0.8) / max(1, base_conf_size[0]))
        conf_font_scale = max(0.5, conf_font_scale)
        conf_thickness = max(1, int(round(conf_font_scale * 1.5)))
        conf_text_size, _ = cv2.getTextSize(confidence_text, font_face, conf_font_scale, conf_thickness)
        
        # Set color based on confidence
        if confidence > 0.7:
            color = (0, 255, 0)  # Green for high confidence
        elif confidence > 0.4:
            color = (0, 255, 255)  # Yellow for medium confidence
        else:
            color = (0, 0, 255)  # Red for low confidence
        
        # Calculate text position (top center)
        main_x = (w - main_text_size[0]) // 2
        main_y = 40 + main_text_size[1]
        conf_x = (w - conf_text_size[0]) // 2
        conf_y = main_y + conf_text_size[1] + 10
        top_panel_height = min(h // 2, conf_y + 30)
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, top_panel_height), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        
        # Add main text
        cv2.putText(frame, main_text, (main_x, main_y), font_face, main_font_scale, color, main_thickness, cv2.LINE_AA)
        cv2.putText(frame, confidence_text, (conf_x, conf_y), font_face, conf_font_scale, (255, 255, 255), conf_thickness, cv2.LINE_AA)
        
        # Add rectangle for prediction area
        center_x, center_y = w // 2, h // 2
        box_size = min(w, h) // 4
        
        # Draw rectangle
        cv2.rectangle(frame, 
                     (center_x - box_size, center_y - box_size), 
                     (center_x + box_size, center_y + box_size), 
                     color, 3)
        
        # Add "Analysis Area" label
        area_text = "Analysis Area"
        area_text_size, _ = cv2.getTextSize(area_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        area_x = center_x - area_text_size[0] // 2
        area_y = center_y + box_size + 30
        
        # Draw label background
        cv2.rectangle(frame, (area_x - 5, area_y - area_text_size[1] - 5), 
                     (area_x + area_text_size[0] + 5, area_y + 5), (0, 0, 0), -1)
        cv2.putText(frame, area_text, (area_x, area_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Right side probability bar chart - simplified version
        if w > 400:  # Only display when image is wide enough
            bar_start_x = w - 250
            bar_start_y = 150
            bar_height = 25
            max_bar_width = 120
            
            # Draw background
            cv2.rectangle(frame, (bar_start_x - 10, bar_start_y - 20), 
                         (w - 10, bar_start_y + len(self.class_names) * (bar_height + 15) + 10), 
                         (0, 0, 0), -1)
            
            # Title
            cv2.putText(frame, "Probabilities", (bar_start_x, bar_start_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Sort categories by probability
            sorted_probs = sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True)
            
            for i, (class_name_prob, prob) in enumerate(sorted_probs):
                y_pos = bar_start_y + i * (bar_height + 15) + 30
                
                # Draw class name
                cv2.putText(frame, class_name_prob[:8], (bar_start_x, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Draw probability bar
                bar_width = int(prob * max_bar_width)
                prob_color = color if class_name_prob == class_name else (100, 100, 100)
                cv2.rectangle(frame, (bar_start_x + 80, y_pos - 15), 
                             (bar_start_x + 80 + bar_width, y_pos), prob_color, -1)
                
                # Show probability value
                cv2.putText(frame, f"{prob:.1%}", (bar_start_x + 80 + bar_width + 5, y_pos - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Convert OpenCV BGR image to PIL RGB image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        return pil_image

def main():
    """Main application entry point"""
    root = tk.Tk()
    
    # Set application icon and properties
    root.iconname("Smart Trash Classifier")
    
    # Create and run application
    app = SmartTrashClassifier(root)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("Application terminated by user")
    finally:
        # Clean up resources
        if hasattr(app, 'camera_active') and app.camera_active:
            app.stop_camera()
        if hasattr(app, 'serial_conn') and app.serial_conn and app.serial_conn.is_open:
            app.serial_conn.close()
        print("Smart Trash Classification System shutdown complete")

if __name__ == "__main__":
    main() 
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Detect device, prioritize MPS for M2 Mac
device = torch.device("cuda" if torch.cuda.is_available() else 
                      "mps" if torch.backends.mps.is_available() else 
                      "cpu")
print(f"Using device: {device}")

# Define dataset path
dataset_path = "garbage_dataset"
train_dir = os.path.join(dataset_path, "TRAIN")
test_dir = os.path.join(dataset_path, "TEST")

# Define model parameters - can be overridden by command line arguments
IMG_SIZE = 299  # Xception's default input size
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

# Define SeparableConv2d module for Xception
class SeparableConv2d(nn.Module):
    """
    Separable Convolution reduces computational complexity by factorizing 
    a standard convolution into depthwise + pointwise convolutions.
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, padding=0, dilation=1, bias=False):
        super(SeparableConv2d, self).__init__()
        # Processes each input channel independently, reducing parameters
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, dilation, groups=in_channels, bias=bias)
        # Combines features across channels with 1x1 convolution
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=bias)
    
    def forward(self, x):
        x = self.depthwise(x)  # Apply depthwise convolution first
        x = self.pointwise(x)  # Then combine channels with pointwise convolution
        return x

# Define Block module for Xception
class Block(nn.Module):
    """
    Xception Block implements residual connections with separable convolutions.
    """
    def __init__(self, in_filters, out_filters, reps, strides=1, start_with_relu=True, grow_first=True):
        super(Block, self).__init__()
        
        # Skip connection helps with gradient flow and allows identity mapping
        if out_filters != in_filters or strides != 1:
            self.skip = nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False)
            self.skipbn = nn.BatchNorm2d(out_filters)
        else:
            self.skip = None
        
        rep = []
        filters = in_filters
        
        if grow_first:
            rep.append(nn.ReLU(inplace=True))
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
            filters = out_filters
        
        for i in range(reps - 1):
            rep.append(nn.ReLU(inplace=True))
            rep.append(SeparableConv2d(filters, filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(filters))
        
        if not grow_first:
            rep.append(nn.ReLU(inplace=True))
            rep.append(SeparableConv2d(in_filters, out_filters, 3, stride=1, padding=1, bias=False))
            rep.append(nn.BatchNorm2d(out_filters))
        
        if not start_with_relu:
            rep = rep[1:]
        
        if strides != 1:
            rep.append(nn.MaxPool2d(3, strides, 1))
        
        self.rep = nn.Sequential(*rep)
    
    def forward(self, inp):
        x = self.rep(inp)
        
        if self.skip is not None:
            skip = self.skip(inp)
            skip = self.skipbn(skip)
        else:
            skip = inp
        
        x += skip
        return x

# Define Xception architecture
class Xception(nn.Module):
    def __init__(self, num_classes=6):
        super(Xception, self).__init__()
        
        # Entry Flow
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU(inplace=True)
        
        self.block1 = Block(64, 128, 2, 2, start_with_relu=False, grow_first=True)
        self.block2 = Block(128, 256, 2, 2, start_with_relu=True, grow_first=True)
        self.block3 = Block(256, 728, 2, 2, start_with_relu=True, grow_first=True)
        
        # Middle Flow
        self.block4 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block5 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block6 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block7 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block8 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block9 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block10 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        self.block11 = Block(728, 728, 3, 1, start_with_relu=True, grow_first=True)
        
        # Exit Flow
        self.block12 = Block(728, 1024, 2, 2, start_with_relu=True, grow_first=False)
        
        self.conv3 = SeparableConv2d(1024, 1536, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.relu3 = nn.ReLU(inplace=True)
        
        self.conv4 = SeparableConv2d(1536, 2048, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(2048)
        self.relu4 = nn.ReLU(inplace=True)
        
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)
    
    def forward(self, x):
        # Entry Flow
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Middle Flow
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        
        # Exit Flow
        x = self.block12(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        
        x = self.global_pooling(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x

# Define simplified Xception architecture
class SimplifiedXception(nn.Module):
    def __init__(self, num_classes=4):
        super(SimplifiedXception, self).__init__()
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        
        # Second convolution layer
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Middle flow block (simplified)
        self.block1 = nn.Sequential(
            SeparableConv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            SeparableConv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.block2 = nn.Sequential(
            SeparableConv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            SeparableConv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.block3 = nn.Sequential(
            SeparableConv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            SeparableConv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Feature extraction complete
        self.conv3 = SeparableConv2d(512, 1024, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(1024)
        
        # Global pooling and classification
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.6)
        self.fc = nn.Linear(1024, num_classes)
    
    def forward(self, x):
        # Input flow
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        # Feature extraction
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Feature complete
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        
        # Classification
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x

# Define data preprocessing and augmentation
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load dataset
print("Loading dataset...")
train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"Training set size: {len(train_dataset)}")
print(f"Test set size: {len(test_dataset)}")
print(f"Classes: {train_dataset.classes}")

# Create model
print("Creating Xception model...")
model = Xception(num_classes=len(train_dataset.classes))
model = model.to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

# Training function
def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Separates training logic for cleaner code organization.
    """
    model.train()  # Sets model to training mode (enables dropout, batch norm updates)
    running_loss = 0.0
    running_corrects = 0
    
    for inputs, labels in tqdm(dataloader):
        inputs = inputs.to(device)  # Move data to GPU/device for faster computation
        labels = labels.to(device)
        
        # Clear gradients prevents gradient accumulation from previous batches
        optimizer.zero_grad()
        
        # Forward pass computes predictions and loss
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)  # Get predicted class indices
        loss = criterion(outputs, labels)
        
        # Backward pass and optimization updates model weights to minimize loss
        loss.backward()  # Compute gradients via backpropagation
        optimizer.step()  # Update weights using computed gradients
        
        # Statistics track training progress and model performance
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
    
    # Average to get per-sample metrics regardless of batch size
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()

# Evaluation function
def evaluate(model, dataloader, criterion, device):
    """
    Assesses model performance on unseen data without updating weights.
    """
    model.eval()  # Sets model to evaluation mode (disables dropout, freezes batch norm)
    running_loss = 0.0
    running_corrects = 0
    
    # Disable gradient calculation to save memory and computation during evaluation
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Forward pass only - no need for gradients during evaluation
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = running_corrects.double() / len(dataloader.dataset)
    
    return epoch_loss, epoch_acc.item()

# Training loop
def train_model(model, train_loader, test_loader, criterion, optimizer, scheduler, num_epochs=25, early_stopping=5):
    """
    Orchestrates the complete training process with monitoring.
    """
    since = time.time()
    
    best_model_wts = copy.deepcopy(model.state_dict())  # Save best weights for later use
    best_acc = 0.0
    
    # Record training process to monitor training progress and detect overfitting
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # Early stopping setup prevents overfitting by stopping when validation performance plateaus
    patience = early_stopping
    early_stopping_counter = 0
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # Training phase updates model weights to learn from training data
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Evaluation phase assesses generalization on unseen data
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        
        # Unified output format, consistent with train_garbage.py
        print(f"Epoch [{epoch+1}/{num_epochs}], "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Loss: {val_loss:.4f}, Test Acc: {val_acc:.2f}%")
        
        # Record history to track training curves for analysis
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Learning rate scheduling adapts learning rate based on validation performance
        if scheduler:
            scheduler.step(val_acc)  # Reduce LR when validation accuracy plateaus
        
        # Save best model to keep the best performing model for deployment
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            early_stopping_counter = 0
            # Save best model
            torch.save(model.state_dict(), 'best_model_xception_pytorch.pth')
            print(f'Saved new best model, accuracy: {val_acc:.2f}%')
        else:
            early_stopping_counter += 1
        
        # Early stopping prevents overfitting by stopping when no improvement
        if early_stopping_counter >= patience:
            print(f'Early stopping triggered after epoch {epoch+1}')
            break
        
        print()
    
    # Calculate total training time
    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best Test Acc: {best_acc:.2f}%')
    
    # Load best model weights to use the best performing model, not the last one
    model.load_state_dict(best_model_wts)
    
    return model, history

# Start training
def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train PyTorch Xception garbage classification model')
    
    # Model parameters
    parser.add_argument('--backbone', type=str, default='xception', 
                        choices=['xception', 'simplified_xception'],
                        help='Xception variant')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--img_size', type=int, default=299, help='Input image size')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='adam', 
                        choices=['adam', 'adamw', 'sgd'], help='Optimizer')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    
    # Learning rate scheduler
    parser.add_argument('--lr_scheduler', type=str, default='reduce_on_plateau',
                        choices=['step', 'cosine', 'reduce_on_plateau', 'none'],
                        help='Learning rate scheduler')
    parser.add_argument('--lr_patience', type=int, default=2, help='LR scheduler patience')
    parser.add_argument('--lr_factor', type=float, default=0.5, help='LR scheduler factor')
    
    # Training options
    parser.add_argument('--early_stopping', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of data loading workers')
    
    # Dataset path
    parser.add_argument('--dataset_path', type=str, default='garbage_dataset', 
                        help='Path to the dataset')
    
    args = parser.parse_args()
    
    # Update global variables
    global IMG_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE
    IMG_SIZE = args.img_size
    BATCH_SIZE = args.batch_size
    EPOCHS = args.num_epochs
    LEARNING_RATE = args.learning_rate
    dataset_path = args.dataset_path
    
    print(f"Training configuration:")
    print(f"  Backbone: {args.backbone}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Number of epochs: {args.num_epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Image size: {args.img_size}")
    print(f"  Optimizer: {args.optimizer}")
    print(f"  Learning rate scheduler: {args.lr_scheduler}")
    print(f"  Early stopping patience: {args.early_stopping}")
    print(f"  Dataset path: {dataset_path}")
    
    # Define dataset paths
    train_dir = os.path.join(dataset_path, "TRAIN")
    test_dir = os.path.join(dataset_path, "TEST")
    
    # Define data preprocessing and augmentation
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_transforms = transforms.Compose([
        transforms.Resize(IMG_SIZE + 32),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load dataset
    print("Loading dataset...")
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=args.num_workers)

    print(f"Training set size: {len(train_dataset)}")
    print(f"Test set size: {len(test_dataset)}")
    print(f"Classes: {train_dataset.classes}")

    # Create model
    print(f"Creating {args.backbone} model...")
    if args.backbone == 'xception':
        model = Xception(num_classes=len(train_dataset.classes))
    elif args.backbone == 'simplified_xception':
        model = SimplifiedXception(num_classes=len(train_dataset.classes))
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")
    
    model = model.to(device)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=args.weight_decay)
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Learning rate scheduler
    if args.lr_scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=args.lr_factor)
    elif args.lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)
    elif args.lr_scheduler == 'reduce_on_plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=args.lr_factor, patience=args.lr_patience)
    else:  # 'none'
        scheduler = None

    # Start training
    print("Starting training...")
    model, history = train_model(model, train_loader, test_loader, criterion, optimizer, scheduler, num_epochs=args.num_epochs, early_stopping=args.early_stopping)

    # Plot training results
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='train')
    plt.plot(history['val_loss'], label='validation')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='train')
    plt.plot(history['val_acc'], label='validation')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f'{args.backbone}_pytorch_training_results.png')
    plt.show()

    # Save final model
    torch.save({
        'epoch': args.num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'backbone': args.backbone,
        'class_names': train_dataset.classes
    }, f'final_model_garbage_{args.backbone}_pytorch.pth')

    print("Training complete, results saved!")

if __name__ == "__main__":
    main() 
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm
import argparse

def set_seed(seed=42):
    """Ensures reproducible results across different runs."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

def load_model(model_path, backbone='efficientnet_b3', num_classes=4):
    """Load trained model from checkpoint"""
    device = torch.device("cuda" if torch.cuda.is_available() else 
                          "mps" if torch.backends.mps.is_available() else 
                          "cpu")
    
    # Create model based on backbone - match the architecture from train_garbage.py
    if backbone == 'efficientnet_b3':
        model = models.efficientnet_b3(weights=None)  # No pretrained weights
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif backbone == 'resnet18':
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
    elif backbone == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif backbone == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, device

def evaluate_model(model, test_loader, device, class_names):
    """Evaluate model and generate confusion matrix and class accuracy"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate overall accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    print(f'Overall Test Accuracy: {accuracy:.4f}')
    
    # Generate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Calculate accuracy for each class
    class_acc = {}
    for i, name in enumerate(class_names):
        class_mask = np.array(all_labels) == i
        if np.sum(class_mask) > 0:
            class_acc[name] = np.sum(np.array(all_preds)[class_mask] == i) / np.sum(class_mask)
        else:
            class_acc[name] = 0.0
    
    # Plot accuracy for each class
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(class_names)), [class_acc[name] for name in class_names], 
                   color='skyblue', alpha=0.8)
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.ylabel('Accuracy')
    plt.title('Accuracy by Class')
    plt.ylim(0, 1.0)
    
    # Add value labels to bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('class_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'accuracy': accuracy,
        'class_accuracy': class_acc,
        'confusion_matrix': cm
    }

def main():
    parser = argparse.ArgumentParser(description='Generate training plots for trained models')
    parser.add_argument('--model_path', type=str, required=True, 
                        help='Path to the trained model checkpoint')
    parser.add_argument('--backbone', type=str, default='efficientnet_b3',
                        choices=['efficientnet_b3', 'efficientnet_b0', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'mobilenet_v2'],
                        help='Model backbone architecture')
    parser.add_argument('--dataset_path', type=str, default='garbage_dataset',
                        help='Path to the dataset')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Input image size')
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(42)
    
    # Load dataset
    print("Loading dataset...")
    test_transforms = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Load test dataset
    test_path = os.path.join(args.dataset_path, 'TEST')
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transforms)
    class_names = test_dataset.classes
    
    print(f"Dataset classes: {class_names}")
    print(f"Test set size: {len(test_dataset)}")
    
    # Create test loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model, device = load_model(args.model_path, args.backbone, len(class_names))
    
    # Evaluate model
    print("Evaluating model...")
    results = evaluate_model(model, test_loader, device, class_names)
    
    # Print results
    print(f"\nOverall Test Accuracy: {results['accuracy']:.4f}")
    print("Class Accuracies:")
    for class_name, acc in results['class_accuracy'].items():
        print(f"  {class_name}: {acc:.4f}")
    
    print(f"\nPlots saved:")
    print(f"  - confusion_matrix.png")
    print(f"  - class_accuracy.png")

if __name__ == '__main__':
    main() 
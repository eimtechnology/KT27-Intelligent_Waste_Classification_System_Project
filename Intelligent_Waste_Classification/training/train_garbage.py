import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, models, datasets
import matplotlib.pyplot as plt
import numpy as np
import random
import argparse
from tqdm import tqdm
from sklearn.utils import class_weight
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
from collections import Counter
from torch.cuda.amp import autocast, GradScaler
import contextlib

# Custom loss functions from train.py
class LabelSmoothingLoss(nn.Module):
    """
    Label Smoothing prevents overconfidence and improves generalization.
    """
    def __init__(self, classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.confidence = 1.0 - smoothing  # Main probability for correct class
        self.smoothing = smoothing  # Small probability distributed to other classes
        self.classes = classes
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)  # Numerical stability in log space
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.classes - 1))  # Distribute smoothing evenly
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)  # Set correct class to confidence
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))

class FocalLoss(nn.Module):
    """
    Focal Loss addresses class imbalance by down-weighting easy examples.
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Class weights for imbalanced datasets
        self.gamma = gamma  # Focusing parameter - higher gamma = more focus on hard examples
        self.reduction = reduction
        self.cross_entropy = nn.CrossEntropyLoss(weight=alpha, reduction='none')
        
    def forward(self, inputs, targets):
        ce_loss = self.cross_entropy(inputs, targets)
        pt = torch.exp(-ce_loss)  # Probability of correct prediction
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss  # Down-weight easy examples
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# Mixup function
def mixup_data(x, y, alpha=1.0):
    """
    Mixup improves generalization by creating interpolated training samples.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)  # Beta distribution creates smooth interpolation weights
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)  # Random permutation ensures different samples

    mixed_x = lam * x + (1 - lam) * x[index, :]  # Linear interpolation of images
    y_a, y_b = y, y[index]  # Corresponding label pairs
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Computes loss for interpolated labels.
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# CutMix function
def cutmix_data(x, y, alpha=1.0):
    """
    CutMix creates new training samples by cutting and pasting image regions.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
        
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)  # Generate random bounding box
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]  # Replace region
    
    # Adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    """
    Generates random bounding box coordinates for CutMix.
    """
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)  # Sqrt maintains aspect ratio relationship
    cut_w = np.int_(W * cut_rat)
    cut_h = np.int_(H * cut_rat)
    
    # uniform
    cx = np.random.randint(W)  # Random center ensures diverse cut locations
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)  # Clip ensures bounding box stays within image
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    return bbx1, bby1, bbx2, bby2

# Set seed for reproducibility
def set_seed(seed=42):
    """
    Ensures reproducible results across different runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        torch.backends.cudnn.benchmark = True  # Enable benchmark mode for faster training

def get_class_distribution(dataset):
    """
    Analyzes dataset balance for class weighting.
    """
    targets = []
    for _, label in dataset.samples:
        targets.append(label)
    return Counter(targets)

def evaluate_model_comprehensive(model, test_loader, device, class_names, model_name):
    """
    Comprehensive model evaluation with confusion matrix and class accuracy plots.
    """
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
    plt.savefig(f'confusion_matrix_{model_name}.png', dpi=300, bbox_inches='tight')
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
    plt.savefig(f'class_accuracy_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return {
        'accuracy': accuracy,
        'class_accuracy': class_acc,
        'confusion_matrix': cm
    }

def plot_training_results(train_losses, test_losses, train_accuracies, test_accuracies, 
                         learning_rates, model_name):
    """
    Plot comprehensive training results including learning rate curve.
    """
    plt.figure(figsize=(15, 5))
    
    # Loss curves
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(test_losses, label='Testing Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss Curves')
    plt.grid(True, alpha=0.3)
    
    # Accuracy curves
    plt.subplot(1, 3, 2)
    plt.plot(train_accuracies, label='Training Accuracy', color='blue')
    plt.plot(test_accuracies, label='Testing Accuracy', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Accuracy Curves')
    plt.grid(True, alpha=0.3)
    
    # Learning rate schedule
    plt.subplot(1, 3, 3)
    plt.plot(learning_rates, color='green', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'training_results_{model_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training plots saved as: training_results_{model_name}.png")

def main():
    # Set random seed
    set_seed(42)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train a garbage classification model')
    
    # Model and training parameters
    parser.add_argument('--backbone', type=str, default='resnet18', 
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 
                                 'efficientnet_b0', 'efficientnet_b3', 'mobilenet_v2'],
                        help='Backbone architecture')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='adam', 
                        choices=['adam', 'sgd', 'adamw'], help='Optimizer')
    
    # Loss function
    parser.add_argument('--loss_fn', type=str, default='cross_entropy', 
                        choices=['cross_entropy', 'label_smoothing', 'focal_loss'],
                        help='Loss function')
    parser.add_argument('--smoothing', type=float, default=0.1, help='Label smoothing factor')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal loss gamma')
    
    # LR scheduler
    parser.add_argument('--lr_scheduler', type=str, default='reduce_on_plateau',
                        choices=['step', 'cosine', 'reduce_on_plateau', 'none'],
                        help='Learning rate scheduler')
    
    # Data augmentation
    parser.add_argument('--use_mixup', action='store_true', help='Use mixup augmentation')
    parser.add_argument('--use_cutmix', action='store_true', help='Use cutmix augmentation')
    parser.add_argument('--mixup_alpha', type=float, default=1.0, help='Mixup alpha parameter')
    
    # Sample balancing
    parser.add_argument('--balance_samples', action='store_true', help='Balance class samples')
    
    # Performance optimizations
    parser.add_argument('--img_size', type=int, default=224, help='Input image size')
    parser.add_argument('--use_amp', action='store_true', help='Use mixed precision training')
    parser.add_argument('--num_workers', type=int, default=4, 
                        help='Number of workers for data loading')
    parser.add_argument('--early_stopping', type=int, default=0, 
                        help='Early stopping patience (0 to disable)')
    parser.add_argument('--gradient_accumulation', type=int, default=1, 
                        help='Number of steps for gradient accumulation')
    parser.add_argument('--device', type=str, default='auto', 
                        choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='Device to use (auto, cpu, cuda, mps)')
    
    # New dataset path
    parser.add_argument('--dataset_path', type=str, default='garbage_dataset', 
                        help='Path to the dataset')
    
    args = parser.parse_args()
    
    # Device selection based on parameters or automatic detection
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')  # Fastest training on NVIDIA GPUs
        elif torch.backends.mps.is_built() and torch.backends.mps.is_available():
            device = torch.device('mps')  # GPU acceleration for Apple Silicon
        else:
            device = torch.device('cpu')  # Universal compatibility
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    print(f"Using backbone: {args.backbone}")
    print(f"Using optimizer: {args.optimizer}")
    print(f"Using loss function: {args.loss_fn}")
    print(f"Using LR scheduler: {args.lr_scheduler}")
    print(f"Using mixup: {args.use_mixup}")
    print(f"Using cutmix: {args.use_cutmix}")
    print(f"Using balanced sampling: {args.balance_samples}")
    
    # Set mixed precision training based on device type
    use_amp = args.use_amp and (device.type == 'cuda')  # MPS doesn't support AMP yet
    if args.use_amp and device.type == 'mps':
        print("Warning: Mixed precision training is not supported on MPS device. Disabling.")
        use_amp = False
    else:
        print(f"Using mixed precision: {use_amp}")
    
    print(f"Gradient accumulation steps: {args.gradient_accumulation}")
    
    # Scale for mixed precision training
    scaler = GradScaler() if use_amp else None  # Prevents underflow in mixed precision
    
    # Data augmentation and normalization - optimize for speed
    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(),  # Improves generalization by mirroring images
        # Apply less expensive augmentations with higher probability
        transforms.RandomApply([
            transforms.RandomRotation(20),  # Simulates different viewing angles
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # Handles lighting variations
            transforms.RandomVerticalFlip(),  # Additional symmetry augmentation
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Simulates slight camera movements
        ], p=0.5),  # Balance between augmentation and training speed
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet normalization for pretrained models
    ])

    test_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load datasets from the new path
    train_dataset = datasets.ImageFolder(root=os.path.join(args.dataset_path, 'TRAIN'), transform=train_transform)
    test_dataset = datasets.ImageFolder(root=os.path.join(args.dataset_path, 'TEST'), transform=test_transform)

    # Class balancing with weighted sampling
    if args.balance_samples:
        class_distribution = get_class_distribution(train_dataset)
        print(f"Original class distribution: {class_distribution}")
        
        targets = torch.tensor([target for _, target in train_dataset.samples])
        class_weights = 1. / torch.tensor([class_distribution[t] for t in range(len(class_distribution))])  # Give more weight to rare classes
        sample_weights = class_weights[targets]
        
        sampler = WeightedRandomSampler(weights=sample_weights, 
                                         num_samples=len(sample_weights), 
                                         replacement=True)  # Allows oversampling of rare classes
        
        train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, 
                                 sampler=sampler, num_workers=args.num_workers,
                                 pin_memory=True if device.type != 'cpu' else False,  # Faster GPU transfer
                                 prefetch_factor=2 if args.num_workers > 0 else None)  # Reduces data loading bottleneck
        print("Using weighted random sampler for class balancing")
    else:
        train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, 
                                 shuffle=True, num_workers=args.num_workers,
                                 pin_memory=True if device.type != 'cpu' else False, 
                                 prefetch_factor=2 if args.num_workers > 0 else None)
    
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=args.num_workers,
                            pin_memory=True if device.type != 'cpu' else False, 
                            prefetch_factor=2 if args.num_workers > 0 else None)

    # Map class indices to class names
    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"Classes: {class_names}")

    # Load model based on specified backbone - for speed optimization
    backbone_args = {'weights': 'IMAGENET1K_V1'}  # Faster convergence and better performance
    
    # Fast backbone loading
    if args.backbone == 'resnet18':
        model = models.resnet18(**backbone_args)
        model.fc = nn.Linear(model.fc.in_features, num_classes)  # Adapt to our number of classes
    elif args.backbone == 'resnet34':
        model = models.resnet34(**backbone_args)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif args.backbone == 'resnet50':
        model = models.resnet50(**backbone_args)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif args.backbone == 'resnet101':
        model = models.resnet101(**backbone_args)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif args.backbone == 'efficientnet_b0':
        model = models.efficientnet_b0(**backbone_args)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif args.backbone == 'efficientnet_b3':
        model = models.efficientnet_b3(**backbone_args)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif args.backbone == 'mobilenet_v2':
        model = models.mobilenet_v2(**backbone_args)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")
    
    model = model.to(device)

    # Calculate class weights for loss functions
    if args.loss_fn == 'focal_loss':
        class_distribution = get_class_distribution(train_dataset)
        # Calculate inverse frequency weights
        class_weights = torch.tensor([1.0 / class_distribution[i] for i in range(num_classes)], device=device)  # Focus on rare classes
        # Normalize weights
        class_weights = class_weights / class_weights.sum() * num_classes  # Maintains loss scale
    else:
        class_weights = None

    # Define loss function
    if args.loss_fn == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()
    elif args.loss_fn == 'label_smoothing':
        criterion = LabelSmoothingLoss(classes=num_classes, smoothing=args.smoothing)
    elif args.loss_fn == 'focal_loss':
        criterion = FocalLoss(alpha=class_weights, gamma=args.focal_gamma)
    else:
        raise ValueError(f"Unsupported loss function: {args.loss_fn}")

    # Define optimizer
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    # Define learning rate scheduler
    if args.lr_scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)  # Simple periodic learning rate reduction
    elif args.lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.num_epochs)  # Smooth learning rate decay
    elif args.lr_scheduler == 'reduce_on_plateau':
        # Remove verbose parameter for compatibility with newer PyTorch versions
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)  # Reduces LR when loss stops improving
    else:  # 'none'
        scheduler = None

    # Training metrics
    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []
    learning_rates = []  # Track learning rate changes
    best_accuracy = 0.0
    early_stop_counter = 0
    
    # Training loop
    for epoch in range(args.num_epochs):
        model.train()  # Enables dropout and batch norm updates
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Training phase
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Train]")
        optimizer.zero_grad()  # Zero gradients before accumulation
        
        for batch_idx, (images, labels) in enumerate(train_bar):
            images, labels = images.to(device), labels.to(device)
            
            # Apply mixup or cutmix augmentation
            use_mixup = args.use_mixup and random.random() < 0.5  # Balance augmentation and training stability
            use_cutmix = args.use_cutmix and random.random() < 0.5 and not use_mixup  # Avoid excessive augmentation
            
            # Use autocast for mixed precision training (CUDA only)
            if use_amp:
                with autocast():  # Enables automatic mixed precision
                    if use_mixup:
                        images, labels_a, labels_b, lam = mixup_data(images, labels, args.mixup_alpha)
                        outputs = model(images)
                        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                    elif use_cutmix:
                        images, labels_a, labels_b, lam = cutmix_data(images, labels, args.mixup_alpha)
                        outputs = model(images)
                        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                    else:
                        # Standard forward pass
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                    
                    # Gradient accumulation
                    loss = loss / args.gradient_accumulation  # Maintains effective batch size
            else:
                # Standard precision training
                if use_mixup:
                    images, labels_a, labels_b, lam = mixup_data(images, labels, args.mixup_alpha)
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                elif use_cutmix:
                    images, labels_a, labels_b, lam = cutmix_data(images, labels, args.mixup_alpha)
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    # Standard forward pass
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                # Gradient accumulation
                loss = loss / args.gradient_accumulation
            
            # Backward pass with mixed precision
            if use_amp:
                scaler.scale(loss).backward()  # Prevents underflow in mixed precision
                if (batch_idx + 1) % args.gradient_accumulation == 0:
                    scaler.step(optimizer)  # Handles gradient scaling
                    scaler.update()  # Adjusts scaling factor
                    optimizer.zero_grad()
            else:
                loss.backward()  # Computes gradients via backpropagation
                if (batch_idx + 1) % args.gradient_accumulation == 0:
                    optimizer.step()  # Updates model weights
                    optimizer.zero_grad()
            
            # Calculate accuracy
            with torch.no_grad():  # Saves memory during accuracy calculation
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                
                if use_mixup or use_cutmix:
                    # For mixup/cutmix, calculate accuracy based on highest probability
                    correct += (lam * (predicted == labels_a).sum().item() + 
                                (1 - lam) * (predicted == labels_b).sum().item())  # Accounts for mixed labels
                else:
                    correct += (predicted == labels).sum().item()
                    
                running_loss += loss.item() * args.gradient_accumulation
                
                # Update progress bar
                train_bar.set_postfix(loss=loss.item() * args.gradient_accumulation, 
                                     acc=100.0*correct/total)
        
        # Make sure to step optimizer if batch size doesn't divide evenly
        if use_amp and (len(train_loader) % args.gradient_accumulation != 0):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        elif len(train_loader) % args.gradient_accumulation != 0:
            optimizer.step()
            optimizer.zero_grad()
        
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100.0 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        
        # Testing phase
        model.eval()  # Disables dropout and freezes batch norm
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():  # No need for gradients during evaluation
            test_bar = tqdm(test_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} [Test]")
            for images, labels in test_bar:
                images, labels = images.to(device), labels.to(device)
                
                # Forward pass
                if use_amp:
                    with autocast():
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                running_loss += loss.item()
                
                # Update progress bar
                test_bar.set_postfix(loss=loss.item(), acc=100.0*correct/total)
        
        test_loss = running_loss / len(test_loader)
        test_accuracy = 100.0 * correct / total
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        
        # Record current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)
        
        # Update learning rate if using a scheduler
        if args.lr_scheduler == 'reduce_on_plateau':
            scheduler.step(test_loss)  # Reduces LR when validation loss plateaus
        elif scheduler is not None:
            scheduler.step()
        
        print(f"Epoch [{epoch+1}/{args.num_epochs}], "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%, "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.2f}%")
        
        # Save the best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            early_stop_counter = 0  # Reset counter
            print(f"Saving best model with accuracy: {test_accuracy:.2f}%")
            model_name = f"best_model_garbage_{args.backbone}_{args.optimizer}_{args.loss_fn}.pth"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': test_accuracy,
                'backbone': args.backbone,
                'class_names': class_names
            }, model_name)
        else:
            # Early stopping
            if args.early_stopping > 0:
                early_stop_counter += 1
                if early_stop_counter >= args.early_stopping:
                    print(f"Early stopping after {args.early_stopping} epochs without improvement")
                    break

    # Save the final model
    final_model_name = f"final_model_garbage_{args.backbone}_{args.optimizer}_{args.loss_fn}.pth"
    torch.save({
        'epoch': args.num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': test_accuracy,
        'backbone': args.backbone,
        'class_names': class_names
    }, final_model_name)

    # Plot training and testing metrics
    plot_training_results(train_losses, test_losses, train_accuracies, test_accuracies, 
                         learning_rates, f'{args.backbone}_{args.optimizer}_{args.loss_fn}')

    # Evaluate the final model comprehensively
    print("\n" + "="*50)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("="*50)
    evaluation_results = evaluate_model_comprehensive(model, test_loader, device, class_names, f'{args.backbone}_{args.optimizer}_{args.loss_fn}')
    
    # Print final summary
    print("\n" + "="*50)
    print("FINAL TRAINING SUMMARY")
    print("="*50)
    print(f"Best Test Accuracy: {best_accuracy:.2f}%")
    print(f"Final Test Accuracy: {evaluation_results['accuracy']:.4f}")
    print(f"Model Architecture: {args.backbone}")
    print(f"Optimizer: {args.optimizer}")
    print(f"Loss Function: {args.loss_fn}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.num_epochs}")
    
    print("\nClass-wise Accuracies:")
    for class_name, acc in evaluation_results['class_accuracy'].items():
        print(f"  {class_name}: {acc:.4f}")
    
    print(f"\nPlots generated:")
    print(f"  - training_results_{args.backbone}_{args.optimizer}_{args.loss_fn}.png")
    print(f"  - confusion_matrix_{args.backbone}_{args.optimizer}_{args.loss_fn}.png")
    print(f"  - class_accuracy_{args.backbone}_{args.optimizer}_{args.loss_fn}.png")
    
    print(f"\nTraining completed! Best accuracy: {best_accuracy:.2f}%")

if __name__ == "__main__":
    main() 
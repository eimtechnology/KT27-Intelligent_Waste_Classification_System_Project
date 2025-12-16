"""
CNN Feature Visualization Script
Step-by-step visualization of CNN features with individual image saves
Supports VGG16 and ResNet50 models
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
try:
    from tensorflow.keras.applications import VGG16, ResNet50
    from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
except ImportError:
    # Fallback for Keras 3.x
    from keras.applications import VGG16, ResNet50
    from keras.applications.vgg16 import preprocess_input as vgg_preprocess
    from keras.applications.resnet50 import preprocess_input as resnet_preprocess


def preprocess_image(img_path):
    """
    Load and preprocess image for CNN input.
    
    Args:
        img_path: Path to input image
        
    Returns:
        img_array: Original image array (224x224x3)
        img_batch: Preprocessed batch (1x224x224x3)
    """
    # Load and resize image
    img = Image.open(img_path)
    img = img.resize((224, 224))
    img_array = np.array(img)
    
    # Convert to RGB if needed
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:
        img_array = img_array[:, :, :3]
    
    # Create preprocessed batch (will be model-specific)
    return img_array, img_array.copy()


def extract_layer_features(model, image, layer_name):
    """
    Extract features from a specific layer.
    
    Args:
        model: Keras model
        image: Preprocessed image batch
        layer_name: Name of the layer to extract features from
        
    Returns:
        features: Feature maps from the layer
    """
    # Create a model that outputs the specified layer
    layer_model = keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
    
    # Preprocess based on model type
    if 'vgg' in model.name.lower():
        img_preprocessed = vgg_preprocess(image.copy())
    else:  # ResNet50
        img_preprocessed = resnet_preprocess(image.copy())
    
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    # Extract features
    features = layer_model.predict(img_batch, verbose=0)
    return features[0]  # Remove batch dimension


def plot_feature_grid(features, layer_name, layer_label, save_path):
    """
    Plot 4x4 grid of feature maps and save.
    
    Args:
        features: Feature maps array (H x W x C)
        layer_name: Name of the layer
        layer_label: Label/description for the layer
        save_path: Path to save the image
    """
    num_filters = features.shape[-1]
    num_features_to_show = min(16, num_filters)
    
    # Select evenly spaced feature maps
    indices = np.linspace(0, num_filters - 1, num_features_to_show, dtype=int)
    
    fig, axes = plt.subplots(4, 4, figsize=(12, 8))
    fig.suptitle(f'{layer_label}\n{layer_name} - {features.shape[0]}x{features.shape[1]}x{num_filters}', 
                 fontsize=14, fontweight='bold')
    
    for idx, ax in enumerate(axes.flat):
        if idx < num_features_to_show:
            feature_map = features[:, :, indices[idx]]
            im = ax.imshow(feature_map, cmap='viridis', aspect='auto')
            ax.set_title(f'Filter {indices[idx]}', fontsize=8)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_gradcam(model, image, model_name, output_dir):
    """
    Generate Grad-CAM visualization.
    
    Args:
        model: Keras model
        image: Original image array
        model_name: 'VGG16' or 'ResNet50'
        output_dir: Output directory for saving images
        
    Returns:
        predicted_class_idx: Index of predicted class
        confidence: Confidence score
    """
    # Get the last convolutional layer
    if model_name.lower() == 'vgg16':
        last_conv_layer_name = 'block5_conv3'
    else:  # ResNet50
        last_conv_layer_name = 'conv5_block3_out'
    
    # Preprocess image
    if model_name.lower() == 'vgg16':
        img_preprocessed = vgg_preprocess(image.copy())
    else:  # ResNet50
        img_preprocessed = resnet_preprocess(image.copy())
    
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    # Create gradient model
    grad_model = keras.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_batch)
        class_idx = tf.argmax(predictions[0])
        class_channel = predictions[:, class_idx]
    
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Generate heatmap
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # Resize heatmap to original image size
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_resized = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Get prediction
    preds = model.predict(img_batch, verbose=0)
    # Use ImageNet class names (top 3 classes for waste items)
    try:
        from tensorflow.keras.applications.imagenet_utils import decode_predictions
    except ImportError:
        from keras.applications.imagenet_utils import decode_predictions
    decoded_preds = decode_predictions(preds, top=1)[0]
    predicted_class_name = decoded_preds[0][1]
    confidence = decoded_preds[0][2]
    
    # Save heatmap only
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(heatmap_colored)
    ax.set_title(f'Grad-CAM Heatmap\nPredicted: {predicted_class_name} ({confidence:.2%})', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_gradcam_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save overlay
    overlay = cv2.addWeighted(image.astype(np.uint8), 0.6, heatmap_colored, 0.4, 0)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(overlay)
    ax.set_title(f'Grad-CAM Overlay\nPredicted: {predicted_class_name} ({confidence:.2%})', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '08_gradcam_overlay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return predicted_class_name, confidence


def create_progression(images_list, save_path):
    """
    Create horizontal progression visualization.
    
    Args:
        images_list: List of (image_array, title, is_feature_map) tuples
        save_path: Path to save the progression image
    """
    fig, axes = plt.subplots(1, len(images_list), figsize=(18, 3))
    
    for idx, item in enumerate(images_list):
        if len(item) == 3:
            img, title, is_feature_map = item
        else:
            img, title = item
            is_feature_map = len(img.shape) == 2
        
        # Resize feature maps to same size for display
        if is_feature_map:
            img_resized = cv2.resize(img, (224, 224))
            axes[idx].imshow(img_resized, cmap='viridis', aspect='auto')
        else:
            axes[idx].imshow(img)
        axes[idx].set_title(title, fontsize=10, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle('Feature Progression: Original → Layer 1 → Layer 2 → Layer 3 → Layer 4 → Layer 5', 
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_all_steps(image_path, output_dir, model_name='VGG16'):
    """
    Main function that orchestrates all visualization steps.
    
    Args:
        image_path: Path to input image
        output_dir: Output directory for saving all images
        model_name: 'VGG16' or 'ResNet50'
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading {model_name} model...")
    # Load model
    if model_name.lower() == 'vgg16':
        try:
            model = VGG16(weights='imagenet', include_top=True)
        except Exception as e:
            # Try alternative loading for Keras 3.x
            model = VGG16(weights='imagenet', include_top=True, classifier_activation='softmax')
        layer_mapping = {
            1: ('block1_conv1', 'Layer 1: Edge Detection (224x224x64)'),
            2: ('block2_conv1', 'Layer 2: Texture Analysis (112x112x128)'),
            3: ('block3_conv1', 'Layer 3: Pattern Recognition (56x56x256)'),
            4: ('block4_conv1', 'Layer 4: Shape Features (28x28x512)'),
            5: ('block5_conv1', 'Layer 5: Object-Level Features (14x14x512)')
        }
    else:  # ResNet50
        try:
            model = ResNet50(weights='imagenet', include_top=True)
        except Exception as e:
            # Try alternative loading for Keras 3.x
            model = ResNet50(weights='imagenet', include_top=True, classifier_activation='softmax')
        layer_mapping = {
            1: ('conv1_relu', 'Layer 1: Edge Detection (112x112x64)'),
            2: ('conv2_block3_out', 'Layer 2: Texture Analysis (56x56x256)'),
            3: ('conv3_block4_out', 'Layer 3: Pattern Recognition (28x28x512)'),
            4: ('conv4_block6_out', 'Layer 4: Shape Features (14x14x1024)'),
            5: ('conv5_block3_out', 'Layer 5: Object-Level Features (7x7x2048)')
        }
    
    # 1. PREPROCESSING & SAVE
    print("Preprocessing image...")
    img_array, img_original = preprocess_image(image_path)
    
    print("Saving original input image...")
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(img_array)
    ax.set_title(f'Original Input Image\nDimensions: {img_array.shape[0]}x{img_array.shape[1]}x{img_array.shape[2]}', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_original_input.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. LAYER-BY-LAYER FEATURE EXTRACTION & SAVE
    all_features = []
    progression_images = [(img_array, 'Original')]
    
    for layer_num in range(1, 6):
        layer_name, layer_label = layer_mapping[layer_num]
        print(f"Extracting features from Layer {layer_num} ({layer_name})...")
        
        try:
            features = extract_layer_features(model, img_original, layer_name)
            all_features.append(features)
            
            # Save individual layer features
            output_filename = f'0{layer_num+1}_layer{layer_num}_features.png'
            plot_feature_grid(features, layer_name, layer_label, 
                            os.path.join(output_dir, output_filename))
            
            # Create average feature map for progression
            avg_features = np.mean(features, axis=-1)
            # Normalize for display
            avg_features = (avg_features - avg_features.min()) / (avg_features.max() - avg_features.min() + 1e-8)
            progression_images.append((avg_features, f'Layer {layer_num}'))
            
        except Exception as e:
            print(f"Warning: Could not extract features from {layer_name}: {e}")
            # Create placeholder
            placeholder = np.zeros((56, 56))
            all_features.append(np.zeros((56, 56, 256)))
            progression_images.append((placeholder, f'Layer {layer_num}'))
    
    # 3. ATTENTION/GRAD-CAM VISUALIZATION & SAVE
    print("Generating Grad-CAM visualization...")
    try:
        predicted_class, confidence = generate_gradcam(model, img_original, model_name, output_dir)
        print(f"Predicted class: {predicted_class} (confidence: {confidence:.2%})")
    except Exception as e:
        print(f"Warning: Could not generate Grad-CAM: {e}")
        predicted_class, confidence = "Unknown", 0.0
    
    # 4. COMPARISON VISUALIZATION & SAVE
    print("Creating feature progression...")
    # Convert progression images to displayable format
    progression_display = []
    for idx, (img, title) in enumerate(progression_images):
        if idx == 0:
            # Original image
            progression_display.append((img, title, False))
        else:
            # Feature map
            progression_display.append((img, title, True))
    
    create_progression(progression_display, os.path.join(output_dir, '09_feature_progression.png'))
    
    # 5. SUMMARY FIGURE & SAVE
    print("Creating complete visualization summary...")
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # Load all saved images
    images_to_load = [
        ('01_original_input.png', '1. Original Input'),
        ('02_layer1_features.png', '2. Layer 1: Edge Detection'),
        ('03_layer2_features.png', '3. Layer 2: Texture Analysis'),
        ('04_layer3_features.png', '4. Layer 3: Pattern Recognition'),
        ('05_layer4_features.png', '5. Layer 4: Shape Features'),
        ('06_layer5_features.png', '6. Layer 5: Object-Level Features'),
        ('07_gradcam_heatmap.png', '7. Grad-CAM Heatmap'),
        ('08_gradcam_overlay.png', '8. Grad-CAM Overlay'),
        ('09_feature_progression.png', '9. Feature Progression')
    ]
    
    for idx, (img_file, title) in enumerate(images_to_load):
        row = idx // 3
        col = idx % 3
        ax = fig.add_subplot(gs[row, col])
        
        img_path = os.path.join(output_dir, img_file)
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            ax.imshow(img)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.axis('off')
        else:
            ax.text(0.5, 0.5, f'{img_file}\nnot found', 
                   ha='center', va='center', fontsize=10)
            ax.axis('off')
    
    plt.suptitle(f'Complete CNN Feature Visualization Summary\nModel: {model_name} | Predicted: {predicted_class} ({confidence:.2%})', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(os.path.join(output_dir, '10_complete_visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[SUCCESS] All visualizations saved to: {output_dir}")
    print("\nGenerated files:")
    for i in range(1, 11):
        filenames = [
            '01_original_input.png',
            '02_layer1_features.png',
            '03_layer2_features.png',
            '04_layer3_features.png',
            '05_layer4_features.png',
            '06_layer5_features.png',
            '07_gradcam_heatmap.png',
            '08_gradcam_overlay.png',
            '09_feature_progression.png',
            '10_complete_visualization.png'
        ]
        filepath = os.path.join(output_dir, filenames[i-1])
        if os.path.exists(filepath):
            print(f"  [OK] {filenames[i-1]}")
        else:
            print(f"  [X] {filenames[i-1]} (not found)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CNN Feature Visualization - Step-by-step feature extraction and visualization')
    parser.add_argument('--image', type=str, required=True, 
                       help='Path to input image (waste item: bottle/can/paper)')
    parser.add_argument('--model', type=str, default='VGG16', choices=['VGG16', 'ResNet50', 'vgg16', 'resnet50'],
                       help='Model to use (VGG16 or ResNet50)')
    parser.add_argument('--output', type=str, default='./output', 
                       help='Output directory for saving all images')
    
    args = parser.parse_args()
    
    # Normalize model name
    model_name = args.model.upper() if len(args.model) > 1 else args.model
    
    visualize_all_steps(args.image, args.output, model_name)


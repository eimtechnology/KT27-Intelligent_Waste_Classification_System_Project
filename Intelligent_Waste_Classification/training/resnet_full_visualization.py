"""
ResNet Full Convolutional Layer Visualization Script
展示 ResNet 所有卷积层的特征提取过程
类似于 cnn_feature_visualization.py，但专门针对 ResNet 的所有卷积层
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
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
except ImportError:
    from keras.applications import ResNet50
    from keras.applications.resnet50 import preprocess_input as resnet_preprocess


def preprocess_image(img_path):
    """
    Load and preprocess image for ResNet input.
    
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
    
    return img_array, img_array.copy()


def extract_layer_features(model, image, layer_name):
    """
    Extract features from a specific layer.
    
    Args:
        model: Keras ResNet model
        image: Preprocessed image array
        layer_name: Name of the layer to extract features from
        
    Returns:
        features: Feature maps from the layer
    """
    # Create a model that outputs the specified layer
    try:
        layer_model = keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
    except:
        # Try alternative approach
        layer_output = model.get_layer(layer_name).output
        layer_model = keras.Model(inputs=model.input, outputs=layer_output)
    
    # Preprocess image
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


def generate_gradcam(model, image, output_dir):
    """
    Generate Grad-CAM visualization for ResNet.
    
    Args:
        model: Keras ResNet model
        image: Original image array
        output_dir: Output directory for saving images
        
    Returns:
        predicted_class_name: Name of predicted class
        confidence: Confidence score
    """
    last_conv_layer_name = 'conv5_block3_out'
    
    # Preprocess image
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
    plt.savefig(os.path.join(output_dir, 'gradcam_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save overlay
    overlay = cv2.addWeighted(image.astype(np.uint8), 0.6, heatmap_colored, 0.4, 0)
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(overlay)
    ax.set_title(f'Grad-CAM Overlay\nPredicted: {predicted_class_name} ({confidence:.2%})', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'gradcam_overlay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return predicted_class_name, confidence


def create_progression(images_list, save_path):
    """
    Create horizontal progression visualization.
    
    Args:
        images_list: List of (image_array, title, is_feature_map) tuples
        save_path: Path to save the progression image
    """
    num_images = len(images_list)
    # Adjust figure size based on number of images
    fig_width = min(30, num_images * 2)
    fig, axes = plt.subplots(1, num_images, figsize=(fig_width, 3))
    
    if num_images == 1:
        axes = [axes]
    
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
        axes[idx].set_title(title, fontsize=8, fontweight='bold', rotation=45, ha='right')
        axes[idx].axis('off')
    
    plt.suptitle('ResNet Feature Progression: All Convolutional Layers', 
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def get_resnet_layer_mapping():
    """
    Get mapping of all ResNet50 convolutional block output layers.
    
    Returns:
        layer_mapping: Dictionary mapping layer number to (layer_name, description)
    """
    return {
        1: ('conv1_relu', 'Initial Conv (112x112x64)'),
        2: ('conv2_block1_out', 'Conv2 Block1 (56x56x256)'),
        3: ('conv2_block2_out', 'Conv2 Block2 (56x56x256)'),
        4: ('conv2_block3_out', 'Conv2 Block3 (56x56x256)'),
        5: ('conv3_block1_out', 'Conv3 Block1 (28x28x512)'),
        6: ('conv3_block2_out', 'Conv3 Block2 (28x28x512)'),
        7: ('conv3_block3_out', 'Conv3 Block3 (28x28x512)'),
        8: ('conv3_block4_out', 'Conv3 Block4 (28x28x512)'),
        9: ('conv4_block1_out', 'Conv4 Block1 (14x14x1024)'),
        10: ('conv4_block2_out', 'Conv4 Block2 (14x14x1024)'),
        11: ('conv4_block3_out', 'Conv4 Block3 (14x14x1024)'),
        12: ('conv4_block4_out', 'Conv4 Block4 (14x14x1024)'),
        13: ('conv4_block5_out', 'Conv4 Block5 (14x14x1024)'),
        14: ('conv4_block6_out', 'Conv4 Block6 (14x14x1024)'),
        15: ('conv5_block1_out', 'Conv5 Block1 (7x7x2048)'),
        16: ('conv5_block2_out', 'Conv5 Block2 (7x7x2048)'),
        17: ('conv5_block3_out', 'Conv5 Block3 (7x7x2048)'),
    }


def visualize_resnet_all_layers(image_path, output_dir='./output_resnet'):
    """
    Main function that visualizes all ResNet convolutional layers.
    
    Args:
        image_path: Path to input image
        output_dir: Output directory for saving all images
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading ResNet50 model...")
    # Load model
    try:
        model = ResNet50(weights='imagenet', include_top=True)
    except Exception as e:
        model = ResNet50(weights='imagenet', include_top=True, classifier_activation='softmax')
    
    # Get layer mapping
    layer_mapping = get_resnet_layer_mapping()
    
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
    plt.savefig(os.path.join(output_dir, '00_original_input.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. EXTRACT AND SAVE ALL LAYER FEATURES
    all_features = []
    progression_images = [(img_array, 'Original', False)]
    
    print(f"\nExtracting features from {len(layer_mapping)} convolutional layers...")
    for layer_num in sorted(layer_mapping.keys()):
        layer_name, layer_label = layer_mapping[layer_num]
        print(f"  [{layer_num}/{len(layer_mapping)}] Extracting {layer_name}...")
        
        try:
            features = extract_layer_features(model, img_original, layer_name)
            all_features.append((layer_num, features, layer_name, layer_label))
            
            # Save individual layer features
            output_filename = f'{layer_num:02d}_{layer_name}_features.png'
            plot_feature_grid(features, layer_name, layer_label, 
                            os.path.join(output_dir, output_filename))
            
            # Create average feature map for progression
            avg_features = np.mean(features, axis=-1)
            # Normalize for display
            if avg_features.max() > avg_features.min():
                avg_features = (avg_features - avg_features.min()) / (avg_features.max() - avg_features.min())
            progression_images.append((avg_features, f'L{layer_num}', True))
            
        except Exception as e:
            print(f"    Warning: Could not extract features from {layer_name}: {e}")
            # Create placeholder
            placeholder = np.zeros((56, 56))
            all_features.append((layer_num, np.zeros((56, 56, 256)), layer_name, layer_label))
            progression_images.append((placeholder, f'L{layer_num}', True))
    
    # 3. GENERATE GRAD-CAM
    print("\nGenerating Grad-CAM visualization...")
    try:
        predicted_class, confidence = generate_gradcam(model, img_original, output_dir)
        print(f"Predicted class: {predicted_class} (confidence: {confidence:.2%})")
    except Exception as e:
        print(f"Warning: Could not generate Grad-CAM: {e}")
        predicted_class, confidence = "Unknown", 0.0
    
    # 4. CREATE FEATURE PROGRESSION
    print("\nCreating feature progression visualization...")
    create_progression(progression_images, os.path.join(output_dir, 'feature_progression.png'))
    
    # 5. CREATE SUMMARY VISUALIZATION
    print("Creating complete visualization summary...")
    # Create a grid layout for summary
    num_layers = len(layer_mapping)
    cols = 6
    rows = (num_layers + cols - 1) // cols + 1  # +1 for original and gradcam
    
    fig = plt.figure(figsize=(24, 4 * rows))
    gs = fig.add_gridspec(rows, cols, hspace=0.3, wspace=0.3)
    
    # Add original image
    ax = fig.add_subplot(gs[0, 0])
    img_path = os.path.join(output_dir, '00_original_input.png')
    if os.path.exists(img_path):
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title('Original Input', fontsize=10, fontweight='bold')
        ax.axis('off')
    
    # Add all layer visualizations
    for idx, (layer_num, _, layer_name, layer_label) in enumerate(all_features, start=1):
        row = idx // cols + 1
        col = idx % cols
        ax = fig.add_subplot(gs[row, col])
        
        img_filename = f'{layer_num:02d}_{layer_name}_features.png'
        img_path = os.path.join(output_dir, img_filename)
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            ax.imshow(img)
            ax.set_title(f'{layer_num}. {layer_label.split()[0]}', fontsize=9, fontweight='bold')
            ax.axis('off')
        else:
            ax.text(0.5, 0.5, f'{img_filename}\nnot found', 
                   ha='center', va='center', fontsize=8)
            ax.axis('off')
    
    # Add Grad-CAM visualizations
    if len(all_features) < rows * cols - 2:
        # Add Grad-CAM heatmap
        ax = fig.add_subplot(gs[rows-1, cols-2])
        img_path = os.path.join(output_dir, 'gradcam_heatmap.png')
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            ax.imshow(img)
            ax.set_title('Grad-CAM Heatmap', fontsize=10, fontweight='bold')
            ax.axis('off')
        
        # Add Grad-CAM overlay
        ax = fig.add_subplot(gs[rows-1, cols-1])
        img_path = os.path.join(output_dir, 'gradcam_overlay.png')
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            ax.imshow(img)
            ax.set_title('Grad-CAM Overlay', fontsize=10, fontweight='bold')
            ax.axis('off')
    
    plt.suptitle(f'ResNet50 Complete Feature Visualization\nAll {len(layer_mapping)} Convolutional Layers | Predicted: {predicted_class} ({confidence:.2%})', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(os.path.join(output_dir, 'complete_visualization.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n[SUCCESS] All visualizations saved to: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  [OK] 00_original_input.png")
    for layer_num in sorted(layer_mapping.keys()):
        layer_name, _ = layer_mapping[layer_num]
        filename = f'{layer_num:02d}_{layer_name}_features.png'
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath):
            print(f"  [OK] {filename}")
        else:
            print(f"  [X] {filename} (not found)")
    print(f"  [OK] gradcam_heatmap.png")
    print(f"  [OK] gradcam_overlay.png")
    print(f"  [OK] feature_progression.png")
    print(f"  [OK] complete_visualization.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ResNet Full Convolutional Layer Visualization - 展示所有卷积层的特征提取过程')
    parser.add_argument('--image', type=str, required=True, 
                       help='Path to input image (waste item: bottle/can/paper)')
    parser.add_argument('--output', type=str, default='./output_resnet', 
                       help='Output directory for saving all images')
    
    args = parser.parse_args()
    
    visualize_resnet_all_layers(args.image, args.output)















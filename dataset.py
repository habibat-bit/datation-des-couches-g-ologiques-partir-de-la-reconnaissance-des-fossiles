"""
Dataset Loading and Preprocessing for Fossil Classification
============================================================
Handles data loading, augmentation, and class balancing

Key improvements over original code:
1. Stratified splitting (maintains class proportions)
2. Correct EfficientNet preprocessing (NOT rescale=1./255)
3. On-GPU augmentation for speed
4. Proper class weight calculation
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from collections import Counter

from config import (
    IMG_SIZE, BATCH_SIZE,
    ROTATION_RANGE, ZOOM_RANGE, SHIFT_RANGE, CONTRAST_RANGE
)


def load_dataset(dataset_path, train_split=0.7, val_split=0.15):
    """
    Load all images and create balanced train/val/test splits
    
    WHY NOT flow_from_directory?
    - flow_from_directory doesn't do stratified splitting
    - With imbalanced classes, random split could put all rare samples in one set
    - Manual loading gives us more control
    
    Args:
        dataset_path: Path to folder containing class subfolders
        train_split: Fraction for training (default 70%)
        val_split: Fraction for validation (default 15%)
    
    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
    """
    images = []
    labels = []
    class_names = sorted(os.listdir(dataset_path))
    
    print(f"\n{'='*60}")
    print("LOADING DATASET")
    print(f"{'='*60}")
    print(f"Found {len(class_names)} classes:\n")
    
    # Load all image paths and labels
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(dataset_path, class_name)
        
        # Skip if not a directory
        if not os.path.isdir(class_path):
            continue
            
        class_images = [f for f in os.listdir(class_path) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"  [{class_idx:2d}] {class_name}: {len(class_images)} images")
        
        for img_name in class_images:
            img_path = os.path.join(class_path, img_name)
            images.append(img_path)
            labels.append(class_idx)
    
    # Convert to numpy arrays
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\nTotal images: {len(images)}")
    
    # ==========================================================================
    # STRATIFIED SPLIT
    # ==========================================================================
    # This ensures each split has the same proportion of each class
    # CRITICAL for imbalanced datasets!
    
    # First split: separate training from (validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels,
        test_size=(1 - train_split),
        stratify=labels,  # KEY: maintains class proportions
        random_state=42   # For reproducibility
    )
    
    # Second split: separate validation from test
    val_ratio = val_split / (1 - train_split)  # Adjust ratio for remaining data
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_ratio),
        stratify=y_temp,
        random_state=42
    )
    
    print(f"\nDataset split (stratified):")
    print(f"  Training:   {len(X_train):,} images ({len(X_train)/len(images)*100:.1f}%)")
    print(f"  Validation: {len(X_val):,} images ({len(X_val)/len(images)*100:.1f}%)")
    print(f"  Test:       {len(X_test):,} images ({len(X_test)/len(images)*100:.1f}%)")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names


def calculate_class_weights(labels):
    """
    Calculate weights to handle class imbalance
    
    THE PROBLEM:
    - Globigerinoides_ruber: 5,914 images
    - Ammonites: 200 images
    - Without weights, model learns to always predict "ruber" (most common)
    
    THE SOLUTION:
    - Give higher weight to losses from rare classes
    - Weight = total_samples / (num_classes * class_count)
    - Rare class = high weight = bigger loss = more learning
    
    Args:
        labels: Array of class indices
    
    Returns:
        Dictionary mapping class index to weight
    """
    counter = Counter(labels)
    total = len(labels)
    num_classes = len(counter)
    
    weights = {}
    for class_idx, count in counter.items():
        weights[class_idx] = total / (num_classes * count)
    
    print(f"\n{'='*60}")
    print("CLASS WEIGHTS (higher = rarer class)")
    print(f"{'='*60}")
    
    # Show top 5 highest weighted (rarest) classes
    sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    print("\nRarest classes (highest weights):")
    for idx, weight in sorted_weights[:5]:
        count = counter[idx]
        print(f"  Class {idx:2d}: weight={weight:.3f} ({count} images)")
    
    print("\nMost common classes (lowest weights):")
    for idx, weight in sorted_weights[-3:]:
        count = counter[idx]
        print(f"  Class {idx:2d}: weight={weight:.3f} ({count} images)")
    
    return weights


def create_augmentation_layer():
    """
    Create data augmentation layer using Keras preprocessing layers
    
    WHY AUGMENTATION?
    1. Increases effective dataset size (especially for rare classes)
    2. Prevents overfitting (model sees variations, not memorizes exact images)
    3. Makes model robust to real-world variations
    
    FOSSIL-SPECIFIC AUGMENTATIONS:
    - Rotation: Fossils can be photographed at any angle
    - Flip: No "correct" orientation for fossils
    - Zoom: Different magnifications in microscopy
    - Contrast: Different lighting conditions
    """
    return tf.keras.Sequential([
        # Random rotation (±30% of full rotation ≈ ±108°)
        tf.keras.layers.RandomRotation(ROTATION_RANGE),
        
        # Random horizontal and vertical flip
        # Fossils have no "up" direction
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        
        # Random zoom (80% to 120%)
        # Simulates different magnifications
        tf.keras.layers.RandomZoom(ZOOM_RANGE),
        
        # Random translation (shift by up to 10%)
        # Fossil might not be centered
        tf.keras.layers.RandomTranslation(SHIFT_RANGE, SHIFT_RANGE),
        
        # Random contrast adjustment
        # Different lighting conditions
        tf.keras.layers.RandomContrast(CONTRAST_RANGE),
        
    ], name="data_augmentation")


def create_tf_dataset(image_paths, labels, batch_size=BATCH_SIZE,
                      augment=False, shuffle=True):
    """
    Create efficient TensorFlow data pipeline
    
    WHY tf.data INSTEAD OF ImageDataGenerator?
    1. FASTER: Loads images in parallel while GPU trains
    2. MEMORY EFFICIENT: Doesn't load entire dataset into RAM
    3. GPU AUGMENTATION: Augmentation on GPU is much faster than CPU
    4. PREFETCHING: Prepares next batch while GPU processes current one
    
    Args:
        image_paths: Array of image file paths
        labels: Array of class indices
        batch_size: Number of images per batch
        augment: Whether to apply data augmentation (True for training)
        shuffle: Whether to shuffle data (True for training)
    
    Returns:
        tf.data.Dataset ready for training/evaluation
    """
    
    def load_and_preprocess(image_path, label):
        """
        Load image and apply EfficientNet preprocessing
        
        CRITICAL FIX: Your original code used rescale=1./255
        EfficientNet expects DIFFERENT preprocessing!
        """
        # Read image file from disk
        img = tf.io.read_file(image_path)
        
        # Decode JPEG/PNG to tensor
        img = tf.image.decode_jpeg(img, channels=3)
        
        # Resize to model's expected input size
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        
        # Apply EfficientNet-specific preprocessing
        # This normalizes using ImageNet mean and std
        # DO NOT use rescale=1./255 with EfficientNet!
        img = tf.keras.applications.efficientnet_v2.preprocess_input(img)
        
        return img, label
    
    # Create dataset from paths and labels
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    
    # Shuffle the dataset (important for training)
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(image_paths), 10000),
            reshuffle_each_iteration=True
        )
    
    # Load and preprocess images in parallel
    # AUTOTUNE lets TensorFlow optimize the number of parallel calls
    dataset = dataset.map(
        load_and_preprocess,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Batch the data
    dataset = dataset.batch(batch_size)
    
    # Apply augmentation to batches (only for training)
    if augment:
        augmentation_layer = create_augmentation_layer()
        dataset = dataset.map(
            lambda x, y: (augmentation_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    # Prefetch: Load next batch while GPU processes current one
    # This hides the data loading latency
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def get_dataset_info(class_names, y_train, y_val, y_test):
    """
    Print detailed dataset statistics
    
    Useful for understanding class distribution and potential issues
    """
    print(f"\n{'='*60}")
    print("DATASET STATISTICS")
    print(f"{'='*60}")
    
    train_counter = Counter(y_train)
    val_counter = Counter(y_val)
    test_counter = Counter(y_test)
    
    print(f"\n{'Class':<40} {'Train':>8} {'Val':>8} {'Test':>8}")
    print("-" * 70)
    
    for idx, name in enumerate(class_names):
        print(f"{name:<40} {train_counter.get(idx, 0):>8} "
              f"{val_counter.get(idx, 0):>8} {test_counter.get(idx, 0):>8}")
    
    print("-" * 70)
    print(f"{'TOTAL':<40} {len(y_train):>8} {len(y_val):>8} {len(y_test):>8}")

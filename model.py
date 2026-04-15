"""
Model Architecture for Fossil Classification
=============================================
EfficientNetV2S with custom classification head and progressive unfreezing

Why EfficientNetV2S?
1. State-of-the-art accuracy/speed tradeoff
2. Pretrained on ImageNet (1M+ images, 1000 classes)
3. 'S' (Small) variant is fast to train but still accurate
4. Better than EfficientNetB3 (V2 is newer architecture)
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetV2S

from config import IMG_SIZE, NUM_CLASSES


def create_model(num_classes=NUM_CLASSES, img_size=IMG_SIZE):
    """
    Create EfficientNetV2S model with custom classification head
    
    ARCHITECTURE OVERVIEW:
    
    Input Image (224x224x3)
           │
           ▼
    ┌─────────────────────────────┐
    │   EfficientNetV2S Backbone  │  ← Pretrained on ImageNet
    │   (Feature Extractor)       │    Extracts visual features
    │   Output: (7x7x1280)        │
    └─────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────┐
    │  Global Average Pooling     │  ← Converts (7,7,1280) to (1280,)
    └─────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────┐
    │  Batch Normalization        │  ← Stabilizes training
    └─────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────┐
    │  Dense(512) + ReLU          │  ← Learn fossil-specific patterns
    │  Dropout(0.4)               │  ← Prevent overfitting
    └─────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────┐
    │  Dense(256) + ReLU          │  ← Further abstraction
    │  Dropout(0.3)               │
    └─────────────────────────────┘
           │
           ▼
    ┌─────────────────────────────┐
    │  Dense(22) + Softmax        │  ← Output: probability for each class
    └─────────────────────────────┘
    
    Args:
        num_classes: Number of fossil classes (22)
        img_size: Input image size (224)
    
    Returns:
        model: Complete Keras model
        base_model: Just the EfficientNetV2S backbone (for unfreezing later)
    """
    
    # ==========================================================================
    # LOAD PRETRAINED BACKBONE
    # ==========================================================================
    
    base_model = EfficientNetV2S(
        weights='imagenet',      # Use weights pretrained on ImageNet
        include_top=False,       # Remove the ImageNet classification layers
        input_shape=(img_size, img_size, 3)
    )
    
    # FREEZE the backbone initially
    # WHY? The pretrained weights are valuable!
    # If we train with random gradients from our untrained head,
    # we might destroy these good features.
    base_model.trainable = False
    
    print(f"\nBackbone: EfficientNetV2S")
    print(f"  Total layers: {len(base_model.layers)}")
    print(f"  Trainable: False (frozen for Phase 1)")
    
    # ==========================================================================
    # BUILD CLASSIFICATION HEAD
    # ==========================================================================
    
    # Input layer
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="input_image")
    
    # Pass through backbone (training=False since it's frozen)
    x = base_model(inputs, training=False)
    
    # Global Average Pooling
    # Converts feature maps (7x7x1280) to a single vector (1280,)
    # Each value represents "how much of feature N is in this image"
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    
    # Batch Normalization
    # Normalizes activations to have mean=0, std=1
    # Makes training more stable and faster
    x = layers.BatchNormalization(name="batch_norm")(x)
    
    # First Dense Layer
    # 512 neurons to learn high-level fossil patterns
    x = layers.Dense(512, activation='relu', name="dense_1")(x)
    
    # Dropout for regularization
    # Randomly sets 40% of neurons to 0 during training
    # Prevents overfitting by forcing redundancy
    x = layers.Dropout(0.4, name="dropout_1")(x)
    
    # Second Dense Layer
    # Further compress features
    x = layers.Dense(256, activation='relu', name="dense_2")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    
    # Output Layer
    # 22 neurons (one per class) with softmax activation
    # Softmax ensures outputs sum to 1 (probabilities)
    outputs = layers.Dense(
        num_classes, 
        activation='softmax',
        dtype='float32',  # Keep output as float32 for numerical stability
        name="predictions"
    )(x)
    
    # Create the complete model
    model = Model(inputs=inputs, outputs=outputs, name="fossil_classifier")
    
    return model, base_model


def unfreeze_model(base_model, num_layers_to_unfreeze):
    """
    Progressively unfreeze backbone layers for fine-tuning
    
    WHY PROGRESSIVE UNFREEZING?
    
    EfficientNet layers from early to late:
    - Early layers: Generic features (edges, textures, colors)
      → These work well for ANY image, no need to change
    - Late layers: Specific features (shapes, patterns)
      → These need to adapt to fossil-specific features
    
    STRATEGY:
    - Phase 1: Keep everything frozen, train only head
    - Phase 2: Unfreeze top N layers (high-level features)
    - Phase 3: Unfreeze everything (careful, use low LR!)
    
    Args:
        base_model: The EfficientNetV2S backbone
        num_layers_to_unfreeze: How many layers to make trainable
    """
    
    # Make the base model trainable
    base_model.trainable = True
    
    total_layers = len(base_model.layers)
    freeze_until = total_layers - num_layers_to_unfreeze
    
    # Freeze early layers, unfreeze later layers
    for i, layer in enumerate(base_model.layers):
        if i < freeze_until:
            layer.trainable = False
        else:
            layer.trainable = True
    
    # Count and report
    trainable = sum(1 for layer in base_model.layers if layer.trainable)
    frozen = total_layers - trainable
    
    print(f"\n{'='*60}")
    print("UNFREEZING BACKBONE LAYERS")
    print(f"{'='*60}")
    print(f"  Total layers: {total_layers}")
    print(f"  Frozen layers: {frozen}")
    print(f"  Trainable layers: {trainable}")


def print_model_summary(model, base_model):
    """
    Print a clean summary of the model architecture
    """
    print(f"\n{'='*60}")
    print("MODEL SUMMARY")
    print(f"{'='*60}")
    
    # Count parameters
    total_params = model.count_params()
    trainable_params = sum(
        tf.keras.backend.count_params(w) 
        for w in model.trainable_weights
    )
    non_trainable = total_params - trainable_params
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {non_trainable:,}")
    
    print(f"\nModel structure:")
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    
    # Print layer summary
    print(f"\nCustom head layers:")
    for layer in model.layers:
        if layer.name != "efficientnetv2-s":
            trainable_status = "trainable" if layer.trainable else "frozen"
            try:
                shape = layer.output_shape
                print(f"  {layer.name}: {shape} ({trainable_status})")
            except AttributeError:
                print(f"  {layer.name}: ({trainable_status})")

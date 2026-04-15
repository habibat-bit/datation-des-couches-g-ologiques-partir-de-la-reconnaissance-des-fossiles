"""
Configuration file for Fossil Classification Project
=====================================================
All settings in one place - modify these values to experiment

Author: Fossil Detection Project
"""

import os

# =============================================================================
# PATH SETTINGS
# =============================================================================

# Path to your dataset folder containing class subfolders
DATASET_PATH = r"C:\Users\Habiba\Downloads\projet geologie-20260414T155132Z-3-001\projet geologie\fossils_data_set"

# Output directory for saved models, logs, etc.
OUTPUT_DIR = r"C:\Users\Habiba\Downloads\projet geologie-20260414T155132Z-3-001\projet geologie\output"

# =============================================================================
# MODEL SETTINGS
# =============================================================================

# Image size: 224x224 is optimal for EfficientNetV2
# Larger sizes = better accuracy but slower training & more memory
IMG_SIZE = 224

# Number of fossil classes in your dataset
NUM_CLASSES = 22

# Batch size: 16 is safe for 8GB VRAM with EfficientNetV2S
# - Reduce to 8 if you get CUDA out-of-memory errors
# - Increase to 32 if you have 12GB+ VRAM
BATCH_SIZE = 8  # Reduced for CPU training

# =============================================================================
# TRAINING SETTINGS - Progressive Training Strategy
# =============================================================================

# Phase 1: Train only classification head (backbone frozen)
# - Fast warm-up to get reasonable initial weights
# - Higher learning rate OK since we're not touching pretrained weights
PHASE1_EPOCHS = 3  # Reduced for CPU training (increase for better results)
PHASE1_LR = 1e-3

# Phase 2: Unfreeze top layers of backbone
# - Start adapting high-level features to fossils
# - Lower LR to avoid destroying pretrained weights
PHASE2_EPOCHS = 5  # Reduced for CPU training (increase for better results)
PHASE2_LR = 1e-4
PHASE2_UNFREEZE_LAYERS = 50  # Number of top layers to unfreeze

# Phase 3: Fine-tune entire model
# - Final refinement of all weights
# - Very low LR for careful adjustment
PHASE3_EPOCHS = 3  # Reduced for CPU training (increase for better results)
PHASE3_LR = 1e-5

# =============================================================================
# DATA SPLIT RATIOS
# =============================================================================

TRAIN_SPLIT = 0.70   # 70% for training
VAL_SPLIT = 0.15     # 15% for validation  
TEST_SPLIT = 0.15    # 15% for final testing

# =============================================================================
# AUGMENTATION SETTINGS
# =============================================================================

# Rotation range (0.3 = ±30% of 360°, so about ±108°)
ROTATION_RANGE = 0.3

# Zoom range (0.2 = 80% to 120% zoom)
ZOOM_RANGE = 0.2

# Translation/shift range (0.1 = 10% of image size)
SHIFT_RANGE = 0.1

# Contrast variation (0.2 = ±20% contrast)
CONTRAST_RANGE = 0.2

# =============================================================================
# CALLBACK SETTINGS
# =============================================================================

# Early stopping patience: stop if no improvement for N epochs
EARLY_STOPPING_PATIENCE = 5

# Learning rate reduction patience: reduce LR if no improvement for N epochs
LR_REDUCTION_PATIENCE = 3
LR_REDUCTION_FACTOR = 0.5  # Multiply LR by this factor
MIN_LR = 1e-7

# =============================================================================
# PREDICTION SETTINGS
# =============================================================================

# Minimum confidence threshold for predictions
# Predictions below this are marked as "uncertain"
CONFIDENCE_THRESHOLD = 0.6

# =============================================================================
# MIXED PRECISION
# =============================================================================

# Enable mixed precision training (float16) for faster training on RTX GPUs
# Set to False for CPU training or if you encounter numerical instability
USE_MIXED_PRECISION = False  # Disabled for CPU/Windows compatibility

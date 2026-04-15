"""
Main Training Script for Fossil Classification
===============================================
3-Phase Progressive Training Strategy

Usage:
    python train.py

Training will take approximately 1.5-2 hours on RTX 3060/3070.

The script automatically:
1. Loads and splits data (stratified)
2. Calculates class weights for imbalanced data
3. Trains in 3 phases with progressive unfreezing
4. Saves the best model based on validation accuracy
5. Evaluates on test set and prints final metrics
"""

import os
import sys
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    TensorBoard,
    Callback
)
from datetime import datetime

# Import our modules
from config import (
    DATASET_PATH, OUTPUT_DIR, IMG_SIZE, NUM_CLASSES, BATCH_SIZE,
    PHASE1_EPOCHS, PHASE1_LR,
    PHASE2_EPOCHS, PHASE2_LR, PHASE2_UNFREEZE_LAYERS,
    PHASE3_EPOCHS, PHASE3_LR,
    TRAIN_SPLIT, VAL_SPLIT,
    EARLY_STOPPING_PATIENCE, LR_REDUCTION_PATIENCE, LR_REDUCTION_FACTOR, MIN_LR,
    USE_MIXED_PRECISION
)
from dataset import (
    load_dataset, 
    calculate_class_weights, 
    create_tf_dataset,
    get_dataset_info
)
from model import create_model, unfreeze_model, print_model_summary


class TrainingProgressCallback(Callback):
    """
    Custom callback to display training progress clearly
    """
    def __init__(self, phase_name, total_epochs):
        super().__init__()
        self.phase_name = phase_name
        self.total_epochs = total_epochs
        self.start_time = None
    
    def on_train_begin(self, logs=None):
        self.start_time = datetime.now()
        print(f"\n{'='*60}")
        print(f"STARTING {self.phase_name}")
        print(f"{'='*60}")
    
    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get('accuracy', 0) * 100
        val_acc = logs.get('val_accuracy', 0) * 100
        loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)
        lr = self.model.optimizer.learning_rate.numpy()
        
        print(f"  Epoch {epoch+1}/{self.total_epochs} - "
              f"acc: {acc:.1f}% - val_acc: {val_acc:.1f}% - "
              f"loss: {loss:.4f} - val_loss: {val_loss:.4f} - "
              f"lr: {lr:.2e}")
    
    def on_train_end(self, logs=None):
        duration = datetime.now() - self.start_time
        print(f"\n{self.phase_name} completed in {duration}")


def check_gpu():
    """
    Check for available GPU and configure memory growth
    """
    print(f"\n{'='*60}")
    print("GPU CONFIGURATION")
    print(f"{'='*60}")
    
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        print(f"\nFound {len(gpus)} GPU(s):")
        for gpu in gpus:
            print(f"  - {gpu.name}")
        
        # Enable memory growth to avoid allocating all GPU memory at once
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("\nMemory growth enabled (prevents OOM errors)")
        except RuntimeError as e:
            print(f"Could not set memory growth: {e}")
        
        return True
    else:
        print("\nNo GPU found! Training will be slow on CPU.")
        print("Make sure CUDA and cuDNN are properly installed.")
        return False


def setup_mixed_precision():
    """
    Enable mixed precision training for faster computation on RTX GPUs
    
    WHAT IS MIXED PRECISION?
    - Uses float16 for most computations (2x faster on RTX Tensor Cores)
    - Keeps float32 for precision-sensitive operations (loss, softmax)
    - Can give 1.5-2x speedup with minimal accuracy loss
    """
    if USE_MIXED_PRECISION:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print(f"\nMixed precision enabled: {policy.name}")
        print("  Compute dtype: float16 (fast)")
        print("  Variable dtype: float32 (precise)")
    else:
        print("\nMixed precision disabled (using float32)")


def create_callbacks(phase_name, total_epochs):
    """
    Create training callbacks for monitoring and optimization
    """
    # Sanitize phase name for Windows filesystem (no colons allowed)
    safe_phase_name = phase_name.lower().replace(' ', '_').replace(':', '')
    
    return [
        # Custom progress display
        TrainingProgressCallback(phase_name, total_epochs),
        
        # Early stopping: stop if validation accuracy doesn't improve
        EarlyStopping(
            monitor='val_accuracy',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,  # Go back to best weights
            verbose=1,
            mode='max'
        ),
        
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=LR_REDUCTION_FACTOR,  # Multiply LR by 0.5
            patience=LR_REDUCTION_PATIENCE,
            min_lr=MIN_LR,
            verbose=1
        ),
        
        # Save best model checkpoint
        ModelCheckpoint(
            os.path.join(OUTPUT_DIR, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        
        # TensorBoard logging (view with: tensorboard --logdir output/logs)
        TensorBoard(
            log_dir=os.path.join(OUTPUT_DIR, 'logs', safe_phase_name),
            histogram_freq=0,  # Set to 1 for weight histograms (slower)
            write_graph=True,
            update_freq='epoch'
        )
    ]


def train_phase(model, train_dataset, val_dataset, class_weights,
                phase_name, epochs, learning_rate):
    """
    Train the model for one phase
    
    Args:
        model: Keras model to train
        train_dataset: Training data
        val_dataset: Validation data
        class_weights: Dictionary of class weights
        phase_name: Name for logging
        epochs: Number of epochs
        learning_rate: Learning rate for this phase
    
    Returns:
        training history
    """
    
    # Compile model with new learning rate
    # We must recompile after changing trainable status of layers
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',  # Works with integer labels
        metrics=['accuracy']
    )
    
    # Create callbacks for this phase
    callbacks = create_callbacks(phase_name, epochs)
    
    # Train
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0  # We use custom callback for progress
    )
    
    return history


def evaluate_model(model, test_dataset, class_names):
    """
    Evaluate the model on test set and print detailed metrics
    """
    print(f"\n{'='*60}")
    print("FINAL EVALUATION ON TEST SET")
    print(f"{'='*60}")
    
    # Overall metrics
    test_loss, test_acc = model.evaluate(test_dataset, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    
    # Per-class predictions
    print("\nGenerating detailed predictions...")
    
    # Get predictions
    y_pred_probs = model.predict(test_dataset, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Get true labels
    y_true = np.concatenate([y for x, y in test_dataset], axis=0)
    
    # Per-class accuracy
    print(f"\n{'Class':<40} {'Accuracy':>10} {'Support':>10}")
    print("-" * 62)
    
    for idx, name in enumerate(class_names):
        mask = y_true == idx
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == idx).mean() * 100
            support = mask.sum()
            print(f"{name:<40} {class_acc:>9.1f}% {support:>10}")
    
    return test_acc, y_pred, y_true


def save_training_results(class_names, history_all, test_acc):
    """
    Save class names and training results for later use
    """
    # Save class names
    class_names_path = os.path.join(OUTPUT_DIR, 'class_names.json')
    with open(class_names_path, 'w') as f:
        json.dump(class_names, f, indent=2)
    print(f"\nClass names saved to: {class_names_path}")
    
    # Save training history
    history_path = os.path.join(OUTPUT_DIR, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump({
            'test_accuracy': float(test_acc),
            'phases': history_all
        }, f, indent=2)
    print(f"Training history saved to: {history_path}")


def main():
    """
    Main training function
    """
    parser = argparse.ArgumentParser(description="Train fossil classifier")
    parser.add_argument(
        "--resume-phase3",
        action="store_true",
        help="Skip phases 1/2 and continue from output/best_model.keras with phase 3 only"
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("   FOSSIL CLASSIFICATION TRAINING")
    print("   EfficientNetV2S with Progressive Fine-tuning")
    print("="*60)
    
    # =========================================================================
    # SETUP
    # =========================================================================
    
    # Check GPU availability
    has_gpu = check_gpu()
    if not has_gpu:
        print("\nNote: Training on CPU. This will take longer but will work.")
        print("For faster training, consider using Google Colab or WSL2 with GPU.")
        print("\nContinuing with CPU training...")
    
    # Enable mixed precision
    setup_mixed_precision()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'logs'), exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    
    # =========================================================================
    # LOAD DATA
    # =========================================================================
    
    # Load and split dataset
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = \
        load_dataset(DATASET_PATH, TRAIN_SPLIT, VAL_SPLIT)
    
    # Print detailed statistics
    get_dataset_info(class_names, y_train, y_val, y_test)
    
    # Calculate class weights for imbalanced data
    class_weights = calculate_class_weights(y_train)
    
    # Create TensorFlow datasets
    print(f"\n{'='*60}")
    print("CREATING DATA PIPELINES")
    print(f"{'='*60}")
    
    train_dataset = create_tf_dataset(
        X_train, y_train, BATCH_SIZE,
        augment=True,   # Apply augmentation to training data
        shuffle=True
    )
    print(f"  Training dataset: {len(X_train)} images, batch_size={BATCH_SIZE}")
    
    val_dataset = create_tf_dataset(
        X_val, y_val, BATCH_SIZE,
        augment=False,  # No augmentation for validation
        shuffle=False
    )
    print(f"  Validation dataset: {len(X_val)} images")
    
    test_dataset = create_tf_dataset(
        X_test, y_test, BATCH_SIZE,
        augment=False,
        shuffle=False
    )
    print(f"  Test dataset: {len(X_test)} images")
    
    # =========================================================================
    # CREATE MODEL
    # =========================================================================
    
    print(f"\n{'='*60}")
    print("CREATING MODEL")
    print(f"{'='*60}")
    
    model, base_model = create_model(NUM_CLASSES, IMG_SIZE)
    print_model_summary(model, base_model)

    if args.resume_phase3:
        best_model_path = os.path.join(OUTPUT_DIR, 'best_model.keras')
        if not os.path.exists(best_model_path):
            raise FileNotFoundError(
                f"Cannot resume phase 3: checkpoint not found at {best_model_path}"
            )

        print(f"\nResuming from checkpoint: {best_model_path}")
        model = tf.keras.models.load_model(best_model_path)

        # Ensure all layers are trainable for full fine-tuning phase
        model.trainable = True
    
    # Store history from all phases
    history_all = {}
    
    if not args.resume_phase3:
        # =========================================================================
        # PHASE 1: Train classification head only
        # =========================================================================
        # The backbone is frozen, only the custom head learns
        # This creates good initial weights for the head

        history1 = train_phase(
            model, train_dataset, val_dataset, class_weights,
            phase_name="PHASE 1: Training Classification Head",
            epochs=PHASE1_EPOCHS,
            learning_rate=PHASE1_LR
        )
        history_all['phase1'] = {
            'accuracy': [float(x) for x in history1.history['accuracy']],
            'val_accuracy': [float(x) for x in history1.history['val_accuracy']]
        }

        # =========================================================================
        # PHASE 2: Unfreeze top layers
        # =========================================================================
        # Now unfreeze the top layers of the backbone
        # These learn high-level features that need adaptation to fossils

        unfreeze_model(base_model, PHASE2_UNFREEZE_LAYERS)

        history2 = train_phase(
            model, train_dataset, val_dataset, class_weights,
            phase_name="PHASE 2: Fine-tuning Top Layers",
            epochs=PHASE2_EPOCHS,
            learning_rate=PHASE2_LR
        )
        history_all['phase2'] = {
            'accuracy': [float(x) for x in history2.history['accuracy']],
            'val_accuracy': [float(x) for x in history2.history['val_accuracy']]
        }
    
    # =========================================================================
    # PHASE 3: Fine-tune entire model
    # =========================================================================
    # Unfreeze everything for final refinement
    # Use very low learning rate to avoid destroying good weights
    
    model.trainable = True  # Unfreeze all layers
    print("\nAll model layers now trainable")
    
    history3 = train_phase(
        model, train_dataset, val_dataset, class_weights,
        phase_name="PHASE 3: Full Fine-tuning",
        epochs=PHASE3_EPOCHS,
        learning_rate=PHASE3_LR
    )
    history_all['phase3'] = {
        'accuracy': [float(x) for x in history3.history['accuracy']],
        'val_accuracy': [float(x) for x in history3.history['val_accuracy']]
    }
    
    # =========================================================================
    # EVALUATION
    # =========================================================================
    
    # Load best model (saved by ModelCheckpoint)
    best_model_path = os.path.join(OUTPUT_DIR, 'best_model.keras')
    if os.path.exists(best_model_path):
        print(f"\nLoading best model from: {best_model_path}")
        model = tf.keras.models.load_model(best_model_path)
    
    # Evaluate on test set
    test_acc, y_pred, y_true = evaluate_model(model, test_dataset, class_names)
    
    # Save results
    save_training_results(class_names, history_all, test_acc)
    
    # =========================================================================
    # DONE
    # =========================================================================
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")
    print(f"\nFiles saved in: {OUTPUT_DIR}")
    print(f"  - best_model.keras (trained model)")
    print(f"  - class_names.json (class mapping)")
    print(f"  - training_history.json (training metrics)")
    print(f"  - logs/ (TensorBoard logs)")
    print(f"\nTo view training curves, run:")
    print(f"  tensorboard --logdir {os.path.join(OUTPUT_DIR, 'logs')}")
    print(f"\nTo use the model for predictions, run:")
    print(f"  python predict.py <image_path>")


if __name__ == "__main__":
    main()

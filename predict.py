"""
Prediction and Geological Dating Script
=======================================
Use the trained model to:
1. Classify fossil images
2. Estimate geological age from multiple fossils

Usage:
    # Single image prediction
    python predict.py path/to/fossil.jpg
    
    # Multiple images (for age estimation)
    python predict.py image1.jpg image2.jpg image3.jpg
    
    # Interactive mode
    python predict.py --interactive
"""

import os
import sys
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

from config import OUTPUT_DIR, IMG_SIZE, CONFIDENCE_THRESHOLD


# =============================================================================
# GEOLOGICAL AGE DATA
# =============================================================================
# Age ranges in millions of years ago (Ma)
# Format: "Species_name": (first_appearance, last_appearance)
# last_appearance = 0 means the species is still alive today

FOSSIL_AGE_RANGES = {
    # Foraminifera (microfossils) - mostly Quaternary to Neogene
    "Turborotalita_quinqueloba": (2.58, 0),      # Quaternary - Present
    "Pulleniatina_obliquiloculata": (1.8, 0),   # Quaternary - Present
    "Orbulina_universa": (15.1, 0),              # Middle Miocene - Present
    "Neogloboquadrina_pachyderma": (4.5, 0),    # Pliocene - Present
    "Neogloboquadrina_dutertrei": (5.33, 0),    # Pliocene - Present
    "Neogloboquadrina_incompta": (4.5, 0),      # Pliocene - Present
    "Globorotalia_inflata": (3.6, 0),           # Pliocene - Present
    "Globorotalia_truncatulinoides": (2.58, 0), # Quaternary - Present
    "Globorotalia_scitula": (23.0, 0),          # Oligocene - Present
    "Globorotalia_menardii": (12.7, 0),         # Middle Miocene - Present
    "Globigerinoides_ruber": (5.33, 0),         # Pliocene - Present
    "Globigerinoides_sacculifer": (19.0, 0),    # Early Miocene - Present
    "Globigerinita_glutinata": (15.0, 0),       # Middle Miocene - Present
    "Globigerinoides_conglobatus": (6.0, 0),    # Late Miocene - Present
    "Globigerinella_siphonifera": (11.6, 0),    # Middle Miocene - Present
    "Globigerina_falconensis": (11.6, 0),       # Middle Miocene - Present
    "Globigerina_bulloides": (16.0, 0),         # Early Miocene - Present
    
    # Macro fossils - older geological periods
    "Belemnites": (201.3, 66.0),    # Jurassic - End Cretaceous (extinct)
    "Ammonites": (409.0, 66.0),     # Devonian - End Cretaceous (extinct)
    "Corals": (485.0, 0),           # Ordovician - Present
    "Crinoids": (485.0, 0),         # Ordovician - Present
    "Trilobites": (521.0, 252.0),   # Cambrian - End Permian (extinct)
}

# Geological time scale reference
GEOLOGICAL_PERIODS = [
    (541.0, 485.4, "Cambrian"),
    (485.4, 443.8, "Ordovician"),
    (443.8, 419.2, "Silurian"),
    (419.2, 358.9, "Devonian"),
    (358.9, 298.9, "Carboniferous"),
    (298.9, 252.2, "Permian"),
    (252.2, 201.3, "Triassic"),
    (201.3, 145.0, "Jurassic"),
    (145.0, 66.0, "Cretaceous"),
    (66.0, 23.03, "Paleogene"),
    (23.03, 2.58, "Neogene"),
    (2.58, 0, "Quaternary"),
]


def get_geological_period(age_ma):
    """Convert age in Ma to geological period name"""
    for start, end, name in GEOLOGICAL_PERIODS:
        if end <= age_ma <= start:
            return name
    return "Unknown"


def load_model_and_classes():
    """
    Load the trained model and class names
    
    Returns:
        model: Trained Keras model
        class_names: List of class names in order
    """
    model_path = os.path.join(OUTPUT_DIR, 'best_model.keras')
    classes_path = os.path.join(OUTPUT_DIR, 'class_names.json')
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print("Please run train.py first to train the model.")
        sys.exit(1)
    
    if not os.path.exists(classes_path):
        print(f"ERROR: Class names not found at {classes_path}")
        sys.exit(1)
    
    # Load model
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # Load class names
    with open(classes_path, 'r') as f:
        class_names = json.load(f)
    
    print(f"Model loaded successfully. {len(class_names)} classes.")
    
    return model, class_names


def preprocess_image(image_path, img_size=IMG_SIZE):
    """
    Load and preprocess an image for prediction
    
    IMPORTANT: Must use same preprocessing as training!
    """
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found: {image_path}")
        return None
    
    # Load image
    img = tf.io.read_file(image_path)
    
    # Decode based on file extension
    if image_path.lower().endswith('.png'):
        img = tf.image.decode_png(img, channels=3)
    else:
        img = tf.image.decode_jpeg(img, channels=3)
    
    # Resize to model's expected input size
    img = tf.image.resize(img, [img_size, img_size])
    
    # Apply EfficientNet preprocessing
    # CRITICAL: This must match training preprocessing!
    img = preprocess_input(img)
    
    # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    img = tf.expand_dims(img, 0)
    
    return img


def predict_single_image(model, class_names, image_path, threshold=CONFIDENCE_THRESHOLD):
    """
    Predict fossil species from a single image
    
    Args:
        model: Trained model
        class_names: List of class names
        image_path: Path to image file
        threshold: Minimum confidence to accept prediction
    
    Returns:
        species: Predicted species name (or None if uncertain)
        confidence: Prediction confidence (0-1)
        all_predictions: Dict of all class probabilities
    """
    # Preprocess image
    img = preprocess_image(image_path)
    if img is None:
        return None, 0, {}
    
    # Get prediction
    predictions = model.predict(img, verbose=0)
    
    # Get top prediction
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    species = class_names[class_idx]
    
    # Get all predictions sorted by confidence
    all_predictions = {
        class_names[i]: float(predictions[0][i])
        for i in range(len(class_names))
    }
    all_predictions = dict(sorted(
        all_predictions.items(), 
        key=lambda x: x[1], 
        reverse=True
    ))
    
    return species, confidence, all_predictions


def predict_multiple_images(model, class_names, image_paths, threshold=CONFIDENCE_THRESHOLD):
    """
    Predict species for multiple images and collect results
    
    Args:
        model: Trained model
        class_names: List of class names
        image_paths: List of image file paths
        threshold: Minimum confidence threshold
    
    Returns:
        List of (species, confidence) tuples for confident predictions
    """
    print(f"\n{'='*60}")
    print("FOSSIL IDENTIFICATION")
    print(f"{'='*60}")
    
    detected_species = []
    
    for i, path in enumerate(image_paths, 1):
        print(f"\n[{i}/{len(image_paths)}] {os.path.basename(path)}")
        
        species, confidence, all_preds = predict_single_image(
            model, class_names, path, threshold
        )
        
        if species is None:
            continue
        
        # Display result
        if confidence >= threshold:
            print(f"  [OK] {species}")
            print(f"    Confidence: {confidence*100:.1f}%")
            detected_species.append((species, confidence))
            
            # Show age range if available
            if species in FOSSIL_AGE_RANGES:
                first, last = FOSSIL_AGE_RANGES[species]
                period = get_geological_period(first)
                print(f"    Age range: {first} - {last} Ma ({period})")
        else:
            print(f"  ? Uncertain prediction")
            print(f"    Best guess: {species} ({confidence*100:.1f}%)")
            print(f"    Below threshold of {threshold*100:.0f}%")
            
            # Show top 3 alternatives
            print("    Top alternatives:")
            for name, prob in list(all_preds.items())[:3]:
                print(f"      - {name}: {prob*100:.1f}%")
    
    return detected_species


def estimate_layer_age(detected_species):
    """
    Estimate geological age from multiple fossil species
    
    BIOSTRATIGRAPHY PRINCIPLE:
    -------------------------
    If multiple fossils are found together in the same sediment layer,
    that layer must have formed during a time when ALL those species existed.
    
    We find the INTERSECTION of their age ranges:
    - Oldest possible = minimum of all "first appearances"
    - Youngest possible = maximum of all "last appearances"
    
    Args:
        detected_species: List of (species_name, confidence) tuples
    
    Returns:
        (oldest_age, youngest_age) in Ma, or None if invalid
    """
    print(f"\n{'='*60}")
    print("GEOLOGICAL AGE ESTIMATION")
    print(f"{'='*60}")
    
    if not detected_species:
        print("\nNo fossils detected with sufficient confidence.")
        print("Cannot estimate age.")
        return None
    
    # Extract species names
    species_names = [s[0] for s in detected_species]
    
    print(f"\nDetected fossils ({len(species_names)}):")
    for species, conf in detected_species:
        print(f"  - {species} ({conf*100:.1f}%)")
    
    # Get age ranges
    ranges = []
    for species in species_names:
        if species in FOSSIL_AGE_RANGES:
            ranges.append(FOSSIL_AGE_RANGES[species])
        else:
            print(f"\nWarning: No age data for {species}")
    
    if not ranges:
        print("\nNo age data available for detected fossils.")
        return None
    
    # Calculate intersection
    # oldest_possible = when the youngest species first appeared
    oldest_possible = min(r[0] for r in ranges)
    
    # youngest_possible = when the first species went extinct (or 0 if all still alive)
    youngest_possible = max(r[1] for r in ranges)
    
    print(f"\n{'Age Range Analysis':}")
    print("-" * 40)
    
    for species in species_names:
        if species in FOSSIL_AGE_RANGES:
            first, last = FOSSIL_AGE_RANGES[species]
            status = "extant" if last == 0 else f"extinct {last} Ma"
            print(f"  {species[:30]:<30} {first:>6.1f} - {last:>5.1f} Ma ({status})")
    
    print("-" * 40)
    
    # Check validity
    if oldest_possible >= youngest_possible:
        # Valid association
        oldest_period = get_geological_period(oldest_possible)
        youngest_period = get_geological_period(youngest_possible)
        
        print(f"\n[OK] VALID fossil association")
        print(f"\n  Estimated layer age: {oldest_possible:.1f} - {youngest_possible:.1f} Ma")
        print(f"  Geological period: {oldest_period}", end="")
        if oldest_period != youngest_period:
            print(f" to {youngest_period}")
        else:
            print()
        
        # Additional context
        if youngest_possible == 0:
            print(f"\n  Note: All detected species are still alive today,")
            print(f"        so the layer could be as young as the present.")
        
        return (oldest_possible, youngest_possible)
    
    else:
        # Invalid association - these fossils cannot coexist
        print(f"\n[X] IMPOSSIBLE fossil association!")
        print(f"\n  There is no time period when all these fossils coexisted.")
        print(f"\n  Possible explanations:")
        print(f"    1. Reworking: Older fossils eroded and redeposited in younger layers")
        print(f"    2. Misidentification: Some fossils may be incorrectly classified")
        print(f"    3. Contamination: Samples mixed during collection")
        
        return None


def interactive_mode(model, class_names):
    """
    Interactive mode for continuous predictions
    """
    print(f"\n{'='*60}")
    print("INTERACTIVE MODE")
    print(f"{'='*60}")
    print("\nEnter image paths to classify fossils.")
    print("Commands:")
    print("  - Enter path(s) to image(s) separated by spaces")
    print("  - Type 'age' to estimate layer age from previous detections")
    print("  - Type 'clear' to clear detected fossils")
    print("  - Type 'quit' or 'exit' to stop")
    
    all_detected = []
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'age':
                estimate_layer_age(all_detected)
                continue
            
            if user_input.lower() == 'clear':
                all_detected = []
                print("Cleared all detected fossils.")
                continue
            
            # Treat as image path(s)
            paths = user_input.split()
            detected = predict_multiple_images(model, class_names, paths)
            all_detected.extend(detected)
            
            print(f"\nTotal fossils detected in session: {len(all_detected)}")
            print("Type 'age' to estimate geological age.")
            
        except KeyboardInterrupt:
            print("\nInterrupted. Goodbye!")
            break


def main():
    """
    Main function with argument parsing
    """
    parser = argparse.ArgumentParser(
        description="Fossil Classification and Geological Dating",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py fossil.jpg
  python predict.py img1.jpg img2.jpg img3.jpg
  python predict.py --interactive
  python predict.py --threshold 0.8 fossil.jpg
        """
    )
    
    parser.add_argument(
        'images', 
        nargs='*',
        help='Path(s) to fossil image(s)'
    )
    
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--threshold', '-t',
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f'Confidence threshold (default: {CONFIDENCE_THRESHOLD})'
    )
    
    parser.add_argument(
        '--no-age',
        action='store_true',
        help='Skip age estimation'
    )
    
    args = parser.parse_args()
    
    # Load model
    model, class_names = load_model_and_classes()
    
    # Interactive mode
    if args.interactive:
        interactive_mode(model, class_names)
        return
    
    # Check if images provided
    if not args.images:
        parser.print_help()
        print("\nError: No images provided. Use --interactive for interactive mode.")
        return
    
    # Predict
    detected = predict_multiple_images(
        model, class_names, args.images, args.threshold
    )
    
    # Estimate age
    if not args.no_age and len(detected) > 0:
        estimate_layer_age(detected)


if __name__ == "__main__":
    main()

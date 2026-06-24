"""
Predict F1 car team from a single image
"""

import cv2
import numpy as np
import pickle
import argparse
from config import MODELS_DIR, IMG_SIZE, TEAMS


def predict_image(image_path, model_type='svm'):
    """
    Predict the F1 team from an image
    
    Args:
        image_path: Path to the image file
        model_type: 'svm' or 'rf' (random forest)
    """
    
    print("="*60)
    print("F1 CAR CLASSIFICATION - PREDICTION")
    print("="*60)
    
    # Load image
    print(f"\n1. Loading image: {image_path}")
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    # Preprocess image
    print("2. Preprocessing image...")
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Load feature extractor
    print("3. Loading feature extractor...")
    with open(f"{MODELS_DIR}/feature_extractor.pkl", 'rb') as f:
        extractor = pickle.load(f)
    
    # Extract features
    print("4. Extracting features...")
    features = extractor.extract_features(img)
    features = features.reshape(1, -1)  # Reshape for single prediction
    
    # Load model
    if model_type.lower() == 'svm':
        model_path = f"{MODELS_DIR}/svm_model.pkl"
        model_name = "SVM"
    elif model_type.lower() == 'rf':
        model_path = f"{MODELS_DIR}/random_forest_model.pkl"
        model_name = "Random Forest"
    else:
        print(f"Error: Unknown model type '{model_type}'. Use 'svm' or 'rf'")
        return
    
    print(f"5. Loading {model_name} model...")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Make prediction
    print("6. Making prediction...")
    prediction = model.predict(features)[0]
    
    # Get prediction probabilities if available
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)[0]
    elif hasattr(model, 'decision_function'):
        # For SVM, convert decision function to pseudo-probabilities
        decision = model.decision_function(features)[0]
        # Simple normalization
        probabilities = np.exp(decision) / np.sum(np.exp(decision))
    else:
        probabilities = None
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    predicted_team = TEAMS[prediction]
    print(f"\nPredicted Team: {predicted_team}")
    
    if probabilities is not None:
        print("\nConfidence scores for all teams:")
        print("-"*60)
        
        # Sort by probability
        sorted_indices = np.argsort(probabilities)[::-1]
        
        for idx in sorted_indices:
            team = TEAMS[idx]
            prob = probabilities[idx] * 100
            bar_length = int(prob / 2)  # Scale to 50 chars max
            bar = '#' * bar_length  # Use # instead of Unicode block
            
            marker = " <- PREDICTED" if idx == prediction else ""
            print(f"{team:<30} {prob:5.2f}% {bar}{marker}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict F1 car team from image')
    parser.add_argument('--image', type=str, required=True, help='Path to the image file')
    parser.add_argument('--model', type=str, default='rf', choices=['svm', 'rf'],
                        help='Model to use: svm or rf (random forest). Default: rf')
    
    args = parser.parse_args()
    
    predict_image(args.image, args.model)

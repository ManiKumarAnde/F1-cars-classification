"""
Evaluate trained models and generate detailed reports
"""

import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from data_loader import F1DataLoader
from feature_extractor import FeatureExtractor
from config import MODELS_DIR, RESULTS_DIR, TEAMS


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=[team.replace(' F1 car', '') for team in TEAMS],
        yticklabels=[team.replace(' F1 car', '') for team in TEAMS]
    )
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    output_path = f"{RESULTS_DIR}/confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Confusion matrix saved to {output_path}")
    plt.close()


def evaluate_model(model_path, model_name, X_features, y_true):
    """Evaluate a single model"""
    # Load model
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    # Predict
    y_pred = model.predict(X_features)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Generate classification report
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=TEAMS,
        digits=3
    )
    
    return y_pred, accuracy, report


def evaluate_all_models():
    """Evaluate all trained models"""
    
    print("="*60)
    print("F1 CAR CLASSIFICATION - EVALUATION")
    print("="*60)
    
    # Load data
    print("\n1. Loading test data...")
    loader = F1DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.get_data()
    
    # Load feature extractor
    print("\n2. Loading feature extractor...")
    with open(f"{MODELS_DIR}/feature_extractor.pkl", 'rb') as f:
        extractor = pickle.load(f)
    
    # Extract features from test set
    print("\n3. Extracting features from test set...")
    X_test_features = extractor.extract_batch_features(X_test)
    
    # Evaluate SVM
    print("\n" + "="*60)
    print("4. Evaluating SVM Model")
    print("="*60)
    
    svm_pred, svm_acc, svm_report = evaluate_model(
        f"{MODELS_DIR}/svm_model.pkl",
        "SVM",
        X_test_features,
        y_test
    )
    
    print(f"\nSVM Test Accuracy: {svm_acc*100:.2f}%")
    print("\nClassification Report:")
    print(svm_report)
    
    plot_confusion_matrix(y_test, svm_pred, "SVM")
    
    # Evaluate Random Forest
    print("\n" + "="*60)
    print("5. Evaluating Random Forest Model")
    print("="*60)
    
    rf_pred, rf_acc, rf_report = evaluate_model(
        f"{MODELS_DIR}/random_forest_model.pkl",
        "Random Forest",
        X_test_features,
        y_test
    )
    
    print(f"\nRandom Forest Test Accuracy: {rf_acc*100:.2f}%")
    print("\nClassification Report:")
    print(rf_report)
    
    plot_confusion_matrix(y_test, rf_pred, "Random Forest")
    
    # Summary
    print("\n" + "="*60)
    print("6. Final Results Summary")
    print("="*60)
    
    print(f"\n{'Model':<20} {'Test Accuracy':<15}")
    print("-"*35)
    print(f"{'SVM':<20} {svm_acc*100:>6.2f}%")
    print(f"{'Random Forest':<20} {rf_acc*100:>6.2f}%")
    
    best_model = "SVM" if svm_acc > rf_acc else "Random Forest"
    print(f"\nBest performing model: {best_model}")
    
    # Save summary to file
    summary_path = f"{RESULTS_DIR}/evaluation_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("F1 CAR CLASSIFICATION - EVALUATION SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write(f"SVM Test Accuracy: {svm_acc*100:.2f}%\n")
        f.write("\nSVM Classification Report:\n")
        f.write(svm_report)
        f.write("\n" + "="*60 + "\n\n")
        f.write(f"Random Forest Test Accuracy: {rf_acc*100:.2f}%\n")
        f.write("\nRandom Forest Classification Report:\n")
        f.write(rf_report)
        f.write("\n" + "="*60 + "\n")
        f.write(f"\nBest performing model: {best_model}\n")
    
    print(f"\nEvaluation summary saved to {summary_path}")
    
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)


if __name__ == "__main__":
    evaluate_all_models()

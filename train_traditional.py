"""
Train traditional ML models (SVM, Random Forest, and Decision Tree) for F1 Car Classification
"""

import numpy as np
import pickle
import time
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from data_loader import F1DataLoader
from feature_extractor import FeatureExtractor
from config import MODELS_DIR, TEAMS, RANDOM_SEED


def train_models():
    """Train SVM and Random Forest models"""
    
    print("="*60)
    print("F1 CAR CLASSIFICATION - TRAINING")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    loader = F1DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.get_data()
    
    # Extract features
    print("\n2. Extracting features...")
    extractor = FeatureExtractor()
    
    print("\n  Training set:")
    X_train_features = extractor.extract_batch_features(X_train)
    
    print("\n  Validation set:")
    X_val_features = extractor.extract_batch_features(X_val)
    
    print("\n  Test set:")
    X_test_features = extractor.extract_batch_features(X_test)
    
    # Save feature extractor
    extractor_path = f"{MODELS_DIR}/feature_extractor.pkl"
    with open(extractor_path, 'wb') as f:
        pickle.dump(extractor, f)
    print(f"\n  Feature extractor saved to {extractor_path}")
    
    # Train SVM
    print("\n" + "="*60)
    print("3. Training SVM Classifier...")
    print("="*60)
    
    svm_start = time.time()
    svm_model = SVC(
        kernel='rbf',
        C=100,  # Increased for better margin optimization
        gamma='scale',
        class_weight='balanced',  # Handle class imbalance (AlphaTauri has fewer samples)
        random_state=RANDOM_SEED,
        verbose=True
    )
    svm_model.fit(X_train_features, y_train)
    svm_time = time.time() - svm_start
    
    # Evaluate SVM
    svm_train_pred = svm_model.predict(X_train_features)
    svm_val_pred = svm_model.predict(X_val_features)
    svm_test_pred = svm_model.predict(X_test_features)
    
    svm_train_acc = accuracy_score(y_train, svm_train_pred)
    svm_val_acc = accuracy_score(y_val, svm_val_pred)
    svm_test_acc = accuracy_score(y_test, svm_test_pred)
    
    print(f"\nSVM Results:")
    print(f"  Training time: {svm_time:.2f} seconds")
    print(f"  Training accuracy: {svm_train_acc*100:.2f}%")
    print(f"  Validation accuracy: {svm_val_acc*100:.2f}%")
    print(f"  Test accuracy: {svm_test_acc*100:.2f}%")
    
    # Save SVM model
    svm_path = f"{MODELS_DIR}/svm_model.pkl"
    with open(svm_path, 'wb') as f:
        pickle.dump(svm_model, f)
    print(f"\n  Model saved to {svm_path}")
    
    # Train Random Forest
    print("\n" + "="*60)
    print("4. Training Random Forest Classifier...")
    print("="*60)
    
    rf_start = time.time()
    rf_model = RandomForestClassifier(
        n_estimators=200,  # Increased for better ensemble
        max_depth=20,
        min_samples_split=5,
        class_weight='balanced',  # Handle class imbalance
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1
    )
    rf_model.fit(X_train_features, y_train)
    rf_time = time.time() - rf_start
    
    # Evaluate Random Forest
    rf_train_pred = rf_model.predict(X_train_features)
    rf_val_pred = rf_model.predict(X_val_features)
    rf_test_pred = rf_model.predict(X_test_features)
    
    rf_train_acc = accuracy_score(y_train, rf_train_pred)
    rf_val_acc = accuracy_score(y_val, rf_val_pred)
    rf_test_acc = accuracy_score(y_test, rf_test_pred)
    
    print(f"\nRandom Forest Results:")
    print(f"  Training time: {rf_time:.2f} seconds")
    print(f"  Training accuracy: {rf_train_acc*100:.2f}%")
    print(f"  Validation accuracy: {rf_val_acc*100:.2f}%")
    print(f"  Test accuracy: {rf_test_acc*100:.2f}%")
    
    # Save Random Forest model
    rf_path = f"{MODELS_DIR}/random_forest_model.pkl"
    with open(rf_path, 'wb') as f:
        pickle.dump(rf_model, f)
    print(f"\n  Model saved to {rf_path}")
    
    # Train Decision Tree
    print("\n" + "="*60)
    print("5. Training Decision Tree Classifier...")
    print("="*60)
    
    dt_start = time.time()
    dt_model = DecisionTreeClassifier(
        max_depth=30,  # Limit depth to prevent overfitting
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight='balanced',  # Handle class imbalance
        random_state=RANDOM_SEED
    )
    dt_model.fit(X_train_features, y_train)
    dt_time = time.time() - dt_start
    
    # Evaluate Decision Tree
    dt_train_pred = dt_model.predict(X_train_features)
    dt_val_pred = dt_model.predict(X_val_features)
    dt_test_pred = dt_model.predict(X_test_features)
    
    dt_train_acc = accuracy_score(y_train, dt_train_pred)
    dt_val_acc = accuracy_score(y_val, dt_val_pred)
    dt_test_acc = accuracy_score(y_test, dt_test_pred)
    
    print(f"\nDecision Tree Results:")
    print(f"  Training time: {dt_time:.2f} seconds")
    print(f"  Training accuracy: {dt_train_acc*100:.2f}%")
    print(f"  Validation accuracy: {dt_val_acc*100:.2f}%")
    print(f"  Test accuracy: {dt_test_acc*100:.2f}%")
    
    # Save Decision Tree model
    dt_path = f"{MODELS_DIR}/decision_tree_model.pkl"
    with open(dt_path, 'wb') as f:
        pickle.dump(dt_model, f)
    print(f"\n  Model saved to {dt_path}")
    
    # Summary comparison
    print("\n" + "="*60)
    print("6. Model Comparison Summary")
    print("="*60)
    print(f"\n{'Model':<20} {'Train Acc':<15} {'Val Acc':<15} {'Test Acc':<15}")
    print("-"*65)
    print(f"{'SVM':<20} {svm_train_acc*100:>6.2f}%{'':<8} {svm_val_acc*100:>6.2f}%{'':<8} {svm_test_acc*100:>6.2f}%")
    print(f"{'Random Forest':<20} {rf_train_acc*100:>6.2f}%{'':<8} {rf_val_acc*100:>6.2f}%{'':<8} {rf_test_acc*100:>6.2f}%")
    print(f"{'Decision Tree':<20} {dt_train_acc*100:>6.2f}%{'':<8} {dt_val_acc*100:>6.2f}%{'':<8} {dt_test_acc*100:>6.2f}%")
    
    # Determine best model
    best_val_acc = max(svm_val_acc, rf_val_acc, dt_val_acc)
    if best_val_acc == svm_val_acc:
        best_model_name = "SVM"
    elif best_val_acc == rf_val_acc:
        best_model_name = "Random Forest"
    else:
        best_model_name = "Decision Tree"
    print(f"\nBest model (based on validation accuracy): {best_model_name}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)


if __name__ == "__main__":
    train_models()

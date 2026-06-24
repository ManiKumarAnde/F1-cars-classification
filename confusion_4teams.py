"""
Train and evaluate Random Forest + SVM on top 4 teams only:
Ferrari, Mercedes, Racing Point, Renault
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import cv2
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score)
from feature_extractor import FeatureExtractor

# ── Config ────────────────────────────────────────────────────────────────────
TOP4_TEAMS = [
    "Ferrari F1 car",
    "Mercedes F1 car",
    "Racing Point F1 car",
    "Renault F1 car",
]
SHORT_NAMES = ["Ferrari", "Mercedes", "Racing Point", "Renault"]

DATA_DIR   = r"c:\Users\manik\Downloads\Formula One Cars"
MODELS_DIR = os.path.join(DATA_DIR, "models")
RESULTS_DIR= os.path.join(DATA_DIR, "results")
IMG_SIZE   = (224, 224)
VALID_EXT  = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
SEED       = 42

# ── 1. Load images ────────────────────────────────────────────────────────────
print("="*55)
print("  4-TEAM F1 CLASSIFICATION")
print("="*55)
print("\n[1] Loading images...")
images, labels = [], []

for idx, team in enumerate(TOP4_TEAMS):
    folder = os.path.join(DATA_DIR, team)
    count  = 0
    for fname in os.listdir(folder):
        if not fname.endswith(VALID_EXT):
            continue
        img = cv2.imread(os.path.join(folder, fname))
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        labels.append(idx)
        count += 1
    print(f"   {team}: {count} images")

images = np.array(images)
labels = np.array(labels)
print(f"\n   Total: {len(images)} images across {len(TOP4_TEAMS)} teams")

# ── 2. Split ──────────────────────────────────────────────────────────────────
print("\n[2] Splitting data (70 / 15 / 15)...")
X_tmp, X_test, y_tmp, y_test = train_test_split(
    images, labels, test_size=0.15, random_state=SEED, stratify=labels)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.15/0.85, random_state=SEED, stratify=y_tmp)
print(f"   Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

# ── 3. Feature extraction ─────────────────────────────────────────────────────
print("\n[3] Extracting features (this takes a few minutes)...")
extractor = FeatureExtractor()

t0 = time.time()
X_train_f = extractor.extract_batch_features(X_train, verbose=True)
X_val_f   = extractor.extract_batch_features(X_val,   verbose=False)
X_test_f  = extractor.extract_batch_features(X_test,  verbose=False)
print(f"   Done in {time.time()-t0:.1f}s  |  Feature vector: {X_train_f.shape[1]} dims")

# ── 4. Train Random Forest ────────────────────────────────────────────────────
print("\n[4] Training Random Forest...")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=200, max_depth=20, min_samples_split=5,
    class_weight='balanced', random_state=SEED, n_jobs=-1, verbose=0)
rf.fit(X_train_f, y_train)
print(f"   Done in {time.time()-t0:.1f}s")

rf_train_acc = accuracy_score(y_train, rf.predict(X_train_f))
rf_val_acc   = accuracy_score(y_val,   rf.predict(X_val_f))
rf_test_pred = rf.predict(X_test_f)
rf_test_acc  = accuracy_score(y_test,  rf_test_pred)

print(f"\n   RF Train Acc : {rf_train_acc*100:.2f}%")
print(f"   RF Val   Acc : {rf_val_acc*100:.2f}%")
print(f"   RF Test  Acc : {rf_test_acc*100:.2f}%")

# ── 5. Train SVM ──────────────────────────────────────────────────────────────
print("\n[5] Training SVM...")
t0 = time.time()
svm = SVC(kernel='rbf', C=100, gamma='scale',
          class_weight='balanced', random_state=SEED)
svm.fit(X_train_f, y_train)
print(f"   Done in {time.time()-t0:.1f}s")

svm_train_acc = accuracy_score(y_train, svm.predict(X_train_f))
svm_val_acc   = accuracy_score(y_val,   svm.predict(X_val_f))
svm_test_pred = svm.predict(X_test_f)
svm_test_acc  = accuracy_score(y_test,  svm_test_pred)

print(f"\n   SVM Train Acc : {svm_train_acc*100:.2f}%")
print(f"   SVM Val   Acc : {svm_val_acc*100:.2f}%")
print(f"   SVM Test  Acc : {svm_test_acc*100:.2f}%")

# ── 6. Reports ────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  CLASSIFICATION REPORTS")
print("="*55)

print("\n--- Random Forest ---")
print(classification_report(y_test, rf_test_pred, target_names=SHORT_NAMES))

print("--- SVM ---")
print(classification_report(y_test, svm_test_pred, target_names=SHORT_NAMES))

# ── 7. Confusion matrices ─────────────────────────────────────────────────────
def plot_cm(cm, title, filename, acc):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(SHORT_NAMES, rotation=30, ha='right', fontsize=11)
    ax.set_yticklabels(SHORT_NAMES, fontsize=11)
    thresh = cm.max() / 2.0
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    fontsize=14, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'{title}\nAccuracy: {acc*100:.2f}%', fontsize=13)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   Saved: {path}")

print("\n[6] Saving confusion matrices...")
plot_cm(confusion_matrix(y_test, rf_test_pred),
        "Random Forest — Top 4 Teams", "cm_top4_rf.png",  rf_test_acc)
plot_cm(confusion_matrix(y_test, svm_test_pred),
        "SVM — Top 4 Teams",           "cm_top4_svm.png", svm_test_acc)

# ── 8. Save models ────────────────────────────────────────────────────────────
print("\n[7] Saving models...")
with open(os.path.join(MODELS_DIR, "rf_top4.pkl"),  'wb') as f: pickle.dump(rf,  f)
with open(os.path.join(MODELS_DIR, "svm_top4.pkl"), 'wb') as f: pickle.dump(svm, f)
print("   Models saved.")

print("\n" + "="*55)
print("  SUMMARY")
print("="*55)
print(f"  Random Forest Test Accuracy : {rf_test_acc*100:.2f}%")
print(f"  SVM Test Accuracy           : {svm_test_acc*100:.2f}%")
print(f"  Best model: {'Random Forest' if rf_test_acc >= svm_test_acc else 'SVM'}")
print("="*55)

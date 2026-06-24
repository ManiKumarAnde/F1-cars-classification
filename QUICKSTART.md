# 🏎️ F1 Car Classification - Quick Start Guide

## What is this?

A **simple machine learning system** that identifies F1 cars by team using traditional ML (no deep learning).

## 3-Step Quick Start

### 1️⃣ Install Dependencies

```bash
pip install scikit-learn scikit-image opencv-python numpy matplotlib seaborn
```

### 2️⃣ Train the Models

```bash
python train_traditional.py
```

This will:
- Load all F1 car images
- Extract features (HOG + color histograms)  
- Train SVM and Random Forest classifiers
- Show accuracy results

**Expected time:** 2-5 minutes

### 3️⃣ Test a Prediction

```bash
python predict.py --image "Ferrari F1 car/00000002.jpg"
```

See the predicted team and confidence scores!

---

## Optional Steps

### View Detailed Evaluation

```bash
python evaluate.py
```

Generates:
- Confusion matrices (PNG images)
- Classification reports
- Accuracy metrics

### Verify Setup

```bash
python test_setup.py
```

Checks if all dependencies are installed correctly.

---

## How It Works

### Feature Extraction (Not Deep Learning!)

1. **HOG (Histogram of Oriented Gradients)**
   - Detects shapes and edges
   - Like "sketching" the car's outline

2. **Color Histograms**
   - Captures team colors
   - Red for Ferrari, Silver for Mercedes, etc.

### Classification

- **SVM (Support Vector Machine)** - Finds best decision boundaries
- **Random Forest** - Uses multiple decision trees

Both are **traditional ML** - simple, fast, and interpretable!

---

## Expected Performance

| Metric | Value |
|--------|-------|
| Accuracy | 70-90% |
| Training Time | 2-5 minutes |
| Prediction Time | < 1 second |
| Model Size | < 10 MB |

---

## Project Files

| File | Purpose |
|------|---------|
| `train_traditional.py` | Train both models |
| `evaluate.py` | Generate detailed reports |
| `predict.py` | Classify single image |
| `test_setup.py` | Verify setup |
| `README.md` | Full documentation |

---

## Troubleshooting

**Problem:** Package installation fails
```bash
# Try upgrading pip first
python -m pip install --upgrade pip
# Then retry
pip install -r requirements.txt
```

**Problem:** "Could not read image"
- Some files may be corrupted - the script skips them automatically
- Focus on the successfully loaded images

**Problem:** Low accuracy
- Normal for traditional ML (70-90% is good!)
- Try adjusting parameters in `config.py`

---

## Why Traditional ML?

✅ **Simple** - No complex neural networks  
✅ **Fast** - Trains in minutes on CPU  
✅ **Small** - Lightweight models  
✅ **Clear** - You can see exactly what features matter  

No GPUs, no deep learning frameworks, just classic machine learning! 🎯

---

## Ready to Start?

Run this command:
```bash
python train_traditional.py
```

Happy classifying! 🏁

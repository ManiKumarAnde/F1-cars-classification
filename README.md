# 🏎️ F1 Car Image Classification

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-Educational-red?style=for-the-badge)

**A traditional machine learning system that classifies Formula 1 cars by team — no GPU, no deep learning, no fuss.**

</div>

---

## 📌 Overview

This project uses **hand-crafted feature extraction** combined with classical ML classifiers to identify F1 cars by their team livery. The pipeline extracts HOG descriptors, color histograms, and spatial color features from each image, then trains SVM, Random Forest, and Decision Tree classifiers.

After experimentation across all 8 teams in the dataset, **4 teams were selected** based on visual distinctiveness:

| Team | Primary Color | Reason Selected |
|---|---|---|
| 🔴 Ferrari | Bright Red | Unique — no other team uses red |
| ⚪ Mercedes | Silver / Teal | Unique — consistent across all seasons |
| 🩷 Racing Point | Blue + Pink | Unique — pink is unmistakable |
| 🟡 Renault | Yellow + Black | Unique — high contrast, distinctive |

> **Excluded teams:** McLaren (mixed livery across seasons), Red Bull (dark navy overlaps with other blue teams), Williams (white clashes with multiple teams), AlphaTauri (insufficient training data).

---

## 🏆 Model Performance (Actual Results)

### 4-Team Configuration

| Model | Test Accuracy |
|---|---|
| 🥇 **Random Forest** | **89.30%** |
| SVM | 75.40% |

### Detailed Per-Team Results

#### Random Forest (Best Model)
| Team | Precision | Recall | F1-Score |
|---|---|---|---|
| Ferrari F1 car | 0.855 | **0.981** | 0.914 |
| Mercedes F1 car | 0.875 | 0.894 | 0.884 |
| Racing Point F1 car | **0.925** | **0.925** | **0.925** |
| Renault F1 car | **0.946** | 0.761 | 0.843 |
| **Overall** | **0.900** | **0.890** | **0.892** |

#### SVM
| Team | Precision | Recall | F1-Score |
|---|---|---|---|
| Ferrari F1 car | 0.803 | 0.907 | 0.852 |
| Mercedes F1 car | 0.700 | 0.745 | 0.722 |
| Racing Point F1 car | 0.721 | 0.775 | 0.747 |
| Renault F1 car | 0.788 | 0.565 | 0.658 |
| **Overall** | **0.753** | **0.748** | **0.745** |

---

## 🗂️ Project Structure

```
Formula One Cars/
├── 📁 Ferrari F1 car/             # 315 images  ✅ Active
├── 📁 Mercedes F1 car/            # 312 images  ✅ Active
├── 📁 Racing Point F1 car/        # 265 images  ✅ Active
├── 📁 Renault F1 car/             # 310 images  ✅ Active
│
├── 📁 models/                     # Saved trained model files
│   ├── svm_model.pkl              # SVM classifier (~27 MB)
│   ├── random_forest_model.pkl    # Random Forest classifier (~3 MB)
│   ├── decision_tree_model.pkl    # Decision Tree classifier (~10 KB)
│   └── feature_extractor.pkl     # Serialized feature extractor
│
├── 📁 results/                    # Evaluation outputs
│   ├── confusion_matrix_svm.png
│   ├── confusion_matrix_random_forest.png
│   └── evaluation_summary.txt
│
├── ⚙️  config.py                   # All settings — edit here first
├── 📂 data_loader.py              # Image loading, resizing & splitting
├── 🔬 feature_extractor.py        # HOG + 6 color feature extractors
├── 🏋️  train_traditional.py        # Train SVM, Random Forest, Decision Tree
├── 📊 evaluate.py                 # Confusion matrix + classification report
├── 🔮 predict.py                  # Predict team from a single image
├── 🧪 test_setup.py               # Sanity check for all dependencies
├── 🔢 count_images.py             # Count valid images per team folder
├── 📋 confusion_4teams.py         # Standalone train+eval for 4 teams
├── 📄 dataset_and_preprocessing.txt  # Full dataset documentation
├── 📦 requirements.txt            # Python dependencies
└── 📖 README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/ManiKumarAnde/F1-cars-classification.git
cd F1-cars-classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify setup
```bash
python test_setup.py
```

### 4. Train models
```bash
python train_traditional.py
```

### 5. Evaluate performance
```bash
python evaluate.py
```

### 6. Predict on a new image
```bash
# Using Random Forest (best model)
python predict.py --image "Ferrari F1 car/00000002.jpg" --model rf

# Using SVM
python predict.py --image "path/to/image.jpg" --model svm
```

---

## 🔬 Feature Engineering Pipeline

Each image is converted into a **combined numeric feature vector** from 7 extractors:

| # | Extractor | What It Captures | Feature Dimensions |
|---|---|---|---|
| 1 | **HOG** (Histogram of Oriented Gradients) | Shape, edges, gradients | ~1,000+ |
| 2 | **RGB Histogram** | Color distribution per R/G/B channel | 192 |
| 3 | **HSV Histogram** | Hue/Saturation/Value (lighting-robust) | 192 |
| 4 | **LAB Histogram** | Perceptually uniform color space | 192 |
| 5 | **Color Moments** | Mean, std, skewness per channel | 18 |
| 6 | **Dominant Colors** | Top 5 colors via K-Means clustering | 15 |
| 7 | **Spatial Histogram** | Color distribution per image quadrant | 192 |

---

## ⚙️ Configuration

All project-wide settings live in `config.py`. Edit this file to change behaviour across all scripts.

| Setting | Default | Purpose |
|---|---|---|
| `IMG_SIZE` | `(224, 224)` | Resize all images to this resolution |
| `TRAIN_RATIO` | `0.70` | 70% of data used for training |
| `VAL_RATIO` | `0.15` | 15% for validation |
| `TEST_RATIO` | `0.15` | 15% for final testing |
| `HOG_ORIENTATIONS` | `9` | HOG gradient directions |
| `HOG_PIXELS_PER_CELL` | `(16, 16)` | HOG cell size |
| `HOG_CELLS_PER_BLOCK` | `(2, 2)` | HOG block size |
| `COLOR_BINS` | `64` | Bins per channel in color histograms |
| `RANDOM_SEED` | `42` | Reproducibility seed |

---

## 🤖 Models

### Support Vector Machine (SVM)
- **Kernel:** RBF
- **C:** 100
- **Class weights:** Balanced
- **Test Accuracy:** 75.40%

### Random Forest 🥇
- **Trees:** 200
- **Max depth:** 20
- **Class weights:** Balanced
- **Test Accuracy:** 89.30%

### Decision Tree
- **Max depth:** 30
- **Class weights:** Balanced

---

## 💡 Why Traditional ML?

| ✅ Advantage | Details |
|---|---|
| **No GPU required** | Runs on any laptop or desktop |
| **Fast training** | Minutes, not hours |
| **Interpretable** | Clear feature extraction pipeline — you can see *why* it predicts |
| **Lightweight** | Small `.pkl` files, easy to deploy |
| **Educational** | Every step is explicit and understandable |

---

## 📊 Confusion Matrices

After running `evaluate.py`, the following images are generated in the `results/` folder:

- `confusion_matrix_svm.png` — SVM confusion matrix
- `confusion_matrix_random_forest.png` — Random Forest confusion matrix

---

## 📦 Dependencies

```
scikit-learn >= 1.3.0
scikit-image >= 0.21.0
opencv-python >= 4.8.0
Pillow >= 10.0.0
numpy >= 1.24.0
scipy >= 1.7.0
matplotlib >= 3.7.0
seaborn >= 0.12.0
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 📁 Dataset

The dataset consists of scraped images of F1 cars organized by team folder:
- **Total active images:** ~1,202 (across 4 teams)
- **Image size:** Resized to 224×224 pixels
- **Format:** `.jpg` / `.jpeg` / `.png`
- **Split:** 70% train / 15% validation / 15% test (stratified)

See `dataset_and_preprocessing.txt` for full documentation of the dataset and all preprocessing steps.

---

## 🧪 Testing

Run the setup verification script to confirm all dependencies are correctly installed:

```bash
python test_setup.py
```

---

## 📄 License

This project is for **educational purposes** only. All F1 team names, logos, and livery designs are property of their respective owners.

---

<div align="center">

Made with ❤️ for motorsport and machine learning enthusiasts

⭐ **Star this repo if you found it helpful!** ⭐

</div>

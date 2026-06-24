# Configuration for F1 Car Classification

import os

# Paths
DATA_DIR = r"c:\Users\manik\Downloads\Formula One Cars"
MODELS_DIR = os.path.join(DATA_DIR, "models")
RESULTS_DIR = os.path.join(DATA_DIR, "results")

# Create directories if they don't exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Image preprocessing
IMG_SIZE = (224, 224)  # Resize all images to this size (increased for better detail)

# Data split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Feature extraction parameters
# HOG (Histogram of Oriented Gradients)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)  # Adjusted for larger image size
HOG_CELLS_PER_BLOCK = (2, 2)

# Color histogram
COLOR_BINS = 64  # Number of bins per color channel (increased for more detail)

# Random seed for reproducibility
RANDOM_SEED = 42

# Team names (classes) - Only top 4 teams with most distinctive liveries
TEAMS = [
    "Ferrari F1 car",
    "Mercedes F1 car",
    "Racing Point F1 car",
    "Renault F1 car",
]

"""
Quick test to verify the setup
"""

print("Testing F1 Car Classification System...")
print("="*60)

try:
    print("\n1. Testing imports...")
    import cv2
    print("   ✓ OpenCV installed")
    
    import numpy as np
    print("   ✓ NumPy installed")
    
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    print("   ✓ scikit-learn installed")
    
    from skimage.feature import hog
    print("   ✓ scikit-image installed")
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("   ✓ Matplotlib and Seaborn installed")
    
    print("\n2. Testing data loader...")
    from data_loader import F1DataLoader
    print("   ✓ Data loader module imported")
    
    print("\n3. Testing feature extractor...")
    from feature_extractor import FeatureExtractor
    print("   ✓ Feature extractor module imported")
    
    print("\n4. Testing configuration...")
    from config import TEAMS, DATA_DIR
    print(f"   ✓ Configuration loaded")
    print(f"   ✓ Data directory: {DATA_DIR}")
    print(f"   ✓ Number of teams: {len(TEAMS)}")
    
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)
    print("\nSystem is ready. You can now run:")
    print("  python train_traditional.py  - To train the models")
    print("  python evaluate.py           - To evaluate models")
    print("  python predict.py --image <path> - To predict on an image")
    
except ImportError as e:
    print(f"\n✗ Missing dependency: {e}")
    print("\nPlease run: pip install -r requirements.txt")
except Exception as e:
    print(f"\n✗ Error: {e}")

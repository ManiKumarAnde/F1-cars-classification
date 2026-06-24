"""
Data loader for F1 Car Classification
Handles loading images, splitting data, and preprocessing
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from config import DATA_DIR, IMG_SIZE, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, TEAMS


class F1DataLoader:
    def __init__(self):
        self.data_dir = DATA_DIR
        self.img_size = IMG_SIZE
        self.teams = TEAMS
        
    def load_images(self):
        """Load all images from team directories"""
        images = []
        labels = []
        
        print("Loading images...")
        for team_idx, team_name in enumerate(self.teams):
            team_dir = os.path.join(self.data_dir, team_name)
            
            if not os.path.exists(team_dir):
                print(f"Warning: Directory not found: {team_dir}")
                continue
            
            # Get all files in the directory
            files = os.listdir(team_dir)
            valid_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
            
            team_count = 0
            for filename in files:
                file_ext = os.path.splitext(filename)[1]
                if file_ext in valid_extensions:
                    img_path = os.path.join(team_dir, filename)
                    
                    try:
                        # Read image
                        img = cv2.imread(img_path)
                        
                        if img is None:
                            print(f"Warning: Could not read {img_path}")
                            continue
                        
                        # Resize image
                        img = cv2.resize(img, self.img_size)
                        
                        # Convert BGR to RGB
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        
                        images.append(img)
                        labels.append(team_idx)
                        team_count += 1
                        
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
                        continue
            
            print(f"  {team_name}: {team_count} images loaded")
        
        print(f"\nTotal images loaded: {len(images)}")
        return np.array(images), np.array(labels)
    
    def split_data(self, images, labels):
        """Split data into train, validation, and test sets"""
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, 
            test_size=TEST_RATIO, 
            random_state=RANDOM_SEED,
            stratify=labels
        )
        
        # Second split: separate train and validation from temp
        val_size_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=RANDOM_SEED,
            stratify=y_temp
        )
        
        print(f"\nData split:")
        print(f"  Training: {len(X_train)} images")
        print(f"  Validation: {len(X_val)} images")
        print(f"  Test: {len(X_test)} images")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def get_data(self):
        """Load and split all data"""
        images, labels = self.load_images()
        return self.split_data(images, labels)


if __name__ == "__main__":
    # Test the data loader
    loader = F1DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.get_data()
    
    print(f"\nImage shape: {X_train[0].shape}")
    print(f"Label range: {y_train.min()} to {y_train.max()}")
    
    # Show distribution
    print("\nClass distribution in training set:")
    for i, team in enumerate(TEAMS):
        count = np.sum(y_train == i)
        print(f"  {team}: {count} images")

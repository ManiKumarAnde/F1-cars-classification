"""
Enhanced Feature extraction for F1 Car Classification
Focus on COLOR-BASED features since F1 teams have distinctive colors
"""

import cv2
import numpy as np
from skimage.feature import hog
from scipy import stats
from config import HOG_ORIENTATIONS, HOG_PIXELS_PER_CELL, HOG_CELLS_PER_BLOCK, COLOR_BINS


class FeatureExtractor:
    def __init__(self):
        self.hog_orientations = HOG_ORIENTATIONS
        self.hog_pixels_per_cell = HOG_PIXELS_PER_CELL
        self.hog_cells_per_block = HOG_CELLS_PER_BLOCK
        self.color_bins = COLOR_BINS
    
    def extract_hog_features(self, image):
        """Extract HOG features from image (shape/edge detection)"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Extract HOG features
        features = hog(
            gray,
            orientations=self.hog_orientations,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            block_norm='L2-Hys',
            visualize=False,
            feature_vector=True
        )
        
        return features
    
    def extract_color_histogram_rgb(self, image):
        """Extract RGB color histogram features"""
        hist_features = []
        
        for channel in range(3):  # RGB channels
            hist = cv2.calcHist(
                [image], 
                [channel], 
                None, 
                [self.color_bins], 
                [0, 256]
            )
            # Normalize
            hist = hist.flatten() / (image.shape[0] * image.shape[1])
            hist_features.extend(hist)
        
        return np.array(hist_features)
    
    def extract_color_histogram_hsv(self, image):
        """Extract HSV color histogram (better for color perception)"""
        # Convert RGB to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        hist_features = []
        # H channel (Hue - most important for color!)
        hist_h = cv2.calcHist([hsv], [0], None, [self.color_bins], [0, 180])
        hist_h = hist_h.flatten() / (image.shape[0] * image.shape[1])
        hist_features.extend(hist_h)
        
        # S channel (Saturation)
        hist_s = cv2.calcHist([hsv], [1], None, [self.color_bins], [0, 256])
        hist_s = hist_s.flatten() / (image.shape[0] * image.shape[1])
        hist_features.extend(hist_s)
        
        # V channel (Value)
        hist_v = cv2.calcHist([hsv], [2], None, [self.color_bins], [0, 256])
        hist_v = hist_v.flatten() / (image.shape[0] * image.shape[1])
        hist_features.extend(hist_v)
        
        return np.array(hist_features)
    
    def extract_color_histogram_lab(self, image):
        """Extract LAB color histogram (perceptually uniform)"""
        # Convert RGB to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        hist_features = []
        for channel in range(3):  # L, A, B channels
            hist = cv2.calcHist(
                [lab], 
                [channel], 
                None, 
                [self.color_bins], 
                [0, 256]
            )
            hist = hist.flatten() / (image.shape[0] * image.shape[1])
            hist_features.extend(hist)
        
        return np.array(hist_features)
    
    def extract_color_moments(self, image):
        """Extract color moments (mean, std, skewness) for each channel"""
        moments = []
        
        # RGB moments
        for channel in range(3):
            channel_data = image[:, :, channel].flatten()
            moments.append(np.mean(channel_data))  # Mean
            moments.append(np.std(channel_data))   # Standard deviation
            skewness = stats.skew(channel_data)
            # Handle NaN from zero-variance channels
            moments.append(0.0 if np.isnan(skewness) or np.isinf(skewness) else skewness)
        
        # HSV moments
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        for channel in range(3):
            channel_data = hsv[:, :, channel].flatten()
            moments.append(np.mean(channel_data))
            moments.append(np.std(channel_data))
            skewness = stats.skew(channel_data)
            moments.append(0.0 if np.isnan(skewness) or np.isinf(skewness) else skewness)
        
        return np.array(moments)
    
    def extract_dominant_colors(self, image, k=5):
        """Extract dominant colors using k-means clustering"""
        # Reshape image to be a list of pixels
        pixels = image.reshape(-1, 3).astype(np.float32)
        
        # Apply k-means
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Count pixels in each cluster
        counts = np.bincount(labels.flatten())
        
        # Sort centers by frequency
        indices = np.argsort(-counts)
        dominant_colors = centers[indices].flatten()
        
        return dominant_colors
    
    def extract_spatial_color_histogram(self, image):
        """Extract color histograms from different spatial regions"""
        h, w = image.shape[:2]
        
        # Divide image into 4 quadrants
        regions = [
            image[0:h//2, 0:w//2],      # Top-left
            image[0:h//2, w//2:w],      # Top-right
            image[h//2:h, 0:w//2],      # Bottom-left
            image[h//2:h, w//2:w]       # Bottom-right
        ]
        
        hist_features = []
        for region in regions:
            # Extract simplified histogram for each region
            for channel in range(3):
                hist = cv2.calcHist(
                    [region], 
                    [channel], 
                    None, 
                    [16],  # Fewer bins for spatial regions
                    [0, 256]
                )
                hist = hist.flatten() / (region.shape[0] * region.shape[1])
                hist_features.extend(hist)
        
        return np.array(hist_features)
    
    def extract_features(self, image):
        """Extract ALL color-based features"""
        # Shape features (lightweight HOG)
        hog_features = self.extract_hog_features(image)
        
        # COLOR FEATURES (main focus!)
        rgb_hist = self.extract_color_histogram_rgb(image)
        hsv_hist = self.extract_color_histogram_hsv(image)
        lab_hist = self.extract_color_histogram_lab(image)
        color_moments = self.extract_color_moments(image)
        dominant_colors = self.extract_dominant_colors(image, k=5)
        spatial_hist = self.extract_spatial_color_histogram(image)
        
        # Combine all features
        combined_features = np.concatenate([
            hog_features,
            rgb_hist,
            hsv_hist,
            lab_hist,
            color_moments,
            dominant_colors,
            spatial_hist
        ])
        
        return combined_features
    
    def extract_batch_features(self, images, verbose=True):
        """Extract features from multiple images"""
        features_list = []
        
        if verbose:
            print(f"Extracting features from {len(images)} images...")
        
        for i, image in enumerate(images):
            features = self.extract_features(image)
            features_list.append(features)
            
            if verbose and (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(images)} images")
        
        features_array = np.array(features_list)
        
        if verbose:
            print(f"Feature extraction complete!")
            print(f"Feature vector shape: {features_array.shape}")
        
        return features_array


if __name__ == "__main__":
    # Test feature extraction
    from data_loader import F1DataLoader
    
    print("Testing feature extraction...")
    loader = F1DataLoader()
    X_train, X_val, X_test, y_train, y_val, y_test = loader.get_data()
    
    # Extract features from a small sample
    extractor = FeatureExtractor()
    sample_features = extractor.extract_batch_features(X_train[:10])
    
    print(f"\nSample feature vector shape: {sample_features.shape}")
    print(f"Feature vector length: {sample_features.shape[1]}")

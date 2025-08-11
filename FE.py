import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from tqdm import tqdm

# Paths
image_folder = "Preprocessed"
output_csv = "features.csv"

# Initialize list to store features
feature_list = []

# Feature extraction functions
def extract_color_features(img):
    features = {}
    for i, c in enumerate(['R', 'G', 'B']):
        features[f'mean_{c}'] = np.mean(img[:,:,i])
        features[f'std_{c}'] = np.std(img[:,:,i])

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for i, c in enumerate(['H', 'S', 'V']):
        features[f'mean_{c}'] = np.mean(hsv[:,:,i])
        features[f'std_{c}'] = np.std(hsv[:,:,i])

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    features['mean_L'] = np.mean(lab[:,:,0])
    features['mean_a'] = np.mean(lab[:,:,1])
    features['mean_b'] = np.mean(lab[:,:,2])

    # RGB-WCI
    R = img[:,:,2].astype(np.float32)
    G = img[:,:,1].astype(np.float32)
    rgb_wci = (G - R) / (G + R + 1e-5)
    features['rgb_wci'] = np.mean(rgb_wci)

    return features

def extract_texture_features(gray):
    features = {}
    glcm = graycomatrix(gray, distances=[1], angles=[0], symmetric=True, normed=True)
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        features[f'glcm_{prop}'] = graycoprops(glcm, prop)[0, 0]

    lbp = local_binary_pattern(gray, P=8, R=1)
    features['lbp_mean'] = np.mean(lbp)
    features['lbp_std'] = np.std(lbp)

    return features

def extract_shape_features(gray):
    features = {}
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {'area': 0, 'circularity': 0, 'eccentricity': 0}

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * area / (perimeter**2 + 1e-5)
    eccentricity = len(cnt) / (perimeter + 1e-5)

    features['area'] = area
    features['circularity'] = circularity
    features['eccentricity'] = eccentricity
    return features

for img_name in tqdm(sorted(os.listdir(image_folder))):
    img_path = os.path.join(image_folder, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    row = {'image_name': img_name}
    row.update(extract_color_features(img))
    row.update(extract_texture_features(gray))
    row.update(extract_shape_features(gray))

    feature_list.append(row)

    # Save all features to a CSV
features_df = pd.DataFrame(feature_list)
features_df.to_csv(output_csv, index=False)
print(f"✅ Features saved to: {output_csv}")



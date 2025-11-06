import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from tqdm import tqdm

# Paths
image_folder = "Preprocessed"
# Use consistent lowercase filename for downstream scripts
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
        features[f'mean_{c}'] = np.mean(hsv[:, :, i])
        features[f'std_{c}'] = np.std(hsv[:, :, i])

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    for i, c in enumerate(['L', 'a', 'b']):
        features[f'mean_{c}'] = np.mean(lab[:, :, i])
        features[f'std_{c}'] = np.std(lab[:, :, i])

    # RGB-WCI
    R = img[:,:,2].astype(np.float32)
    G = img[:,:,1].astype(np.float32)
    rgb_wci = (G - R) / (G + R + 1e-5)
    features['rgb_wci'] = np.mean(rgb_wci)

    return features

def extract_texture_features(gray):
    features = {}
    # Make texture features more robust by averaging over multiple angles
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(gray, distances=[1], angles=angles, symmetric=True, normed=True)
    for prop in ['contrast', 'homogeneity', 'energy', 'correlation']:
        features[f'glcm_{prop}'] = np.mean(graycoprops(glcm, prop))

    lbp = local_binary_pattern(gray, P=8, R=1)
    features['lbp_mean'] = np.mean(lbp)
    features['lbp_std'] = np.std(lbp)

    return features

def extract_shape_features(img, gray):
    features = {}
    # Create a mask to isolate the strawberry for shape analysis
    # This is a simplified segmentation, suitable for shape features
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    _, sat_mask = cv2.threshold(s, 40, 255, cv2.THRESH_BINARY) # Isolate saturated (colorful) regions
    
    _, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    thresh = cv2.bitwise_and(sat_mask, otsu_mask)
    
    # Clean up mask
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Return zero-filled dictionary if no contour is found
        return {'area': 0, 'circularity': 0, 'eccentricity': 0, **{f'hu_{i}': 0 for i in range(7)}}

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * area / (perimeter**2 + 1e-5)
    
    # Calculate eccentricity from fitted ellipse
    if len(cnt) >= 5:
        (x, y), (MA, ma), angle = cv2.fitEllipse(cnt)
        eccentricity = np.sqrt(1 - (ma/MA)**2) if MA > 0 else 0
    else:
        eccentricity = 0

    features['area'] = area
    features['circularity'] = circularity
    features['eccentricity'] = eccentricity

    # Add Hu Moments (invariant to scale, rotation, translation)
    moments = cv2.moments(cnt)
    hu_moments = cv2.HuMoments(moments).flatten()
    for i in range(7):
        features[f'hu_{i}'] = hu_moments[i]
    return features

def extract_additional_features(img, gray):
    """
    Non-traditional / extra features to strengthen a conference paper:
    - color histograms (per-channel)
    - edge density (Canny)
    - Laplacian variance (sharpness)
    - a few Gabor filter responses (mean/std)
    """
    features = {}
    # Color histograms (16 bins) for each channel (B,G,R)
    bins = 16
    for i, c in enumerate(['B', 'G', 'R']):
        hist = cv2.calcHist([img], [i], None, [bins], [0, 256]).flatten()
        # Normalize histogram
        hist = hist / (hist.sum() + 1e-8)
        for j, h in enumerate(hist):
            features[f'hist_{c}_{j}'] = float(h)

    # Edge density using Canny
    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.sum() / (edges.size + 1e-8)
    features['edge_density'] = float(edge_density)

    # Laplacian variance (measure of sharpness / focus)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    features['laplacian_var'] = float(lap.var())

    # Gabor filters (several orientations/frequencies)
    num_kernels = 4
    thetas = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    ksize = 21
    sigma = 5.0
    lamda = 10.0
    gamma = 0.5
    for idx, theta in enumerate(thetas[:num_kernels]):
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lamda, gamma, 0, ktype=cv2.CV_32F)
        fimg = cv2.filter2D(gray, cv2.CV_8UC3, kernel)
        features[f'gabor_{idx}_mean'] = float(fimg.mean())
        features[f'gabor_{idx}_std'] = float(fimg.std())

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
    row.update(extract_shape_features(img, gray))
    # Add additional non-traditional features
    row.update(extract_additional_features(img, gray))

    feature_list.append(row)

    # Save all features to a CSV
features_df = pd.DataFrame(feature_list)

# --- Merge labels: ensure 'ripeness' target is included in features CSV ---
try:
    labels = pd.read_csv('Labels.csv')
    # Normalize the join key to avoid case/whitespace mismatches
    if 'image_name' not in labels.columns:
        # Try common alternatives
        alt = None
        for c in ['image', 'filename', 'file']:
            if c in labels.columns:
                alt = c
                break
        if alt:
            labels = labels.rename(columns={alt: 'image_name'})
    labels['image_name_norm'] = labels['image_name'].astype(str).str.strip().str.lower()
    features_df['image_name_norm'] = features_df['image_name'].astype(str).str.strip().str.lower()

    merged = features_df.merge(labels[['image_name_norm', 'ripeness']], on='image_name_norm', how='left')
    # Move ripeness next to image_name for readability
    if 'ripeness' in merged.columns:
        cols = merged.columns.tolist()
        # place ripeness right after image_name
        cols.remove('ripeness')
        # ensure image_name exists
        if 'image_name' in cols:
            idx = cols.index('image_name') + 1
            cols.insert(idx, 'ripeness')
        merged = merged[cols]
    # Drop the temporary norm column before saving
    merged = merged.drop(columns=[c for c in ['image_name_norm'] if c in merged.columns])

    merged.to_csv(output_csv, index=False)
    print(f"✅ Features with merged labels saved to: {output_csv}")
    # Quick sanity print
    if 'ripeness' in merged.columns:
        counts = merged['ripeness'].value_counts(dropna=False)
        print("ripeness value counts (including NaN):")
        print(counts)
        missing = merged['ripeness'].isna().sum()
        if missing > 0:
            print(f"Warning: {missing} rows are missing 'ripeness' after the merge. Check Labels.csv vs image filenames (normalization applied).")
except FileNotFoundError:
    # If Labels.csv not present, just save features alone
    features_df.to_csv(output_csv, index=False)
    print(f"⚠️ Labels.csv not found — saved features only to: {output_csv}")

print("Feature extraction finished.")

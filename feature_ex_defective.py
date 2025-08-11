import cv2
import numpy as np
import pandas as pd
import os
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.measure import label, regionprops

# Parameters
image_folder = "E:\Strawberry --\defective_dataset"
label_csv = "E:\Strawberry --\defective_labels.csv"
radius = 1
n_points = 8 * radius

df_labels = pd.read_csv(label_csv)
features = []

for _, row in df_labels.iterrows():
    img_name = row['image_name']
    label_val = row['label']
    
    path = os.path.join(image_folder, img_name)
    img = cv2.imread(path)
    if img is None:
        continue
    
    img_resized = cv2.resize(img, (200, 200))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Color Features
    mean_r, std_r = cv2.meanStdDev(img_resized[:, :, 2])
    mean_g, std_g = cv2.meanStdDev(img_resized[:, :, 1])
    mean_b, std_b = cv2.meanStdDev(img_resized[:, :, 0])

    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    mean_h, std_h = cv2.meanStdDev(hsv[:, :, 0])
    mean_s, std_s = cv2.meanStdDev(hsv[:, :, 1])
    mean_v, std_v = cv2.meanStdDev(hsv[:, :, 2])

    # LBP Features
    lbp = local_binary_pattern(gray, n_points, radius, method="uniform")
    lbp_mean = np.mean(lbp)
    lbp_std = np.std(lbp)

    # GLCM Texture Features
    glcm = graycomatrix(gray, [1], [0], symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0][0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0][0]
    energy = graycoprops(glcm, 'energy')[0][0]
    correlation = graycoprops(glcm, 'correlation')[0][0]

    # Shape Features
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    labeled = label(binary)
    props = regionprops(labeled)
    if props:
        area = props[0].area
        perimeter = props[0].perimeter
        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-5)
        eccentricity = props[0].eccentricity
    else:
        area = circularity = eccentricity = 0

    # Collect features
    features.append([
        img_name, label_val,
        mean_r[0][0], std_r[0][0], mean_g[0][0], std_g[0][0], mean_b[0][0], std_b[0][0],
        mean_h[0][0], std_h[0][0], mean_s[0][0], std_s[0][0], mean_v[0][0], std_v[0][0],
        lbp_mean, lbp_std,
        contrast, homogeneity, energy, correlation,
        area, circularity, eccentricity
    ])

# Create DataFrame
columns = [
    "image_name", "label",
    "mean_R", "std_R", "mean_G", "std_G", "mean_B", "std_B",
    "mean_H", "std_H", "mean_S", "std_S", "mean_V", "std_V",
    "lbp_mean", "lbp_std",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "area", "circularity", "eccentricity"
]

df_features = pd.DataFrame(features, columns=columns)
df_features.to_csv("defect_features.csv", index=False)
print("✅ Features extracted and saved to defect_features.csv")

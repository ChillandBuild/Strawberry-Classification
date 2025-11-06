import cv2
import os
from tqdm import tqdm
import numpy as np

input_folder = "Dataset"
output_folder = "Preprocessed"

os.makedirs(output_folder, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# --- Main Preprocessing Loop ---
for img_name in tqdm(os.listdir(input_folder)):
    # Skip non-image files
    _, ext = os.path.splitext(img_name.lower())
    if ext not in ALLOWED_EXTENSIONS:
        continue

    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Could not read image {img_name}. Skipping.")
        continue

    # 1. Resize to a standard dimension for consistent feature extraction
    resized = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

    # Save preprocessed image
    cv2.imwrite(os.path.join(output_folder, img_name), resized)

print(f"✅ Preprocessing complete. Images saved to '{output_folder}'.")

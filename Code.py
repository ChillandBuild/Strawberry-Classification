import cv2
import os
from tqdm import tqdm

input_folder = "Dataset"
output_folder = "Preprocessed"

os.makedirs(output_folder, exist_ok=True)

# Resize + optional background removal
for img_name in tqdm(os.listdir(input_folder)):
    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    # Resize
    resized = cv2.resize(img, (256, 256))

    # Optional: simple background masking using HSV (tweak if needed)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lower = (0, 0, 0)
    upper = (180, 255, 120)  # dark to light gray background
    mask = cv2.inRange(hsv, lower, upper)
    result = cv2.bitwise_and(resized, resized, mask=cv2.bitwise_not(mask))

    # Save preprocessed image
    cv2.imwrite(os.path.join(output_folder, img_name), result)

"""
Optional preprocessing: crop brain region and resize images.
Run once before training to create cleaned/ folder.
"""
import os

import cv2
import imutils
import numpy as np
from tqdm import tqdm

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "cleaned")
IMG_SIZE = 256


def crop_brain(img: np.ndarray) -> np.ndarray:
    """Find brain contour and crop to bounding box."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv2.contourArea)

    ext_left = tuple(c[c[:, :, 0].argmin()][0])
    ext_right = tuple(c[c[:, :, 0].argmax()][0])
    ext_top = tuple(c[c[:, :, 1].argmin()][0])
    ext_bot = tuple(c[c[:, :, 1].argmax()][0])

    return img[ext_top[1] : ext_bot[1], ext_left[0] : ext_right[0]].copy()


def process_split(split: str) -> None:
    input_dir = os.path.join(DATASET_DIR, split)
    output_dir = os.path.join(OUTPUT_DIR, split)

    for label in sorted(os.listdir(input_dir)):
        label_path = os.path.join(input_dir, label)
        if not os.path.isdir(label_path):
            continue

        save_path = os.path.join(output_dir, label)
        os.makedirs(save_path, exist_ok=True)

        images = [
            f for f in os.listdir(label_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        for filename in tqdm(images, desc=f"{split}/{label}"):
            image = cv2.imread(os.path.join(label_path, filename))
            if image is None:
                continue
            cropped = crop_brain(image)
            resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE))
            cv2.imwrite(os.path.join(save_path, filename), resized)


if __name__ == "__main__":
    for split_name in ("Training", "Testing"):
        process_split(split_name)
    print(f"Preprocessing complete. Output saved to: {OUTPUT_DIR}")

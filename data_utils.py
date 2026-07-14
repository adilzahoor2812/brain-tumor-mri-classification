"""Shared dataset loading utilities."""
import os
from typing import Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from tensorflow import keras

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

LABELS = ["glioma", "meningioma", "notumor", "pituitary"]
IMAGE_SIZE = 200


def preprocess_image(image_path: str, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Apply the same preprocessing used in the tutorial video."""
    image = cv2.imread(image_path, 0)
    image = cv2.bilateralFilter(image, 2, 50, 50)
    image = cv2.applyColorMap(image, cv2.COLORMAP_BONE)
    image = cv2.resize(image, (image_size, image_size))
    return image


def load_dataset(
    dataset_dir: str = DATASET_DIR,
    image_size: int = IMAGE_SIZE,
    validation_split: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Training/Testing folders and split train into train/val."""
    x_train, y_train = [], []
    x_test, y_test = [], []

    for label in LABELS:
        train_path = os.path.join(dataset_dir, "Training", label)
        for filename in os.listdir(train_path):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            x_train.append(preprocess_image(os.path.join(train_path, filename), image_size))
            y_train.append(LABELS.index(label))

        test_path = os.path.join(dataset_dir, "Testing", label)
        for filename in os.listdir(test_path):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            x_test.append(preprocess_image(os.path.join(test_path, filename), image_size))
            y_test.append(LABELS.index(label))

    x_train = np.array(x_train, dtype=np.float32) / 255.0
    x_test = np.array(x_test, dtype=np.float32) / 255.0
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    x_train, y_train = shuffle(x_train, y_train, random_state=random_state)
    y_train = keras.utils.to_categorical(y_train, num_classes=len(LABELS))
    y_test = keras.utils.to_categorical(y_test, num_classes=len(LABELS))

    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=validation_split,
        random_state=random_state,
        stratify=np.argmax(y_train, axis=1),
    )

    return x_train, x_val, x_test, y_train, y_val, y_test


def dataset_summary(dataset_dir: str = DATASET_DIR) -> None:
    """Print class counts for Training and Testing splits."""
    print("Dataset summary:")
    for split in ("Training", "Testing"):
        print(f"\n{split}:")
        total = 0
        for label in LABELS:
            path = os.path.join(dataset_dir, split, label)
            count = len([
                f for f in os.listdir(path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            total += count
            print(f"  {label:12s}: {count}")
        print(f"  {'total':12s}: {total}")

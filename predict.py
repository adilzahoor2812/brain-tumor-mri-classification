"""Predict tumor class for a single MRI image."""
import argparse
import os
import sys

import numpy as np
import tensorflow as tf

from data_utils import IMAGE_SIZE, LABELS, MODELS_DIR, preprocess_image

DEFAULT_MODEL = os.path.join(MODELS_DIR, "best_model.keras")


def predict(image_path: str, model_path: str = DEFAULT_MODEL) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train_model.py first."
        )

    model = tf.keras.models.load_model(model_path)
    image = preprocess_image(image_path)
    batch = np.expand_dims(image, axis=0).astype(np.float32) / 255.0

    probs = model.predict(batch, verbose=0)[0]
    predicted_idx = int(np.argmax(probs))

    return {
        "image": image_path,
        "predicted_class": LABELS[predicted_idx],
        "confidence": float(probs[predicted_idx]),
        "probabilities": {label: float(probs[i]) for i, label in enumerate(LABELS)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict brain tumor class from MRI image")
    parser.add_argument("image", help="Path to MRI image (.jpg/.png)")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Path to trained model file",
    )
    args = parser.parse_args()

    result = predict(args.image, args.model)
    print(f"Image: {result['image']}")
    print(f"Prediction: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print("\nAll probabilities:")
    for label, prob in result["probabilities"].items():
        print(f"  {label:12s}: {prob:.2%}")


if __name__ == "__main__":
    main()

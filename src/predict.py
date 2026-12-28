from pathlib import Path
import json
from functools import lru_cache

import numpy as np
import tensorflow as tf

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Load model only once
@lru_cache(maxsize=1)
def load_prediction_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


# Load class names only once
@lru_cache(maxsize=1)
def load_class_names():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)


def predict_image(image_input, top_k=3):

    model = load_prediction_model()
    class_names = load_class_names()

    # Read image
    if isinstance(image_input, (str, Path)):
        image = Image.open(image_input).convert("RGB")
    else:
        image = Image.open(image_input).convert("RGB")

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert image to array
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    # Top predictions
    top_k = min(top_k, len(class_names))
    top_indices = np.argsort(predictions)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append({
            "class": class_names[index],
            "confidence": float(predictions[index] * 100)
        })

    return results


# Run directly from terminal for testing
if __name__ == "__main__":

    image_path = input("Enter image path: ").strip().strip('"')

    results = predict_image(image_path)

    print("\nPrediction Results:")

    for result in results:
        print(
            f"{result['class']}: "
            f"{result['confidence']:.2f}%"
        )
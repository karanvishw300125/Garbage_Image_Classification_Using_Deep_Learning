from pathlib import Path
from PIL import Image
import pandas as pd
import json

from sklearn.model_selection import train_test_split


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "Dataset" /
    "Garbage classification" /
    "Garbage classification"
)

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    records = []
    class_names = sorted(
        folder.name for folder in DATASET_PATH.iterdir()
        if folder.is_dir()
    )

    if len(class_names) < 2:
        raise ValueError("Dataset must contain at least 2 classes.")

    print("Classes:", class_names)

    # Read and validate images
    for label, class_name in enumerate(class_names):

        class_folder = DATASET_PATH / class_name

        for image_path in class_folder.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                records.append({
                    "filepath": str(image_path.resolve()),
                    "class_name": class_name,
                    "label": label
                })

            except Exception:
                print("Corrupt image skipped:", image_path)

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No valid images found.")

    print("\nTotal valid images:", len(df))
    print("\nClass distribution:")
    print(df["class_name"].value_counts())

    # 70% training, 15% validation, 15% testing
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["label"]
    )

    train_df.to_csv(REPORTS_DIR / "train.csv", index=False)
    val_df.to_csv(REPORTS_DIR / "validation.csv", index=False)
    test_df.to_csv(REPORTS_DIR / "test.csv", index=False)

    with open(BASE_DIR / "models" / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=4)

    print("\nDataset split completed!")
    print("Training images:", len(train_df))
    print("Validation images:", len(val_df))
    print("Testing images:", len(test_df))


if __name__ == "__main__":
    (BASE_DIR / "models").mkdir(exist_ok=True)
    prepare_dataset()
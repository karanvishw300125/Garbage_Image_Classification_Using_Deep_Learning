from pathlib import Path
import json
import shutil
import gc

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data_pipeline import get_datasets

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

# Load class names
with open(MODEL_DIR / "class_names.json") as f:
    class_names = json.load(f)

# Load test dataset
_, _, test_ds = get_datasets()

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

# Models to evaluate
models_to_test = {
    "MobileNetV2 Stage 1": MODEL_DIR / "best_mobilenet_stage1.keras",
    "MobileNetV2 Fine Tuned": MODEL_DIR / "best_mobilenet_finetuned.keras"
}

results = []

# Evaluate each model
for model_name, model_path in models_to_test.items():

    print(f"\nEvaluating {model_name}...")

    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        continue

    model = tf.keras.models.load_model(model_path)

    probabilities = model.predict(test_ds, verbose=1)

    y_pred = np.argmax(probabilities, axis=1)

    # Evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    safe_name = model_name.replace(" ", "_")

    report_df.to_csv(
        REPORTS_DIR / f"{safe_name}_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    print(f"{model_name} evaluation completed!")

    # Release memory
    del model, probabilities, y_pred
    gc.collect()


# Compare results
if not results:
    raise RuntimeError("No models were available for evaluation.")

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))

# Select best model using Macro F1 Score
best_row = results_df.sort_values(
    "F1_Score",
    ascending=False
).iloc[0]

best_model_name = best_row["Model"]

source_model = models_to_test[best_model_name]

# Save selected model
shutil.copy2(
    source_model,
    MODEL_DIR / "best_model.keras"
)

# Save best model information
with open(MODEL_DIR / "best_model_info.json", "w") as f:
    json.dump({
        "best_model": best_model_name,
        "selection_metric": "Macro F1 Score",
        "test_accuracy": float(best_row["Accuracy"]),
        "test_precision": float(best_row["Precision"]),
        "test_recall": float(best_row["Recall"]),
        "test_f1_score": float(best_row["F1_Score"])
    }, f, indent=4)

print("\nBest Model:", best_model_name)
print("Saved as models/best_model.keras")

print("\nEvaluation completed successfully!")
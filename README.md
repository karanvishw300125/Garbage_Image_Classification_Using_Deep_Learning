# ♻️ RecycleVision: Garbage Image Classification Using Deep Learning

RecycleVision classifies a photo of a waste item into one of six categories using deep learning, and serves the result through a simple Streamlit web app.
It compares a custom CNN against a transfer-learning model (MobileNetV2) and automatically selects the best one by macro F1-score.

**Classes:** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`

**Best model:** MobileNetV2 (fine-tuned): **86.84 % test accuracy**, 0.885 macro precision, 0.820 macro recall, 0.840 macro F1.

---

## Use cases

- **Smart recycling bins:** route an item to the right bin from a camera image.
- **Municipal waste management:** cut down on manual sorting time and labour.
- **Education:** teach correct waste segregation visually.
- **Environmental analytics:** track waste composition and recycling trends.

---

## Dataset

Kaggle *Garbage Classification* dataset (6 classes), 2,527 images, all JPEG at 512 × 384.

| Class | Images |
|-------|-------:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |
| **Total** | **2,527** |

The dataset is moderately imbalanced: `trash` has only 137 images, about a quarter of `paper`. This is the main reason `trash` is the weakest class (see [Results](#results)).

The dataset is **not** included in this repository. Download it from Kaggle and place it at:

```
Dataset/Garbage classification/Garbage classification/<class_name>/*.jpg
```

---

## Project structure

```
.
├── app.py                      # Streamlit web app (RecycleVision UI)
├── check_dataset.py            # Counts images per class
├── test_environment.py         # Verifies TensorFlow installation
├── EDA.ipynb                   # Exploratory data analysis
├── requirements.txt
├── src/
│   ├── data_preprocessing.py   # Validate images, stratified 70/15/15 split -> CSVs
│   ├── data_pipeline.py        # tf.data pipelines (load, resize, batch, prefetch)
│   ├── train_cnn.py            # Baseline custom CNN
│   ├── train_mobilenet.py      # MobileNetV2 transfer learning (2 stages)
│   ├── evaluate.py             # Metrics, confusion matrices, best-model selection
│   └── predict.py              # Inference helper used by the app and CLI
├── models/
│   ├── best_model.keras        # Selected model used by the app
│   ├── best_model_info.json    # Metrics of the selected model
│   ├── class_names.json        # Class label order
│   ├── best_mobilenet_stage1.keras
│   ├── best_mobilenet_finetuned.keras
│   ├── final_mobilenet.keras
│   └── final_cnn.keras
└── reports/
    ├── train.csv / validation.csv / test.csv
    ├── model_comparison.csv
    ├── *_report.csv            # Per-class precision/recall/F1 for each model
    └── *_confusion_matrix.png
```

---

## Approach

### 1. Data preparation (`src/data_preprocessing.py`)
- Scans every class folder and verifies each image with Pillow; corrupt files are skipped.
- Builds a table of `filepath`, `class_name`, `label`.
- Creates a **stratified** split (random seed 42) so every split keeps the same class proportions:

| Split | Images |
|-------|-------:|
| Train (70 %) | 1,768 |
| Validation (15 %) | 379 |
| Test (15 %) | 380 |

- Saves the splits to `reports/*.csv` and the class order to `models/class_names.json`.

### 2. Input pipeline (`src/data_pipeline.py`)
- Reads each image, decodes it as RGB, resizes it to **224 × 224** and casts it to `float32`.
- Batch size 16, shuffled training set, `prefetch(AUTOTUNE)`.
- Pixels stay in the 0–255 range. Normalisation is done **inside each model** (`Rescaling(1/255)` for the CNN, MobileNetV2's `preprocess_input` for the transfer model), so the app can feed raw images.

### 3. Exploratory data analysis (`EDA.ipynb`)
- Class distribution bar chart and image counts per class.
- Sample images from every class.
- Image dimension summary (all images are 512 × 384 JPEG).

### 4. Models

**Custom CNN (`train_cnn.py`)**: baseline.
- Data augmentation: horizontal flip, rotation (0.10), zoom (0.10)
- 3 × (Conv2D + MaxPooling) with 32 → 64 → 128 filters
- Flatten → Dense(128) → Dropout(0.40) → Softmax
- Adam (lr 1e-3), up to 15 epochs, early stopping, learning-rate reduction

**MobileNetV2 (`train_mobilenet.py`)**: transfer learning, ImageNet weights.
- Same augmentation, MobileNetV2 preprocessing, Global Average Pooling, Dropout(0.30), Softmax
- **Stage 1:** frozen backbone, train only the new head (Adam lr 1e-3, up to 12 epochs)
- **Stage 2:** unfreeze the last 30 backbone layers (BatchNorm layers kept frozen) and fine-tune (Adam lr 1e-5, up to 5 epochs)
- Callbacks for both stages: `EarlyStopping` (restore best weights), `ModelCheckpoint` (best validation loss), `ReduceLROnPlateau`

### 5. Evaluation and model selection (`src/evaluate.py`)
- Every model is evaluated on the held-out **test set** (380 images).
- Metrics: accuracy and macro-averaged precision, recall and F1, plus per-class classification reports and confusion matrices.
- The model with the highest **macro F1** is copied to `models/best_model.keras`, and its metrics are written to `models/best_model_info.json`.

---

## Results

### Model comparison (test set)

| Model | Accuracy | Precision | Recall | F1 (macro) |
|-------|---------:|----------:|-------:|-----------:|
| Custom CNN | 60.79 % | 0.588 | 0.567 | 0.569 |
| MobileNetV2: Stage 1 (frozen) | 82.89 % | 0.840 | 0.778 | 0.792 |
| **MobileNetV2: Fine-tuned** | **86.84 %** | **0.885** | **0.820** | **0.840** |

Transfer learning beats the baseline CNN by about 26 points of accuracy, and fine-tuning adds a further ~4 points on top of the frozen backbone.

### Per-class results (best model, MobileNetV2 fine-tuned)

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| cardboard | 1.000 | 0.850 | 0.919 | 60 |
| glass | 0.926 | 0.829 | 0.875 | 76 |
| metal | 0.844 | 0.871 | 0.857 | 62 |
| paper | 0.821 | 0.978 | 0.892 | 89 |
| plastic | 0.813 | 0.890 | 0.850 | 73 |
| trash | 0.909 | 0.500 | 0.645 | 20 |

**Takeaways**
- Cardboard, glass, metal, paper and plastic all reach F1 of 0.85 or higher.
- `trash` has high precision (0.91) but low recall (0.50): the model is cautious about predicting it, so half of the real `trash` items are assigned to another class. With only 137 training images for this class, this is the main weakness to improve.
- The full confusion matrices are in `reports/`.

### Model files

| File | Size |
|------|-----:|
| `best_model.keras` (MobileNetV2 fine-tuned) | ~22 MB |
| `best_mobilenet_stage1.keras` | ~10 MB |
| `final_cnn.keras` | ~134 MB |

The MobileNetV2 model is small enough for lightweight deployment, while the baseline CNN is over six times larger and far less accurate.

---

## Getting started

### 1. Install
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python test_environment.py     # optional: checks TensorFlow works
```
Use a Python version supported by your TensorFlow release.

### 2. Add the dataset
Place it at `Dataset/Garbage classification/Garbage classification/` (see [Dataset](#dataset)), then:
```bash
python check_dataset.py
```

### 3. Run the pipeline
Run every command from the **project root** using `-m`, so the `src` imports resolve:
```bash
python -m src.data_preprocessing   # create train/validation/test CSVs + class_names.json
python -m src.train_cnn            # train baseline CNN
python -m src.train_mobilenet      # train MobileNetV2 (stage 1 + fine-tuning)
python -m src.evaluate             # compare models, save best_model.keras and reports
```

> The CSV files in `reports/` store image paths from the original machine. If you run the project on a different machine or folder, re-run `python -m src.data_preprocessing` first to regenerate them.

### 4. Launch the app
```bash
streamlit run app.py
```
Upload a `.jpg`, `.jpeg` or `.png` image and click **Classify Waste**. The app shows the predicted category, its confidence and the **top-3 predictions** with confidence bars.

### Predict from the command line
```bash
python -m src.predict
# Enter image path: path/to/image.jpg
```

---

## Deployment

**Run locally:** `streamlit run app.py`

**Streamlit Community Cloud:**
1. Push the project to GitHub with `app.py`, `src/`, `requirements.txt`, `models/best_model.keras` and `models/class_names.json`. Leave out the dataset and the large `final_cnn.keras` (GitHub rejects files over 100 MB).
2. In `requirements.txt`, use `tensorflow-cpu` instead of `tensorflow` to keep the build light.
3. Create a new app at [share.streamlit.io](https://share.streamlit.io) pointing to `app.py`.

---

## Tech stack

Python · TensorFlow / Keras · MobileNetV2 (transfer learning) · scikit-learn · pandas · NumPy · Matplotlib · Seaborn · Pillow · Streamlit

---

## Limitations and future work

- **Class imbalance:** add class weights or oversampling for `trash` to lift its recall.
- **Fine-tuning length:** stage 2 is capped at 5 epochs; longer fine-tuning or unfreezing more layers may help.
- **More models:** try EfficientNetB0 or ResNet50 for comparison.
- **Stronger augmentation:** add vertical flip, contrast and translation.
- **Real-world robustness:** the dataset has clean, single-object photos; accuracy on cluttered camera images will be lower, so collect real bin-camera images for further training.
- **Model selection protocol:** the best model is chosen on the test set. Selecting on validation F1 and reporting the test set once would give a stricter estimate.
- **App:** the sidebar accuracy is typed in manually; reading it from `models/best_model_info.json` would keep it in sync.
